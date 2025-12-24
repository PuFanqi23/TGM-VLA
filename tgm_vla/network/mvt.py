# Copyright (c) 2022-2023 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# Licensed under the NVIDIA Source Code License [see LICENSE for details].

import copy
import torch

from torch import nn
from torch.cuda.amp import autocast
from typing import List, Dict, Optional

from tgm_vla.utils.agent_utils import trans_pc, add_uni_noi
from tgm_vla.utils.model_utils import get_model_size
from tgm_vla.network.mvt_single import MVT_Single

from tgm_vla.network.sam2_train.build_sam import build_sam2_custom_select
from tgm_vla.network.sam2_lora import LoRA_SAM2


class MVT_Network(nn.Module):
    def __init__(
        self,
        depth: int,
        img_size: int,
        add_proprio: bool,
        proprio_dim: int,
        add_lang: bool,
        lang_dim: int,
        lang_len: int,
        img_feat_dim: int,
        feat_dim: int,
        im_channels: int,
        attn_dim: int,
        attn_heads: int,
        attn_dim_head: int,
        activation: str,
        weight_tie_layers: bool,
        attn_dropout: float,
        decoder_dropout: float,
        img_patch_size: int,
        final_dim: int,
        self_cross_ver: bool,
        add_corr: bool,
        norm_corr: bool,
        add_pixel_loc: bool,
        add_depth: bool,
        rend_three_views: bool,
        use_point_renderer: bool,
        pe_fix: bool,
        feat_ver: bool,
        wpt_img_aug: bool,
        inp_pre_pro: bool,
        inp_pre_con: bool,
        cvx_up: bool,
        xops: bool,
        rot_ver: bool,
        num_rot: int,
        stage_two: bool = False,
        st_sca: float = 1.0,
        st_wpt_loc_aug: float = 0.0,
        st_wpt_loc_inp_no_noise: bool = False,
        img_aug_2: bool = False,
        lora_finetune: bool = False,
        lora_r: int = 4,
        ifsep: bool = False,
        resize_rgb: bool = False,
        rank: int = 0,
        sam2_config: Optional[dict] = None,
        sam2_ckpt: Optional[str] = None,
        renderer_device: str = "cuda:0",
    ):
        """MultiView Transformer
        
        Args:
            stage_two: Whether there are two stages
            st_sca: Scaling of the pc in the second stage
            st_wpt_loc_aug: Noise percentage (of total pc size 2) added to wpt_local
                            in second stage during training
            st_wpt_loc_inp_no_noise: Whether to add noise to wpt_local location fed to stage_two
            img_aug_2: Similar to img_aug but applied only to point features
        """
        super().__init__()

        self._store_config_params(locals())
        self._init_renderer(use_point_renderer, renderer_device, img_size, rend_three_views, add_depth)
        self._init_input_modalities(add_lang, lang_dim, lang_len, add_proprio, proprio_dim)
        self._init_sam2(img_size, resize_rgb, sam2_config, sam2_ckpt, lora_finetune, lora_r, rank)
        self._init_mvt_stages(locals(), stage_two)


    def _store_config_params(self, local_vars):
        """Store configuration parameters and clean up unnecessary ones"""
        args = copy.deepcopy(local_vars)
        del args["self"]
        del args["__class__"]
        del args["stage_two"]
        del args["st_sca"]
        del args["st_wpt_loc_aug"]
        del args["st_wpt_loc_inp_no_noise"]
        del args["img_aug_2"]
        self.args = args

        # Store stage-specific parameters
        self.rot_ver = local_vars["rot_ver"]
        self.num_rot = local_vars["num_rot"]
        self.stage_two = local_vars["stage_two"]
        self.st_sca = local_vars["st_sca"]
        self.st_wpt_loc_aug = local_vars["st_wpt_loc_aug"]
        self.st_wpt_loc_inp_no_noise = local_vars["st_wpt_loc_inp_no_noise"]
        self.img_aug_2 = local_vars["img_aug_2"]

    def _init_renderer(self, use_point_renderer, device, img_size, three_views, with_depth):
        """Initialize the appropriate renderer"""
        if use_point_renderer: #True
            from point_renderer.rvt_renderer import RVTBoxRenderer as BoxRenderer
        else:
            from tgm_vla.network.renderer import BoxRenderer
        self.use_point_renderer = use_point_renderer

        self.renderer = BoxRenderer(
            device=device,
            img_size=(img_size, img_size),
            three_views=three_views,
            with_depth=with_depth
        )

        self.num_img = self.renderer.num_img
        self.img_size = img_size

    def _init_input_modalities(self, add_lang, lang_dim, lang_len, add_proprio, proprio_dim):
        """Initialize language and proprioception settings"""
        self.feat_ver = self.args["feat_ver"]
        self.img_feat_dim = self.args["img_feat_dim"]
        self.add_proprio = add_proprio
        self.proprio_dim = proprio_dim
        
        self.add_lang = add_lang
        self.lang_emb_dim = lang_dim if add_lang else 0
        self.lang_max_seq_len = lang_len if add_lang else 0

    def _init_sam2(self, img_size, resize_rgb, config, ckpt, lora_finetune, lora_r, rank):
        """Initialize SAM2 model with optional LoRA fine-tuning"""
        self.lora_finetune = lora_finetune
        self.lora_r = lora_r
        self.resize_rgb = resize_rgb
        self.rank = rank
        self.sam2_config = config
        self.sam2_ckpt = ckpt

        # Build SAM2 model
        sam2 = build_sam2_custom_select(
            self.sam2_config,
            self.sam2_ckpt,
            device="cuda",
            include_keys=['image_encoder'],
            image_size=img_size if not resize_rgb else 256,
            num_maskmem=9,
            memory_in_dim=128
        )
        
        sam2.use_obj_ptrs_in_encoder = False
        sam2.use_mask_input_as_output_without_sam = True

        if lora_finetune:
            sam2_cls = LoRA_SAM2
            lora_sam2 = sam2_cls(sam2, lora_r)
            self.sam2 = lora_sam2.sam2
            self.sam2.hidden_dim = 128
        else:
            self.sam2 = sam2
        
        # Common SAM2 configurations
        self.sam2.no_obj_embed_spatial = None
        
        if rank == 0:
            get_model_size(self.sam2.image_encoder)

    def _init_mvt_stages(self, local_vars, stage_two):
        """Initialize MVT stages"""
        # First stage
        self.mvt1 = MVT_Single(
            **self.args,
            renderer=self.renderer,
            no_feat=stage_two,
            sam2=self.sam2,
        )

        # Second stage if enabled
        if stage_two:
            self.mvt2 = MVT_Single(
                **self.args,
                renderer=self.renderer,
                sam2=self.sam2,
        )
                

    def get_pt_loc_on_img(self, pt: torch.Tensor, mvt1_or_mvt2: bool, 
                        dyn_cam_info: Optional[dict], out: Optional[dict] = None) -> torch.Tensor:
        """Get the location of a point on the rendered image.
        
        Args:
            pt: Point for which location on image is to be found (shape: [bs, np, 3])
            mvt1_or_mvt2: Whether to use mvt1 (True) or mvt2 (False)
            dyn_cam_info: Dynamic camera information
            out: Output from mvt (required for mvt2 to provide origin location)
        
        Returns:
            Point location on image
        """
        bs, _np, _ = pt.shape
        assert _ == 3, "Point tensor must have shape [bs, np, 3]"
        
        if mvt1_or_mvt2:
            assert out is None, "Output should be None for mvt1"
            return self.mvt1.get_pt_loc_on_img(pt, dyn_cam_info)
        
        assert self.stage_two, "Stage two must be enabled for mvt2"
        assert out is not None and out['wpt_local1'].shape == (bs, 3), "Invalid output for mvt2"
        
        # Transform point cloud before getting location
        pt, _ = trans_pc(pt, loc=out["wpt_local1"], sca=self.st_sca)
        return self.mvt2.get_pt_loc_on_img(pt.view(bs, _np, 3), dyn_cam_info)

    def get_wpt(self, out: dict, mvt1_or_mvt2: bool, 
            dyn_cam_info: dict, y_q: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Estimate the q-values given output from mvt.
        
        Args:
            out: Output from mvt
            mvt1_or_mvt2: Whether to use mvt1 (True) or mvt2 (False)
            dyn_cam_info: Dynamic camera information
            y_q: Additional q-value reference (see mvt_single.get_wpt)
        
        Returns:
            Estimated world point
        """
        if mvt1_or_mvt2:
            return self.mvt1.get_wpt(out, dyn_cam_info, y_q)
        
        assert self.stage_two, "Stage two must be enabled for mvt2"
        wpt = self.mvt2.get_wpt(out["mvt2"], dyn_cam_info, y_q)
        return out["rev_trans"](wpt)

    def render(self, pc: List[torch.Tensor], img_feat: List[torch.Tensor], 
            img_aug: float, mvt1_or_mvt2: bool, 
            dyn_cam_info: Optional[List[dict]]) -> torch.Tensor:
        """Render point cloud with image features.
        
        Args:
            pc: List of point clouds
            img_feat: List of image features
            img_aug: Image augmentation factor
            mvt1_or_mvt2: Whether to use mvt1 (True) or mvt2 (False)
            dyn_cam_info: List of dynamic camera information
        
        Returns:
            Rendered images (shape: [bs, n_views, channels, H, W])
        """
        global idx

        mvt = self.mvt1 if mvt1_or_mvt2 else self.mvt2
        
        with torch.no_grad(), autocast(enabled=False):
            # Prepare camera info iterator
            dyn_cam_info_itr = (None,) * len(pc) if dyn_cam_info is None else dyn_cam_info
            
            # Process each point cloud
            img = []
            inv_img = []
            for _pc, _img_feat, _dyn_cam_info in zip(pc, img_feat, dyn_cam_info_itr):
                cam_info = (_dyn_cam_info,) if _dyn_cam_info is not None else None

                render_input = self._prepare_render_input(mvt, _pc, _img_feat)
                rendered = self.renderer(
                    _pc,
                    render_input,
                    fix_cam=True,
                    dyn_cam_info=cam_info
                ).unsqueeze(0)
                img.append(rendered)

                inv_render_input = self._prepare_render_input(mvt, _pc, 1 - _img_feat)
                inv_rendered = self.renderer(
                    _pc,
                    inv_render_input,
                    fix_cam=True,
                    dyn_cam_info=cam_info
                ).unsqueeze(0)
                inv_img.append(inv_rendered)


        # Post-process rendered images
        img = torch.cat(img, 0).permute(0, 1, 4, 2, 3)
        inv_img = torch.cat(inv_img, 0).permute(0, 1, 4, 2, 3)

        self._store_img_for_visualization(mvt, img)
        
        if img_aug != 0:
            img = self._apply_img_augmentation(img, img_aug)
            inv_img = self._apply_img_augmentation(inv_img, img_aug)
        
        if mvt.add_pixel_loc:
            img = self._add_pixel_locations(img, mvt)
            inv_img = self._add_pixel_locations(inv_img, mvt)
        
        return img, inv_img

    def _prepare_render_input(self, mvt: nn.Module, pc: torch.Tensor, 
                            img_feat: torch.Tensor) -> torch.Tensor:
        """Prepare input for rendering based on model configuration."""
        if not mvt.add_corr: # add_corr=True
            return img_feat
        
        if mvt.norm_corr: # norm_corr=True
            max_pc = 1.0 if len(pc) == 0 else torch.max(torch.abs(pc))
            return torch.cat((pc / max_pc, img_feat), dim=-1)
        return torch.cat((pc, img_feat), dim=-1)

    def _store_img_for_visualization(self, mvt: nn.Module, img: torch.Tensor):
        """Store image for visualization purposes."""
        mvt.img = img[:, :, 3:].clone().detach() if mvt.add_corr else img.clone().detach()

    def _apply_img_augmentation(self, img: torch.Tensor, img_aug: float) -> torch.Tensor:
        """Apply image augmentation with random noise."""
        stdv = img_aug * torch.rand(1, device=img.device)
        noise = stdv * ((2 * torch.rand(*img.shape, device=img.device)) - 1)
        return torch.clamp(img + noise, -1, 1)

    def _add_pixel_locations(self, img: torch.Tensor, mvt: nn.Module) -> torch.Tensor:
        """Add pixel location channels to the image."""
        bs = img.shape[0]
        pixel_loc = mvt.pixel_loc.to(img.device)
        return torch.cat((img, pixel_loc.unsqueeze(0).repeat(bs, 1, 1, 1, 1)), dim=2)
    
    def verify_inp(
        self,
        pc: List[torch.Tensor],
        img_feat: List[torch.Tensor],
        proprio: Optional[torch.Tensor],
        lang_emb: Optional[torch.Tensor],
        img_aug: float,
        wpt_local: Optional[torch.Tensor],
        rot_x_y: Optional[torch.Tensor],
    ) -> None:
        """Verify input shapes and values according to model configuration.
        
        Args:
            pc: List of point clouds, each shaped [num_points, 3]
            img_feat: List of image features, each shaped [num_points, img_feat_dim]
            proprio: Proprioception data shaped [bs, proprio_dim] or None
            lang_emb: Language embeddings shaped [bs, lang_len, lang_dim] or None
            img_aug: Image augmentation magnitude (0 during evaluation)
            wpt_local: GT location of wpt in 3D shaped [bs, 3] or None
            rot_x_y: Rotation in x and y directions shaped [bs, 2] or None
        """
        bs = len(pc)
        assert bs == len(img_feat), "Batch size mismatch between pc and img_feat"
        
        # Validate evaluation mode constraints
        if not self.training:
            assert img_aug == 0, "Image augmentation should be 0 during evaluation"
            assert rot_x_y is None, f"Rotation should be None during evaluation, got {rot_x_y}"
        
        # Validate training mode constraints
        if self.training:
            if self.feat_ver == 1:
                assert wpt_local is not None, "wpt_local required when feat_ver==1"
            
            # Validate rotation input based on rotation version
            if self.rot_ver == 0:
                assert rot_x_y is None, f"Rotation should be None for rot_ver==0, got {rot_x_y}"
            elif self.rot_ver == 1:
                assert rot_x_y.shape == (bs, 2), f"Invalid rot_x_y shape {rot_x_y.shape}"
                assert (rot_x_y >= 0).all() and (rot_x_y < self.num_rot).all(), \
                    f"Invalid rot_x_y values {rot_x_y}"
            else:
                raise ValueError(f"Unsupported rot_ver: {self.rot_ver}")
        
        # Validate point cloud and image feature shapes
        for _pc, _img_feat in zip(pc, img_feat):
            assert _pc.shape[0] == _img_feat.shape[0], "Point count mismatch"
            assert _pc.shape[1] == 3, f"Point cloud must have 3 coordinates, got {_pc.shape[1]}"
            assert _img_feat.shape[1] == self.img_feat_dim, \
                f"Image feature dim mismatch, expected {self.img_feat_dim}, got {_img_feat.shape[1]}"
        
        # Validate proprioception input
        # if self.add_proprio:
        #     assert proprio is not None, "Proprioception data required"
        #     assert proprio.shape == (bs, self.proprio_dim), \
        #         f"Invalid proprio shape {proprio.shape}, expected ({bs}, {self.proprio_dim})"
        # else:
        #     assert proprio is None, f"Proprioception should be None, got {proprio}"
        
        # Validate language input
        if self.add_lang:
            assert lang_emb is not None, "Language embeddings required"
            assert lang_emb.shape[1] == self.lang_max_seq_len, \
                f"Invalid lang seq len {lang_emb.shape[1]}, expected {self.lang_max_seq_len}"
            assert lang_emb.shape[2] == self.lang_emb_dim, \
                f"Invalid lang dim {lang_emb.shape[2]}, expected {self.lang_emb_dim}"
        else:
            assert lang_emb is None or torch.all(lang_emb == 0), \
                f"Language should be None or zero, got {lang_emb}"
        
        # Validate waypoint input
        if wpt_local is not None:
            assert wpt_local.shape == (bs, 3), f"Invalid wpt_local shape {wpt_local.shape}"
        
        # Stage two specific validation
        if self.training and self.stage_two:
            assert wpt_local is not None, "wpt_local required for stage two training"

    def forward(
        self,
        pc: List[torch.Tensor],
        img_feat: List[torch.Tensor],
        proprio: Optional[torch.Tensor] = None,
        lang_emb: Optional[torch.Tensor] = None,
        img_aug: float = 0,
        wpt_local: Optional[torch.Tensor] = None,
        rot_x_y: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> dict:
        """Forward pass through the MVT_Network model.
        
        Args:
            pc: List of point clouds, each shaped [num_points, 3]
            img_feat: List of image features, each shaped [num_points, img_feat_dim]
            proprio: Proprioception data shaped [bs, proprio_dim] or None
            lang_emb: Language embeddings shaped [bs, lang_len, lang_dim] or None
            img_aug: Image augmentation magnitude (0 during evaluation)
            wpt_local: GT location of wpt in 3D shaped [bs, 3] or None
            rot_x_y: Rotation in x and y directions shaped [bs, 2] or None
            **kwargs: Additional keyword arguments
            
        Returns:
            Dictionary containing model outputs
        """
        self.verify_inp(pc, img_feat, proprio, lang_emb, img_aug, wpt_local, rot_x_y)
        
        # Apply image feature augmentation if training
        if self.training and self.img_aug_2 != 0:
            for x in img_feat:
                noise = self.img_aug_2 * (2 * torch.rand(*x.shape, device=x.device) - 1)
                x.add_(noise)

        # Stage one processing
        with torch.no_grad():
            img, inv_img = self.render(
                pc=pc,
                img_feat=img_feat,
                img_aug=img_aug,
                mvt1_or_mvt2=True,
                dyn_cam_info=None,
            )

        # wpt_local (bs, 3)
        # rot_x_y (bs, 2)
        wpt_local_stage_one = wpt_local.clone().detach() if self.training else wpt_local
        out = self.mvt1(
            img=img,
            inv_img=inv_img,
            proprio=proprio,
            lang_emb=lang_emb,
            wpt_local=wpt_local_stage_one,
            rot_x_y=rot_x_y,
            **kwargs,
        )

        # Stage two processing if enabled
        if self.stage_two:
            with torch.no_grad():
                if self.training:
                    wpt_local_stage_one_noisy = add_uni_noi(
                        wpt_local_stage_one.clone().detach(), 
                        2 * self.st_wpt_loc_aug
                    )
                    pc, rev_trans = trans_pc(pc, loc=wpt_local_stage_one_noisy, sca=self.st_sca)
                    
                    wpt_local2 = trans_pc(
                        wpt_local, 
                        loc=wpt_local_stage_one_noisy if self.st_wpt_loc_inp_no_noise else wpt_local_stage_one,
                        sca=self.st_sca
                    )[0]
                else:
                    # (bs, 3)
                    wpt_local = self.get_wpt(out, y_q=None, mvt1_or_mvt2=True, dyn_cam_info=None)
                    # print("stage2_wpt_local: ", wpt_local.shape)
                    
                    pc, rev_trans = trans_pc(pc, loc=wpt_local, sca=self.st_sca)

                    wpt_local_stage_one_noisy = wpt_local
                    wpt_local2 = None

                img, inv_img = self.render(
                    pc=pc,
                    img_feat=img_feat,
                    img_aug=img_aug,
                    mvt1_or_mvt2=False,
                    dyn_cam_info=None,
                )
            
            out_mvt2 = self.mvt2(
                img=img,
                inv_img=inv_img,
                proprio=proprio,
                lang_emb=lang_emb,
                wpt_local=wpt_local2,
                rot_x_y=rot_x_y,
                **kwargs,
            )
            
            out.update({
                "wpt_local1": wpt_local_stage_one_noisy,
                "rev_trans": rev_trans,
                "mvt2": out_mvt2,
            })
        
        return out

    def free_mem(self) -> None:
        if not self.use_point_renderer:
            print("Freeing up some memory")
            self.renderer.free_mem()
