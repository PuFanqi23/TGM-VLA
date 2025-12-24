# Copyright (c) 2022-2023 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# Licensed under the NVIDIA Source Code License [see LICENSE for details].

import torch
import torch.nn.functional as F

from torch import nn
from einops import rearrange, repeat
from typing import List, Dict, Optional, Tuple

from tgm_vla.utils.agent_utils import add_uni_noi
from tgm_vla.network.cross_attn import TwoWayTransformer
from tgm_vla.network.custom_attn import (
    Conv2DBlock,
    Conv2DUpsampleBlock,
    PreNorm,
    Attention,
    cache_fn,
    DenseBlock,
    FeedForward,
    FixedPositionalEncoding,
    Fusion_up,
    LayerNorm2d,
    act_layer,
    initialize_weights
)
from tgm_vla.utils.raft_utils import ConvexUpSample


class MVT_Single(nn.Module):
    def __init__(
        self,
        depth,
        img_size,
        add_proprio,
        proprio_dim,
        add_lang,
        lang_dim,
        lang_len,
        img_feat_dim,
        feat_dim,
        im_channels,
        attn_dim,
        attn_heads,
        attn_dim_head,
        activation,
        weight_tie_layers,
        attn_dropout,
        decoder_dropout,
        img_patch_size,
        final_dim,
        self_cross_ver,
        add_corr,
        norm_corr,
        add_pixel_loc,
        add_depth,
        rend_three_views,
        use_point_renderer,
        pe_fix,
        feat_ver,
        wpt_img_aug,
        inp_pre_pro,
        inp_pre_con,
        cvx_up,
        xops,
        rot_ver,
        num_rot,
        sam2,
        ifsep,
        resize_rgb,
        lora_finetune,
        lora_r,
        rank,
        sam2_config,
        sam2_ckpt,
        renderer_device="cuda:0",
        renderer=None,
        no_feat=False,
    ):
        """
        MultiView Transfomer Single Model
        """

        super().__init__()
        self.depth = depth
        self.img_feat_dim = img_feat_dim
        self.img_size = img_size
        self.add_proprio = add_proprio
        self.proprio_dim = proprio_dim
        self.add_lang = add_lang
        self.lang_dim = lang_dim
        self.lang_len = lang_len
        self.im_channels = im_channels
        self.img_patch_size = img_patch_size
        self.final_dim = final_dim
        self.attn_dropout = attn_dropout
        self.decoder_dropout = decoder_dropout
        self.self_cross_ver = self_cross_ver
        self.add_corr = add_corr
        self.norm_corr = norm_corr
        self.add_pixel_loc = add_pixel_loc
        self.add_depth = add_depth
        self.pe_fix = pe_fix
        self.feat_ver = feat_ver
        self.wpt_img_aug = wpt_img_aug
        self.inp_pre_pro = inp_pre_pro
        self.inp_pre_con = inp_pre_con
        self.cvx_up = cvx_up
        self.use_point_renderer = use_point_renderer
        self.rot_ver = rot_ver
        self.num_rot = num_rot
        self.no_feat = no_feat
        self.rend_three_views = rend_three_views

        self.sam2 = sam2
        self.feat_img_dim = 48
        self.sam_img_dim = 48
        self.ifsep = ifsep  
        self.resize_rgb = resize_rgb
        self.lora_finetune = lora_finetune
        self.rank = rank

        self.curr_obs_idx = 0


        if self.cvx_up:
            assert not self.inp_pre_con, (
                "When using the convex upsampling, we do not concatenate"
                " features from input_preprocess to the features used for"
                " prediction"
            )

        # print(f"MVT Vars: {vars(self)}")

        assert renderer is not None
        self.renderer = renderer
        self.num_img = self.renderer.num_img

        # patchified input dimensions
        spatial_size = img_size // self.img_patch_size  # 128 / 8 = 16

        if self.add_proprio:
            # 64 img features + 64 proprio features
            self.input_dim_before_seq = self.im_channels * 2
        else:
            self.input_dim_before_seq = 96 #self.im_channels

        # learnable positional encoding
        if add_lang:
            lang_emb_dim, lang_max_seq_len = lang_dim, lang_len
        else:
            lang_emb_dim, lang_max_seq_len = 0, 0
        self.lang_emb_dim = lang_emb_dim
        self.lang_max_seq_len = lang_max_seq_len

        if self.pe_fix:
            num_pe_token = spatial_size**2 * self.num_img
        else:
            num_pe_token = lang_max_seq_len + (spatial_size**2 * self.num_img)
        self.pos_encoding = nn.Parameter(
            torch.randn(
                1,
                num_pe_token,
                self.input_dim_before_seq,
            )
        )

        inp_img_feat_dim = self.img_feat_dim
        if self.add_corr:
            inp_img_feat_dim += 3
        if self.add_pixel_loc:
            inp_img_feat_dim += 3
            self.pixel_loc = torch.zeros(
                (self.num_img, 3, self.img_size, self.img_size)
            )
            self.pixel_loc[:, 0, :, :] = (
                torch.linspace(-1, 1, self.num_img).unsqueeze(-1).unsqueeze(-1)
            )
            self.pixel_loc[:, 1, :, :] = (
                torch.linspace(-1, 1, self.img_size).unsqueeze(0).unsqueeze(-1)
            )
            self.pixel_loc[:, 2, :, :] = (
                torch.linspace(-1, 1, self.img_size).unsqueeze(0).unsqueeze(0)
            )
        if self.add_depth:
            inp_img_feat_dim += 1

        
        # img input preprocessing encoder
        if self.inp_pre_pro:
            self.input_preprocess = Conv2DBlock(
                inp_img_feat_dim,
                self.im_channels,
                kernel_sizes=1,
                strides=1,
                norm=None,
                activation=activation,
            )
            inp_pre_out_dim = self.im_channels
        else:
            # identity
            self.input_preprocess = lambda x: x
            inp_pre_out_dim = inp_img_feat_dim

        if self.add_proprio:
            # proprio preprocessing encoder
            self.proprio_preprocess = DenseBlock(
                self.proprio_dim,
                32,
                norm="group",
                activation=activation,
            )

        in_channels = 7 if self.ifsep else 10
        in_channels = 3
        self.patchify = Conv2DBlock(
            in_channels,
            self.feat_img_dim,
            kernel_sizes=self.img_patch_size,
            strides=self.img_patch_size,
            norm="group",
            activation=activation,
            padding=0,
        )

        self.pre_depth = Conv2DBlock(
            4,
            self.feat_img_dim * 2,
            kernel_sizes=self.img_patch_size,
            strides=self.img_patch_size,
            norm="group",
            activation=activation,
            padding=0,
        )
        self.depth_proj = DenseBlock(
                256,
                512,
                # norm="group",
                activation=activation,
        )

        self.cross_transformer = TwoWayTransformer(
            depth=4,
            embedding_dim=attn_dim,
            num_heads=attn_heads,
            mlp_dim=attn_dim
        )

        # lang preprocess
        if self.add_lang:
            self.lang_preprocess = DenseBlock(
                lang_emb_dim,
                self.input_dim_before_seq,
                norm="group",
                activation=activation,
            )

        
        if self.sam_img_dim != 0:
            self.fusion_up = Fusion_up(
                256,
                self.sam_img_dim,
                kernel_sizes=1,
                strides=1,
                norm=None,
                activation=activation,
            )
            
            self.fusion = Conv2DBlock(
                256,
                self.sam_img_dim,
                kernel_sizes=1,
                strides=1,
                norm=None,
                activation=activation,
            )


        self.fc_bef_attn = DenseBlock(
            self.input_dim_before_seq,
            attn_dim,
            norm=None,
            activation=None,
        )

        # self.input_dim_before_seq = 256

        self.fc_aft_attn = DenseBlock(
            attn_dim,
            self.input_dim_before_seq,
            norm=None,
            activation=None,
        )

        get_attn_attn = lambda: PreNorm(
            attn_dim,
            Attention(
                attn_dim,
                heads=attn_heads,
                dim_head=attn_dim_head,
                dropout=attn_dropout,
                use_fast=xops,
            ),
        )
        get_attn_ff = lambda: PreNorm(attn_dim, FeedForward(attn_dim))
        get_attn_attn, get_attn_ff = map(cache_fn, (get_attn_attn, get_attn_ff))
        # self-attention layers
        self.layers = nn.ModuleList([])
        cache_args = {"_cache": weight_tie_layers}
        attn_depth = depth

        for _ in range(attn_depth):
            self.layers.append(
                nn.ModuleList([get_attn_attn(**cache_args), get_attn_ff(**cache_args)])
            )


        # multi-resolution upsampling
        self.up0 = torch.nn.Sequential(
            ConvexUpSample(
                in_dim=self.input_dim_before_seq,
                out_dim=64,
                up_ratio=2,
            ),
            LayerNorm2d(64),
            act_layer(activation),
            ConvexUpSample(
                in_dim=64,
                out_dim=32,
                up_ratio=2,
            ),
            LayerNorm2d(32),
            act_layer(activation),
            torch.nn.Upsample(scale_factor=(self.img_size // 2) / (self.sam2.image_size // 4), mode="bilinear", align_corners=False),
            ConvexUpSample(
                in_dim=32,
                out_dim=1,
                up_ratio=2,
            ),
        )

        if not self.no_feat:
            feat_fc_dim = 0
            feat_fc_dim += self.input_dim_before_seq
            if self.cvx_up:
                feat_fc_dim += self.input_dim_before_seq
            else:
                feat_fc_dim += self.final_dim

            def get_feat_fc(
                _feat_in_size,
                _feat_out_size,
                _feat_fc_dim=feat_fc_dim,
            ):
                """
                _feat_in_size: input feature size
                _feat_out_size: output feature size
                _feat_fc_dim: hidden feature size
                """
                layers = [
                    nn.Linear(_feat_in_size, _feat_fc_dim),
                    nn.ReLU(),
                    nn.Linear(_feat_fc_dim, _feat_fc_dim // 2),
                    nn.ReLU(),
                    nn.Linear(_feat_fc_dim // 2, _feat_out_size),
                ]
                feat_fc = nn.Sequential(*layers)
                return feat_fc

            feat_out_size = feat_dim

            if self.rot_ver == 0:
                self.feat_fc = get_feat_fc(
                    self.num_img * feat_fc_dim,
                    feat_out_size,
                )
                self.feat_fc.apply(initialize_weights)

            elif self.rot_ver == 1:
                assert self.num_rot * 3 <= feat_out_size
                feat_out_size_ex_rot = feat_out_size - (self.num_rot * 3)
                if feat_out_size_ex_rot > 0:
                    self.feat_fc_ex_rot = get_feat_fc(
                        self.num_img * feat_fc_dim, feat_out_size_ex_rot
                    )

                self.feat_fc_init_bn = nn.BatchNorm1d(self.num_img * feat_fc_dim)
                self.feat_fc_pe = FixedPositionalEncoding(
                    self.num_img * feat_fc_dim, feat_scale_factor=1
                )
                self.feat_fc_x = get_feat_fc(self.num_img * feat_fc_dim, self.num_rot)
                self.feat_fc_y = get_feat_fc(self.num_img * feat_fc_dim, self.num_rot)
                self.feat_fc_z = get_feat_fc(self.num_img * feat_fc_dim, self.num_rot)

            else:
                assert False

        if self.use_point_renderer:
            from point_renderer.rvt_ops import select_feat_from_hm
        else:
            from tgm_vla.network.renderer import select_feat_from_hm
        self.select_feat_from_hm = select_feat_from_hm
        
        
    def get_pt_loc_on_img(self, pt, dyn_cam_info):
        """
        transform location of points in the local frame to location on the
        image
        :param pt: (bs, np, 3)
        :return: pt_img of size (bs, np, num_img, 2)
        """
        pt_img = self.renderer.get_pt_loc_on_img(
            pt, fix_cam=True, dyn_cam_info=dyn_cam_info
        )
        return pt_img
    
    def sam2_image_encoder_forward(self, net, imgs):
        backbone_out = net.forward_image(imgs)
        _, vision_feats_all, vision_pos_embeds_all, _ = net._prepare_backbone_features(backbone_out)
        return vision_feats_all, vision_pos_embeds_all


    def forward(
        self,
        img: torch.Tensor,
        inv_img: torch.Tensor = None,
        proprio: Optional[torch.Tensor] = None,
        lang_emb: Optional[torch.Tensor] = None,
        wpt_local: Optional[torch.Tensor] = None,
        rot_x_y: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> dict:
        """Forward pass through the MVT_Single model.
        
        Args:
            img: Input images (bs, num_img, img_feat_dim, h, w)
            proprio: Proprioception data (bs, proprio_dim)
            lang_emb: Language embeddings (bs, lang_len, lang_dim)
            wpt_local: Waypoint local coordinates (bs, 3)
            rot_x_y: Rotation values (bs, 2)
            
        Returns:
            Dictionary containing:
            - trans: Translation outputs
            - feat: Features (if no_feat=False)
            - feat_ex_rot/feat_x/feat_y/feat_z: Rotation features (if rot_ver=1)
        """
        # inv_img, img = img, inv_img

        # Input validation and initialization
        bs, num_img, img_feat_dim, h, w = img.shape
        num_pat_img = h // self.img_patch_size
        assert num_img == self.num_img and h == w == self.img_size
        

        # Process input image  (bs * 3, 10, 224, 224)
        img_processed = img.view(bs * num_img, img_feat_dim, h, w)
        inv_img_processed = inv_img.view(bs * num_img, img_feat_dim, h, w)

        # rgb_img (bs * 3, 3, 256, 256) 
        rgb_img = self._prepare_rgb_image(inv_img_processed)
        feat_sizes = self._get_sam2_feature_sizes()
        self._process_sam2_features(rgb_img, bs, num_img, num_pat_img, feat_sizes)
        
        # Combine features (bs, 128, 3, 16, 16)
        combined_features = self._combine_features(
            img_processed, bs, num_img, num_pat_img, proprio
        )

        # Attention processing (bs, 3, 16, 16, 128)
        attention_output = self._process_attention(
            combined_features, bs, num_img, num_pat_img, lang_emb, img_processed, proprio
        )

        # Upsampling and translation
        trans, features, x, u = self._process_upsampling(
            attention_output, bs, num_img, num_pat_img, h, w
        )

        # trans (bs, 3, 1, 224, 224)
        # Feature extraction
        out = {"trans": trans}
        if not self.no_feat:
            out.update(self._extract_features(
                trans, features, x, u, num_pat_img, wpt_local, rot_x_y, bs, num_img, h, w
            ))
        
        return out

    def _prepare_rgb_image(self, img: torch.Tensor) -> torch.Tensor:
        """Prepare RGB image for SAM2 processing."""
        rgb_img = img[:, 3:6]
        if self.resize_rgb:
            rgb_img = F.interpolate(
                rgb_img, 
                size=(256, 256), 
                mode='bilinear', 
                align_corners=True
            )
        return rgb_img

    def _get_sam2_feature_sizes(self) -> List[Tuple[int, int]]:
        """Get SAM2 feature sizes."""
        return [
            (self.sam2.image_size // 4, self.sam2.image_size // 4),
            (self.sam2.image_size // 8, self.sam2.image_size // 8),
            (self.sam2.image_size // 16, self.sam2.image_size // 16)
        ]

    def _process_sam2_features(self, rgb_img: torch.Tensor, bs: int, num_img: int, 
                            num_pat_img: int, feat_sizes: List[Tuple[int, int]]) -> None:
        """Process features using SAM2."""
        # (4096, bs*3, 32) (1024, bs*3, 64) (256, bs*3, 256)
        self.sam2_vision_feats_all, self.sam2_vision_pos_embeds_all = \
            self.sam2_image_encoder_forward(self.sam2, rgb_img)
        
        # sam_out (72, 256, 16, 16)
        sam_out = self.sam2_vision_feats_all[-1].permute(1, 2, 0).view(
            bs * num_img, -1, *feat_sizes[-1]
        )

        if num_pat_img == sam_out.shape[-1]:
            self.rgb_img = self.fusion(sam_out)
        else:
            self.rgb_img = self.fusion_up(sam_out)
        # fusion_rgb (bs*3, 48, 16, 16)
        self.rgb_img = self.rgb_img.view(
            bs, num_img, self.sam_img_dim, num_pat_img, num_pat_img
        ).transpose(1, 2).clone()
        # (bs, 48, 3, 16, 16)

    def _combine_features(self, img: torch.Tensor, bs: int, num_img: int, 
                        num_pat_img: int, proprio: torch.Tensor) -> torch.Tensor:
        """Combine different feature streams."""
        # Process image features (bs*3, 10, 224, 224)
        if self.ifsep:  # False
            feat_img = img[:, [0, 1, 2, 6, 7, 8, 9]]
        else:
            feat_img = img
        feat_img = img[:, 3:6]
        # patchify (bs, 48, 3, 16, 16)
        feat_img = self.patchify(feat_img).view(
            bs, num_img, self.feat_img_dim, num_pat_img, num_pat_img
        ).transpose(1, 2).clone()

        # Combine with proprioception if needed
        if self.add_proprio: # True
            p = self.proprio_preprocess(proprio)    # [B,4] -> [B,32]
            p = p.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1).repeat(1, 1, *feat_img.shape[2:])
            return torch.cat([self.rgb_img, feat_img, p], dim=1)
        
        return torch.cat([self.rgb_img, feat_img], dim=1)

    def _process_attention(self, x: torch.Tensor, bs: int, num_img: int,
                        num_pat_img: int, lang_emb: torch.Tensor, img_processed: torch.Tensor, proprio=None) -> torch.Tensor:
        """Process features through attention layers."""
        # Rearrange and add positional encoding
        x = rearrange(x, "b d ... -> b ... d")
        orig_shape = x.shape
        x = rearrange(x, "b ... d -> b (...) d")
        
        # x (bs, 768, 128)
        if self.pe_fix:
            x += self.pos_encoding
        
        # Add language embeddings if needed
        num_lang_tok = 0
        if self.add_lang:
            l = self.lang_preprocess(lang_emb.view(bs * self.lang_max_seq_len, self.lang_emb_dim))
            # l (bs, 77, 128)
            l = l.view(bs, self.lang_max_seq_len, -1)
            num_lang_tok = l.shape[1]
            x = torch.cat((l, x), dim=1)

        # x (bs, 845, 128)
        if not self.pe_fix:
            x += self.pos_encoding
        
        # Process through attention layers
        # (bs, 845, 512)
        x = self.fc_bef_attn(x)
        # (bs, 768, 512)
        x = self._apply_attention(x, bs, num_img, num_pat_img, num_lang_tok, img_processed, proprio)
        # (bs, 768, 128)
        x = self.fc_aft_attn(x)
        
        # Reshape back to original dimensions
        return x.view(bs, *orig_shape[1:-1], x.shape[-1])

    def _apply_attention(self, x: torch.Tensor, bs: int, num_img: int,
                        num_pat_img: int, num_lang_tok: int, img_processed: torch.Tensor, proprio) -> torch.Tensor:
        """Apply attention layers based on configuration."""
        if self.self_cross_ver == 0:
            for self_attn, self_ff in self.layers:
                x = self_attn(x) + x
                x = self_ff(x) + x
        elif self.self_cross_ver == 1:
            lx, imgx = x[:, :num_lang_tok], x[:, num_lang_tok:]
            imgx = imgx.reshape(bs * num_img, num_pat_img * num_pat_img, -1)
            
            for layer_id, (self_attn, self_ff) in enumerate(self.layers[:len(self.layers) // 2]):
                imgx = self_attn(imgx) + imgx
                imgx = self_ff(imgx) + imgx
            
            # Cross Attention
            depth_embed = self.pre_depth(img_processed[:, 3:7]).reshape(
                bs * num_img, num_pat_img * num_pat_img, -1
            ).transpose(1,2)
            depth_embed = self.depth_proj(depth_embed)
            depth_embed, imgx = self.cross_transformer(imgx, depth_embed)


            imgx = imgx.view(bs, num_img * num_pat_img * num_pat_img, -1)
            x = torch.cat((lx, imgx), dim=1)
            
            for layer_id, (self_attn, self_ff) in enumerate(self.layers[len(self.layers) // 2:]):
                x = self_attn(x) + x
                x = self_ff(x) + x
        
        return x[:, num_lang_tok:] if self.add_lang else x

    def _process_upsampling(self, x: torch.Tensor, bs: int, num_img: int, 
                          num_pat_img: int, h: int, w: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Process upsampling and translation."""
        x = rearrange(x, "b ... d -> b d ...")
        
        # Prepare features
        features = torch.max(torch.max(x, dim=-1)[0], dim=-1)[0]
        features = rearrange(features, 'b c n -> b (c n)')
        features = repeat(features, 'b d -> b 1 d')
        
        # Process translation
        x = x.transpose(1, 2).clone().view(
            bs * num_img, self.input_dim_before_seq, num_pat_img, num_pat_img
        )
        u = None

        if self.cvx_up:
            with torch.cuda.amp.autocast(enabled=False):
                conv1, ln1, act1, conv2, ln2, act2, up, conv3 = self.up0
                
                feat_s0 = self.sam2_vision_feats_all[0].permute(1, 2, 0).reshape(
                    bs * num_img, -1, num_pat_img * 4, num_pat_img * 4
                ).float()
                feat_s1 = self.sam2_vision_feats_all[1].permute(1, 2, 0).reshape(
                    bs * num_img, -1, num_pat_img * 2, num_pat_img * 2
                ).float()
                
                # (bs*3, 128, 16, 16)
                x = x.float()
                # (bs*3, 64, 32, 32)
                upscaled = act1(ln1(conv1(x) + feat_s1))
                # (bs*3, 32, 64, 64)
                upscaled = act2(ln2(conv2(upscaled) + feat_s0))
                # (bs*3, 1, 224, 224)
                trans = conv3(up(upscaled))

            trans = trans.view(bs, self.num_img, 1, h, w).half()

        return trans, features, x, u

    def _extract_features(self, trans: torch.Tensor, features: torch.Tensor, 
                          x: torch.Tensor, u: torch.Tensor, num_pat_img: int,
                          wpt_local: torch.Tensor, rot_x_y: torch.Tensor,
                          bs: int, num_img: int, h: int, w: int) -> dict:
        """Extract and process features based on configuration."""
        feat = []
        feat.append(features)
        if self.feat_ver == 0:
            hm = F.softmax(trans.detach().view(bs, num_img, 1, h * w), 2)
            hm = hm.view(bs * num_img * 1, 1, h, w)
            
            if self.cvx_up:
                _hm = F.unfold(
                    hm,
                    kernel_size=self.img_patch_size,
                    padding=0,
                    stride=self.img_patch_size,
                )
                assert _hm.shape == (
                        bs * self.num_img,
                        self.img_patch_size * self.img_patch_size,
                        num_pat_img * num_pat_img,
                    )
                _hm = torch.mean(_hm, 1).view(bs * num_img, 1, num_pat_img, num_pat_img)
                

            _feat = torch.sum(_hm * x, dim=[2, 3])
            _feat = _feat.view(bs, num_img, 1, -1)
            _feat = rearrange(_feat, 'b n ah c -> b ah (n c)')
        
        elif self.feat_ver == 1:
            if not self.training:
                wpt_local = self.get_wpt(out={"trans": trans.clone().detach()}, dyn_cam_info=None)
            
            wpt_img = self.get_pt_loc_on_img(wpt_local.unsqueeze(1), dyn_cam_info=None)
            wpt_img = wpt_img.reshape(bs * num_img, 2)
            
            if self.training:
                wpt_img = add_uni_noi(wpt_img, self.wpt_img_aug * self.img_size)
                wpt_img = torch.clamp(wpt_img, 0, self.img_size - 1)
            
            _wpt_img = wpt_img / (self.img_patch_size if self.cvx_up else 1)
            _u = x if self.cvx_up else u
            _feat = self.select_feat_from_hm(_wpt_img.unsqueeze(1), _u)[0]
            _feat = _feat.view(bs, 1, -1)
            
        feat.append(_feat)
        feat = torch.cat(feat, dim=-1)
        if self.rot_ver == 0:
            feat_norm = (feat - feat.mean()) / feat.std()
            return {"feat": self.feat_fc(feat_norm)}
        else:
            return self._process_rotation_features(feat.squeeze(1), rot_x_y, bs)


    def _process_rotation_features(self, feat: torch.Tensor,
                                rot_x_y: torch.Tensor, bs: int) -> dict:
        """Process rotation features for rot_ver=1."""
        feat_ex_rot = self.feat_fc_ex_rot(feat)
        feat_rot = self.feat_fc_init_bn(feat)
        feat_x = self.feat_fc_x(feat_rot)

        rot_x = rot_x_y[..., 0].view(bs, 1) if self.training else feat_x.argmax(dim=1, keepdim=True)
        rot_x_pe = self.feat_fc_pe(rot_x)
        feat_y = self.feat_fc_y(feat_rot + rot_x_pe)
        
        rot_y = rot_x_y[..., 1].view(bs, 1) if self.training else feat_y.argmax(dim=1, keepdim=True)
        rot_y_pe = self.feat_fc_pe(rot_y)
        feat_z = self.feat_fc_z(feat_rot + rot_x_pe + rot_y_pe)
        
        return {
            "feat_ex_rot": feat_ex_rot.unsqueeze(1),
            "feat_x": feat_x.unsqueeze(1),
            "feat_y": feat_y.unsqueeze(1),
            "feat_z": feat_z.unsqueeze(1),
        }

    def get_wpt(self, out: dict, dyn_cam_info: Optional[dict], y_q: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Estimate waypoints from heatmap outputs."""
        nc = self.num_img
        h = w = self.img_size
        bs = out["trans"].shape[0]
        
        q_trans = out["trans"].view(bs, nc, h * w)
        hm = F.softmax(q_trans, 2).view(bs, nc, h, w)
        
        dyn_cam_info_itr = (None,) * bs if dyn_cam_info is None else dyn_cam_info
        
        pred_wpt = torch.cat([
            self.renderer.get_max_3d_frm_hm_cube(
                hm[i:i+1],
                fix_cam=True,
                dyn_cam_info=dyn_cam_info_itr[i:i+1] if dyn_cam_info_itr[i] is not None else None
            )
            for i in range(bs)
        ])
        
        return pred_wpt.squeeze(1) if self.use_point_renderer else pred_wpt

    def free_mem(self) -> None:
        print("Freeing up some memory")
        self.renderer.free_mem()
