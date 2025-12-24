import math
import torch
import torch.nn as nn
import torch.nn.functional as F
# from torch import Tensor
# from torch.nn.parameter import Parameter
from tgm_vla.network.sam2_train.modeling.sam2_base import SAM2Base
from tgm_vla.utils.model_utils import logger


class _LoRA_qkv(nn.Module):
    """In SAM2 it is implemented as
    B, H, W, _ = x.shape
    # qkv with shape (B, H * W, 3, nHead, C)
    qkv = self.qkv(x).reshape(B, H * W, 3, self.num_heads, -1)
    # q, k, v with shape (B, H * W, nheads, C)
    q, k, v = torch.unbind(qkv, 2)
    """

    def __init__(
            self,
            qkv: nn.Module,
            linear_a_q: nn.Module,
            linear_b_q: nn.Module,
            linear_a_v: nn.Module,
            linear_b_v: nn.Module,
    ):
        super().__init__()
        self.qkv = qkv
        self.linear_a_q = linear_a_q.cuda()
        self.linear_b_q = linear_b_q.cuda()
        self.linear_a_v = linear_a_v.cuda()
        self.linear_b_v = linear_b_v.cuda()
        self.dim = qkv.in_features
        self.w_identity = torch.eye(qkv.in_features).cuda()

    def forward(self, x):
        qkv = self.qkv(x)  # B,N,N,3*org_C
        new_q = self.linear_b_q(self.linear_a_q(x))
        new_v = self.linear_b_v(self.linear_a_v(x))
        qkv[:, :, :, : self.dim] += new_q
        qkv[:, :, :, -self.dim:] += new_v
        return qkv
    

class _LoRA_q_proj(nn.Module):
    """In SAM2 it is implemented as
    q = self.q_proj(q)
    k = self.k_proj(k)
    v = self.v_proj(v)

    # Separate into heads
    q = self._separate_heads(q, self.num_heads)
    k = self._separate_heads(k, self.num_heads)
    v = self._separate_heads(v, self.num_heads)
    """

    def __init__(
        self,
        q_proj: nn.Module,
        linear_a_q: nn.Module,
        linear_b_q: nn.Module,
    ):
        super().__init__()
        self.q_proj = q_proj
        self.linear_a_q = linear_a_q.cuda()
        self.linear_b_q = linear_b_q.cuda()
        self.dim = q_proj.in_features
        self.w_identity = torch.eye(q_proj.in_features).cuda()

    def forward(self, x):
        q_proj = self.q_proj(x)  # B,C,H*W
        new_q = self.linear_b_q(self.linear_a_q(x))
        q_proj += new_q
        return q_proj

class _LoRA_k_proj(nn.Module):
    """In SAM2 it is implemented as
    q = self.q_proj(q)
    k = self.k_proj(k)
    v = self.v_proj(v)

    # Separate into heads
    q = self._separate_heads(q, self.num_heads)
    k = self._separate_heads(k, self.num_heads)
    v = self._separate_heads(v, self.num_heads)
    """

    def __init__(
        self,
        k_proj: nn.Module,
        linear_a_k: nn.Module,
        linear_b_k: nn.Module,
    ):
        super().__init__()
        self.k_proj = k_proj
        self.linear_a_k = linear_a_k.cuda()
        self.linear_b_k = linear_b_k.cuda()
        self.dim = k_proj.in_features
        self.w_identity = torch.eye(k_proj.in_features).cuda()

    def forward(self, x):
        k_proj = self.k_proj(x)  # B,C,H*W
        new_k = self.linear_b_k(self.linear_a_k(x))
        k_proj += new_k
        return k_proj

class _LoRA_v_proj(nn.Module):
    """In SAM2 it is implemented as
    q = self.q_proj(q)
    k = self.k_proj(k)
    v = self.v_proj(v)

    # Separate into heads
    q = self._separate_heads(q, self.num_heads)
    k = self._separate_heads(k, self.num_heads)
    v = self._separate_heads(v, self.num_heads)
    """

    def __init__(
        self,
        v_proj: nn.Module,
        linear_a_v: nn.Module,
        linear_b_v: nn.Module,
    ):
        super().__init__()
        self.v_proj = v_proj
        self.linear_a_v = linear_a_v.cuda()
        self.linear_b_v = linear_b_v.cuda()
        self.dim = v_proj.in_features
        self.w_identity = torch.eye(v_proj.in_features).cuda()

    def forward(self, x):
        v_proj = self.v_proj(x)  # B,C,H*W
        new_v = self.linear_b_v(self.linear_a_v(x))
        v_proj += new_v
        return v_proj
    

class LoRA_SAM2(nn.Module):
    """Applies low-rank adaptation to a Sam model's image encoder.

    Args:
        sam_model: a vision transformer model, see base_vit.py
        r: rank of LoRA
        num_classes: how many classes the model output, default to the vit model
        lora_layer: which layer we apply LoRA.

    Examples::
        >>> model = ViT('B_16_imagenet1k')
        >>> lora_model = LoRA_ViT(model, r=4)
        >>> preds = lora_model(img)
        >>> print(preds.shape)
        torch.Size([1, 1000])
    """

    def __init__(self, sam2_model: SAM2Base, r: int, lora_layer=None):
        super(LoRA_SAM2, self).__init__()

        assert r > 0
        # base_vit_dim = sam_model.image_encoder.patch_embed.proj.out_channels
        # dim = base_vit_dim
        if lora_layer:
            self.lora_layer = lora_layer
        else:
            # self.lora_layer = list(range(len(sam2_model.image_encoder.trunk.blocks))) + list(range(len(sam2_model.memory_attention.layers)))  # Only apply lora to the image encoder and memory attention by default
            self.lora_layer = list(range(len(sam2_model.image_encoder.trunk.blocks)))
            # self.lora_layer = self.lora_layer[len(self.lora_layer) // 2:]

        # print(self.lora_layer)
            
        # create for storage, then we can init them or load weights
        self.w_As = []  # These are linear layers
        self.w_Bs = []

        # lets freeze first
        for name, param in sam2_model.named_parameters():
            # if "memory_attention" in name or "memory_encoder" in name or "mask_downsample" in name or "obj_ptr_proj" in name or "maskmem_tpos_enc_list" in name:
            # if "image_encoder" in name:
            # # if "image_encoder" in name or "memory_attention" in name:
            #     param.requires_grad = False
            # else:
            #     param.requires_grad = True
            logger.debug(f"Layer {name} requires grad: {param.requires_grad}")
            param.requires_grad = False

        # Here, we do the surgery only on image encoder
        for t_layer_i, blk in enumerate(sam2_model.image_encoder.trunk.blocks):
            # If we only want few lora layer instead of all
            if t_layer_i not in self.lora_layer:
                continue
            w_qkv_linear = blk.attn.qkv
            self.dim = w_qkv_linear.in_features
            w_a_linear_q = nn.Linear(self.dim, r, bias=False)
            w_b_linear_q = nn.Linear(r, self.dim, bias=False)
            w_a_linear_v = nn.Linear(self.dim, r, bias=False)
            w_b_linear_v = nn.Linear(r, self.dim, bias=False)
            
            self.w_As.append(w_a_linear_q)
            self.w_Bs.append(w_b_linear_q)
            self.w_As.append(w_a_linear_v)
            self.w_Bs.append(w_b_linear_v)
            blk.attn.qkv = _LoRA_qkv(
                w_qkv_linear,
                w_a_linear_q,
                w_b_linear_q,
                w_a_linear_v,
                w_b_linear_v,
            )
        

        self.reset_parameters()
        self.sam2 = sam2_model


    def reset_parameters(self) -> None:
        for w_A in self.w_As:
            nn.init.kaiming_uniform_(w_A.weight, a=math.sqrt(5))
        for w_B in self.w_Bs:
            nn.init.zeros_(w_B.weight)


    def get_sam2_model(self) -> SAM2Base:
        return self.sam2


class LoRA_SAM2_mem(nn.Module):
    """Applies low-rank adaptation to a Sam model's image encoder.

    Args:
        sam_model: a vision transformer model, see base_vit.py
        r: rank of LoRA
        num_classes: how many classes the model output, default to the vit model
        lora_layer: which layer we apply LoRA.

    Examples::
        >>> model = ViT('B_16_imagenet1k')
        >>> lora_model = LoRA_ViT(model, r=4)
        >>> preds = lora_model(img)
        >>> print(preds.shape)
        torch.Size([1, 1000])
    """

    def __init__(self, sam2_model: SAM2Base, r: int, lora_layer=None):
        super(LoRA_SAM2_mem, self).__init__()

        assert r > 0
        # base_vit_dim = sam_model.image_encoder.patch_embed.proj.out_channels
        # dim = base_vit_dim
        if lora_layer:
            self.lora_layer = lora_layer
        else:
            self.lora_layer = list(range(len(sam2_model.image_encoder.trunk.blocks))) + list(range(len(sam2_model.memory_attention.layers)))  # Only apply lora to the image encoder and memory attention by default
            
        # create for storage, then we can init them or load weights
        self.w_As = []  # These are linear layers
        self.w_Bs = []

        # Here, we do the surgery only on image encoder
        for t_layer_i, blk in enumerate(sam2_model.image_encoder.trunk.blocks):
            # If we only want few lora layer instead of all
            if t_layer_i not in self.lora_layer:
                continue
            w_qkv_linear = blk.attn.qkv
            self.dim = w_qkv_linear.in_features
            w_a_linear_q = nn.Linear(self.dim, r, bias=False)
            w_b_linear_q = nn.Linear(r, self.dim, bias=False)
            w_a_linear_v = nn.Linear(self.dim, r, bias=False)
            w_b_linear_v = nn.Linear(r, self.dim, bias=False)

            self.w_As.append(w_a_linear_q)
            self.w_Bs.append(w_b_linear_q)
            self.w_As.append(w_a_linear_v)
            self.w_Bs.append(w_b_linear_v)
            blk.attn.qkv = _LoRA_qkv(
                w_qkv_linear,
                w_a_linear_q,
                w_b_linear_q,
                w_a_linear_v,
                w_b_linear_v,
            )

        # freeze
        for name, param in sam2_model.named_parameters():
            # if "memory_attention" in name or "memory_encoder" in name or "mask_downsample" in name or "obj_ptr_proj" in name or "maskmem_tpos_enc_list" in name:
            if "image_encoder" in name:
            # if "image_encoder" in name or "memory_attention" in name:
                param.requires_grad = False
            else:
                param.requires_grad = True
            # param.requires_grad = False
            
        self.reset_parameters()
        self.sam2 = sam2_model


    def reset_parameters(self) -> None:
        for w_A in self.w_As:
            nn.init.kaiming_uniform_(w_A.weight, a=math.sqrt(5))
        for w_B in self.w_Bs:
            nn.init.zeros_(w_B.weight)


    def get_sam2_model(self) -> SAM2Base:
        return self.sam2
    

if __name__ == "__main__":
    sam2 = build_sam2_multiview("sam2_hiera_b+", "/gscratch/krishna/hqfang/SAM-E/samE/mvt/sam2_train/checkpoints/sam2_hiera_base_plus.pt", device="cuda")

    output = sam2.image_encoder(torch.rand(size=(1, 3, 320, 320)).cuda())
    print(output.keys())
    print(output['vision_features'].shape)

    lora_sam2 = LoRA_SAM2(sam2, 4)
    output = lora_sam2.sam2.image_encoder(torch.rand(size=(1, 3, 320, 320)).cuda())
    print(output.keys())
    print(output['vision_features'].shape)

