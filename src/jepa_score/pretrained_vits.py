"""Loaders for ImageNet-1K pretrained LeJEPA, I-JEPA, DINO, and DINOv2 Vision Transformers."""

from __future__ import annotations

import copy
import warnings
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from torch.nn.utils.fusion import fuse_linear_bn_eval
from transformers import AutoModel


class _ViTv2Attention(nn.Module):
    def __init__(self, dim: int, num_heads: int) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, dim = x.shape
        qkv = self.qkv(x).reshape(bsz, seq_len, 3, self.num_heads, dim // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        out = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(bsz, seq_len, dim)
        return self.proj(out)


class _ViTv2Mlp(nn.Module):
    def __init__(self, dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_dim, bias=True)
        self.fc2 = nn.Linear(hidden_dim, dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x)))


def _drop_path(x: torch.Tensor, drop_prob: float, training: bool) -> torch.Tensor:
    if drop_prob <= 0.0 or not training:
        return x
    keep = 1.0 - drop_prob
    mask = torch.floor(keep + torch.rand((x.shape[0],) + (1,) * (x.ndim - 1), dtype=x.dtype, device=x.device))
    return x.div(keep) * mask


class _ViTv2Block(nn.Module):
    def __init__(self, dim: int, num_heads: int, mlp_ratio: int = 4, drop_path: float = 0.0) -> None:
        super().__init__()
        self.drop_path = drop_path
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = _ViTv2Attention(dim, num_heads)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = _ViTv2Mlp(dim, dim * mlp_ratio)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + _drop_path(self.attn(self.norm1(x)), self.drop_path, self.training)
        return x + _drop_path(self.mlp(self.norm2(x)), self.drop_path, self.training)


class _PatchEmbed(nn.Module):
    def __init__(self, patch_size: int, embed_dim: int) -> None:
        super().__init__()
        self.proj = nn.Conv2d(3, embed_dim, kernel_size=patch_size, stride=patch_size, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x).flatten(2).transpose(1, 2)


class _ProjectorMLP(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int = 2048, out_dim: int = 64) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim, bias=True),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim, bias=True),
            nn.GELU(),
            nn.Linear(hidden_dim, out_dim, bias=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(x)


class _BNProjectorMLP(nn.Module):
    """Official LeJEPA 3-layer BatchNorm1d MLP projector supporting exact eval-time BN fusion."""

    def __init__(self, in_dim: int, hidden_dim: int = 2048, out_dim: int = 64) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim, bias=False)
        self.bn1: nn.Module = nn.BatchNorm1d(hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.bn2: nn.Module = nn.BatchNorm1d(hidden_dim)
        self.head = nn.Linear(hidden_dim, out_dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.gelu(self.bn1(self.fc1(x)))
        x = F.gelu(self.bn2(self.fc2(x)))
        return self.head(x)


class PretrainedLeJEPAViT(nn.Module):
    """ImageNet-1K 300-epoch ViT exposing both LayerNorm CLS and 64D SIGReg head."""

    def __init__(
        self, embed_dim: int = 384, depth: int = 12, num_heads: int = 6,
        patch_size: int = 16, img_size: int = 224, head_dim: int | None = 64,
        projector_bn: bool = False, drop_path_rate: float = 0.0,
    ) -> None:
        super().__init__()
        num_patches = (img_size // patch_size) ** 2
        self.embed_dim, self.head_dim, self.patch_size, self.projector_bn = embed_dim, head_dim, patch_size, projector_bn
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, 1 + num_patches, embed_dim))
        self.patch_embed = _PatchEmbed(patch_size=patch_size, embed_dim=embed_dim)
        dpr = torch.linspace(0.0, drop_path_rate, depth).tolist()
        self.blocks = nn.ModuleList([_ViTv2Block(embed_dim, num_heads, drop_path=dpr[i]) for i in range(depth)])
        self.norm = nn.LayerNorm(embed_dim, eps=1e-6)
        proj_cls = _BNProjectorMLP if projector_bn else _ProjectorMLP
        self.cva_module_proj: nn.Module | None = proj_cls(embed_dim, 2048, head_dim) if head_dim is not None else None

    def encode_cls(self, x: torch.Tensor) -> torch.Tensor:
        bsz, _, height, width = x.shape
        tokens = self.patch_embed(x)
        cls = self.cls_token.expand(bsz, -1, -1)
        pos = self.pos_embed
        if tokens.shape[1] != pos.shape[1] - 1:
            side_src = int((pos.shape[1] - 1) ** 0.5)
            patch_pos = pos[:, 1:].reshape(1, side_src, side_src, self.embed_dim).permute(0, 3, 1, 2)
            patch_pos = F.interpolate(
                patch_pos,
                size=(height // self.patch_size, width // self.patch_size),
                mode="bicubic",
                align_corners=False,
            )
            pos = torch.cat([pos[:, :1], patch_pos.permute(0, 2, 3, 1).reshape(1, -1, self.embed_dim)], dim=1)
        seq = torch.cat([cls, tokens], dim=1) + pos
        for blk in self.blocks:
            seq = blk(seq)
        return self.norm(seq[:, 0])

    def encode_head(self, x: torch.Tensor) -> torch.Tensor:
        if self.cva_module_proj is None:
            raise RuntimeError("This checkpoint has no SIGReg projection head.")
        return self.cva_module_proj(self.encode_cls(x))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.encode_head(x) if self.cva_module_proj is not None else self.encode_cls(x)

    def fused_eval_copy(self) -> PretrainedLeJEPAViT:
        """Return an evaluation copy with any projector BatchNorm1d layers folded into Linear weights."""
        fc = copy.deepcopy(self).eval()
        if isinstance(fc.cva_module_proj, _BNProjectorMLP):
            proj = fc.cva_module_proj
            if isinstance(proj.bn1, nn.BatchNorm1d):
                proj.fc1 = fuse_linear_bn_eval(proj.fc1, proj.bn1)
                proj.bn1 = nn.Identity()
            if isinstance(proj.bn2, nn.BatchNorm1d):
                proj.fc2 = fuse_linear_bn_eval(proj.fc2, proj.bn2)
                proj.bn2 = nn.Identity()
        for param in fc.parameters():
            param.requires_grad_(False)
        return fc


class FeatureTapModule(nn.Module):
    """Thin `nn.Module` view selecting either backbone CLS or projected head output."""

    def __init__(self, base: PretrainedLeJEPAViT, tap: Literal["cls", "head"]) -> None:
        super().__init__()
        self.base = base
        self.tap = tap
        self.emb_dim = base.embed_dim if tap == "cls" else int(base.head_dim or base.embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base.encode_cls(x) if self.tap == "cls" else self.base.encode_head(x)


class PretrainedIJEPAViT(nn.Module):
    """Wrapper around HuggingFace I-JEPA returning mean-pooled patch embeddings."""

    def __init__(self, hf_model: nn.Module, emb_dim: int) -> None:
        super().__init__()
        self.hf_model = hf_model
        self.emb_dim = emb_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.hf_model(pixel_values=x).last_hidden_state.mean(dim=1)


def _freeze_eval(model: nn.Module) -> nn.Module:
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def load_lejepa_vit_in1k(variant: Literal["s16", "b16"] = "s16") -> PretrainedLeJEPAViT:
    """Load 300-epoch ImageNet-1K LeJEPA ViT-S/16 or ViT-B/16 (`OK-AI/lejepa-vit*-pretrain-in1k`)."""
    dim, heads = (384, 6) if variant == "s16" else (768, 12)
    model = PretrainedLeJEPAViT(embed_dim=dim, depth=12, num_heads=heads, patch_size=16, img_size=224, head_dim=64)
    raw_sd = load_file(hf_hub_download(f"OK-AI/lejepa-vit{variant}-pretrain-in1k", "model.safetensors"))
    model.load_state_dict({k.removeprefix("backbone."): v for k, v in raw_sd.items() if k.startswith("backbone.")}, strict=True)
    return _freeze_eval(model)  # type: ignore[return-value]


def load_dino_vit_in1k(variant: Literal["s16", "b16"] = "s16") -> PretrainedLeJEPAViT:
    """Load architecture-matched 300-epoch lite_ssl DINO+KoLeo ViT (`OK-AI/dino-vit*-pretrain-in1k`)."""
    dim, heads = (384, 6) if variant == "s16" else (768, 12)
    model = PretrainedLeJEPAViT(embed_dim=dim, depth=12, num_heads=heads, patch_size=16, img_size=224, head_dim=None)
    raw_sd = load_file(hf_hub_download(f"OK-AI/dino-vit{variant}-pretrain-in1k", "model.safetensors"))
    clean_sd = {k.removeprefix("backbone."): v for k, v in raw_sd.items() if k.startswith("backbone.") and not k.startswith("backbone.cva_module_proj.")}
    model.load_state_dict(clean_sd, strict=True)
    return _freeze_eval(model)  # type: ignore[return-value]


def load_official_dino_vit(arch: str = "dino_vits16") -> nn.Module:
    """Load official Caron et al. (2021) ImageNet-1K DINO ViT (`facebookresearch/dino`, no KoLeo)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return _freeze_eval(torch.hub.load("facebookresearch/dino:main", arch, verbose=False))


def load_ijepa_vit_in1k(repo_id: str = "facebook/ijepa_vith14_1k") -> PretrainedIJEPAViT:
    """Load official Meta ImageNet-1K I-JEPA ViT (`facebook/ijepa_vith14_1k`, d=1280)."""
    hf_m = _freeze_eval(AutoModel.from_pretrained(repo_id, attn_implementation="sdpa"))
    return PretrainedIJEPAViT(hf_m, emb_dim=int(hf_m.config.hidden_size))


def load_dinov2_vit(arch: str = "dinov2_vits14") -> nn.Module:
    """Load frozen Meta DINOv2 ViT from `torch.hub` with optional xFormers warnings suppressed."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return _freeze_eval(torch.hub.load("facebookresearch/dinov2", arch, verbose=False))


class CIFARViTTiny(nn.Module):
    """Six-layer 32x32 patch-4 Pre-LN Vision Transformer with fused-eval BN projector."""

    def __init__(
        self,
        embed_dim: int = 192,
        depth: int = 6,
        num_heads: int = 6,
        patch_size: int = 4,
        img_size: int = 32,
        proj_hidden: int = 512,
        emb_dim: int = 32,
    ) -> None:
        super().__init__()
        num_patches = (img_size // patch_size) ** 2
        self.feat_dim = embed_dim
        self.emb_dim = emb_dim
        self.patch_size = patch_size
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, 1 + num_patches, embed_dim))
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        self.patch_embed = _PatchEmbed(patch_size=patch_size, embed_dim=embed_dim)
        self.blocks = nn.ModuleList([_ViTv2Block(embed_dim, num_heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(embed_dim, eps=1e-6)
        self.p1_l = nn.Linear(embed_dim, proj_hidden, bias=False)
        self.p1_b: nn.Module = nn.BatchNorm1d(proj_hidden)
        self.p2_l = nn.Linear(proj_hidden, proj_hidden, bias=False)
        self.p2_b: nn.Module = nn.BatchNorm1d(proj_hidden)
        self.head = nn.Linear(proj_hidden, emb_dim)

    def encode_features(self, x: torch.Tensor) -> torch.Tensor:
        bsz = x.shape[0]
        seq = torch.cat([self.cls_token.expand(bsz, -1, -1), self.patch_embed(x)], dim=1) + self.pos_embed
        for blk in self.blocks:
            seq = blk(seq)
        return self.norm(seq[:, 0])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.encode_features(x)
        h = F.silu(self.p1_b(self.p1_l(h)))
        h = F.silu(self.p2_b(self.p2_l(h)))
        return self.head(h)

    def fused_eval_copy(self) -> CIFARViTTiny:
        """Fold projector running BatchNorm statistics into Linear weights for exact Jacobian evaluation."""
        fc = copy.deepcopy(self).eval()
        assert isinstance(fc.p1_b, nn.BatchNorm1d) and isinstance(fc.p2_b, nn.BatchNorm1d)
        fc.p1_l = fuse_linear_bn_eval(fc.p1_l, fc.p1_b)
        fc.p1_b = nn.Identity()
        fc.p2_l = fuse_linear_bn_eval(fc.p2_l, fc.p2_b)
        fc.p2_b = nn.Identity()
        return fc
