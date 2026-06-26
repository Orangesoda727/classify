# -*- coding: utf-8 -*-
"""EchoCare backbone adapter — Swin Transformer (Swin-B) from CAIR-HKISI.

Official repo: https://github.com/CAIR-HKISI/EchoCare
Architecture: SwinTransformer (MONAI), embed_dim=128, depths=[2,2,18,2], num_heads=[4,8,16,32]
Requires: pip install monai
Pretrained input size: 256x256 (auto-resized inside forward).
"""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


PREFIXES = (
    "module.",
    "model.",
    "encoder.",
    "backbone.",
)


def _strip_prefix(key: str) -> str:
    changed = True
    while changed:
        changed = False
        for prefix in PREFIXES:
            if key.startswith(prefix):
                key = key[len(prefix):]
                changed = True
    return key


def load_echocare_checkpoint(model: nn.Module, weight_path: str) -> dict:
    """Load EchoCare self-supervised Swin Transformer weights."""
    raw = torch.load(weight_path, map_location="cpu", weights_only=False)

    if isinstance(raw, dict):
        for key in ("state_dict", "model", "module", "encoder"):
            if key in raw and isinstance(raw[key], dict):
                state_dict = raw[key]
                break
        else:
            if any(isinstance(v, torch.Tensor) for v in raw.values()):
                state_dict = raw
            else:
                raise ValueError(f"Cannot find state_dict in {weight_path}")
    else:
        raise ValueError(f"Unsupported checkpoint format: {type(raw)}")

    # Drop mask_token (used in MAE-style pretraining)
    state_dict.pop("mask_token", None)

    state_dict = {
        _strip_prefix(k): v for k, v in state_dict.items() if isinstance(v, torch.Tensor)
    }

    model_state = model.state_dict()
    matched = {
        k: v for k, v in state_dict.items()
        if k in model_state and model_state[k].shape == v.shape
    }
    if not matched:
        raise RuntimeError(f"No EchoCare checkpoint keys matched: {weight_path}")
    msg = model.load_state_dict(matched, strict=False)
    info = {
        "checkpoint_path": weight_path,
        "matched_keys": len(matched),
        "model_keys": len(model_state),
        "missing_keys": list(msg.missing_keys),
        "unexpected_keys": list(msg.unexpected_keys),
    }
    print(
        f"[EchoCare] loaded {len(matched)}/{len(model_state)} keys | "
        f"missing={len(msg.missing_keys)} unexpected={len(msg.unexpected_keys)}"
    )
    return info


class EchoCareFeatureBackbone(nn.Module):
    """EchoCare Swin-B backbone for feature extraction.

    Returns the deepest feature map [B, 1024, H/32, W/32].
    Input is automatically resized to 256x256 to match pretrained positional embeddings.
    """

    def __init__(
        self,
        weight_path: str,
        freeze: bool = True,
        input_size: int = 256,
    ) -> None:
        super().__init__()
        try:
            from monai.networks.nets.swin_unetr import SwinTransformer
        except ImportError as e:
            raise ImportError(
                "Missing monai: pip install monai"
            ) from e

        self.backbone = SwinTransformer(
            in_chans=3,
            embed_dim=128,
            window_size=[8, 8],
            patch_size=[2, 2],
            depths=[2, 2, 18, 2],
            num_heads=[4, 8, 16, 32],
            mlp_ratio=4.0,
            qkv_bias=True,
            use_checkpoint=True,
            spatial_dims=2,
            use_v2=True,
        )

        self.load_info = None
        if weight_path and Path(weight_path).is_file():
            self.load_info = load_echocare_checkpoint(self.backbone, weight_path)
        elif weight_path:
            raise FileNotFoundError(f"EchoCare weight not found: {weight_path}")
        else:
            raise FileNotFoundError("EchoCare requires --echocare_weight for pretrained comparison.")

        self.input_size = int(input_size)
        # Deepest stage output: embed_dim * 2^4 = 128 * 16 = 2048
        self.out_dim = 2048
        self.freeze = bool(freeze)
        if self.freeze:
            for param in self.backbone.parameters():
                param.requires_grad = False

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze:
            self.backbone.eval()
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Resize to match pretrained positional embeddings
        if x.shape[-1] != self.input_size or x.shape[-2] != self.input_size:
            x = F.interpolate(
                x, size=(self.input_size, self.input_size),
                mode="bicubic", align_corners=False,
            )
        features = self.backbone(x)  # list of multi-scale feature maps
        # Return deepest feature map: [B, 1024, H/32, W/32]
        return features[-1]
