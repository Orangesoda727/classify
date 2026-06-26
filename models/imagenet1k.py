# -*- coding: utf-8 -*-
"""ImageNet-1K pretrained ViT-B/16 backbone (via timm)."""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn


PREFIXES = (
    "module.",
    "model.",
    "backbone.",
    "encoder.",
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


def load_imagenet1k_checkpoint(model: nn.Module, weight_path: str) -> dict:
    """Load custom ViT-B/16 checkpoint."""
    raw = torch.load(weight_path, map_location="cpu", weights_only=False)

    if isinstance(raw, dict):
        for key in ("state_dict", "model", "module", "teacher", "student"):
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

    state_dict = {
        _strip_prefix(k): v for k, v in state_dict.items() if isinstance(v, torch.Tensor)
    }

    model_state = model.state_dict()
    matched = {
        k: v for k, v in state_dict.items()
        if k in model_state and model_state[k].shape == v.shape
    }
    if not matched:
        raise RuntimeError(f"No ImageNet-1K checkpoint keys matched: {weight_path}")
    msg = model.load_state_dict(matched, strict=False)
    info = {
        "checkpoint_path": weight_path,
        "matched_keys": len(matched),
        "model_keys": len(model_state),
        "missing_keys": list(msg.missing_keys),
        "unexpected_keys": list(msg.unexpected_keys),
    }
    print(
        f"[ImageNet-1K] loaded {len(matched)}/{len(model_state)} keys | "
        f"missing={len(msg.missing_keys)} unexpected={len(msg.unexpected_keys)}"
    )
    return info


class ImageNet1KFeatureBackbone(nn.Module):
    """Standard ViT-B/16 pretrained on ImageNet-1K using timm.

    Returns patch tokens reshaped as [B, 768, H/16, W/16].
    """

    def __init__(self, weight_path: str = "", freeze: bool = True) -> None:
        super().__init__()
        try:
            import timm
        except ImportError as e:
            raise ImportError("Missing timm: pip install timm") from e

        # NOTE: Do NOT set num_classes=0 — some timm versions apply global_pool
        # inside forward_features when num_classes=0, returning [B, C] instead of
        # [B, 1+N, C].  Keeping the default head is harmless because we only call
        # forward_features (which runs before fc_head).
        self.backbone = timm.create_model("vit_base_patch16_224", pretrained=False)

        self.load_info = None
        if weight_path and Path(weight_path).is_file():
            self.load_info = load_imagenet1k_checkpoint(self.backbone, weight_path)
        elif weight_path:
            raise FileNotFoundError(f"ImageNet-1K weight not found: {weight_path}")
        else:
            # No custom weight → use timm default ImageNet-1K pretrained
            print("[ImageNet-1K] No custom weight provided. Loading timm default ImageNet-1K weights.")
            pretrained = timm.create_model("vit_base_patch16_224", pretrained=True)
            self.backbone.load_state_dict(pretrained.state_dict(), strict=True)

        self.out_dim = 768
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
        # forward_features returns full token sequence [B, 1+N, 768] (before pool & head)
        tokens = self.backbone.forward_features(x)
        if isinstance(tokens, dict):
            tokens = tokens.get("x_norm_patchtokens", tokens.get("tokens", None))
        if tokens is None or tokens.dim() != 3:
            raise RuntimeError(f"Unsupported ImageNet-1K feature output: {type(tokens)}")
        # Remove CLS token and reshape to spatial feature map
        patch_tokens = tokens[:, 1:, :]  # [B, N, 768]
        B, N, C = patch_tokens.shape
        H = W = int(N ** 0.5)
        if H * W != N:
            raise RuntimeError(f"ImageNet-1K patch token count is not square: {N}")
        return patch_tokens.transpose(1, 2).reshape(B, C, H, W)
