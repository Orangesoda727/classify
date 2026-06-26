# -*- coding: utf-8 -*-
"""UltraFedFM backbone adapter — ViT-Huge/14 (MAE-pretrained, federated learning).

Paper: "From pretraining to privacy: federated ultrasound foundation model"
       (npj Digital Medicine, 2025)
Architecture: timm ViT-H/14, embed_dim=1280, depth=32, num_heads=16, patch_size=14
Note: --ultrafedfm_weight is required for UltraFedFM comparison.
"""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn


PREFIXES = (
    "module.",
    "model.",
    "backbone.",
    "encoder.",
    "teacher.",
    "student.",
    "mae.",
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


def load_ultrafedfm_checkpoint(model: nn.Module, weight_path: str) -> dict:
    """Load UltraFedFM ViT-H checkpoint."""
    raw = torch.load(weight_path, map_location="cpu", weights_only=False)

    if isinstance(raw, dict):
        for key in ("state_dict", "model", "module", "teacher", "student", "encoder"):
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
        raise RuntimeError(f"No UltraFedFM checkpoint keys matched: {weight_path}")
    msg = model.load_state_dict(matched, strict=False)
    info = {
        "checkpoint_path": weight_path,
        "matched_keys": len(matched),
        "model_keys": len(model_state),
        "missing_keys": list(msg.missing_keys),
        "unexpected_keys": list(msg.unexpected_keys),
    }
    print(
        f"[UltraFedFM] loaded {len(matched)}/{len(model_state)} keys | "
        f"missing={len(msg.missing_keys)} unexpected={len(msg.unexpected_keys)}"
    )
    return info


class UltraFedFMFeatureBackbone(nn.Module):
    """UltraFedFM ViT-H/14 backbone for feature extraction.

    Returns patch tokens reshaped as [B, 1280, H/14, W/14].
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
        self.backbone = timm.create_model(
            "vit_huge_patch14_224",
            pretrained=False,
            img_size=224,
            patch_size=14,
            embed_dim=1280,
            depth=32,
            num_heads=16,
        )

        self.load_info = None
        if weight_path and Path(weight_path).is_file():
            self.load_info = load_ultrafedfm_checkpoint(self.backbone, weight_path)
        elif weight_path:
            raise FileNotFoundError(f"UltraFedFM weight not found: {weight_path}")
        else:
            raise FileNotFoundError("UltraFedFM requires --ultrafedfm_weight for pretrained comparison.")

        self.out_dim = 1280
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
        tokens = self.backbone.forward_features(x)  # [B, 1+N, 1280]
        patch_tokens = tokens[:, 1:, :]  # [B, N, 1280], remove CLS token
        B, N, C = patch_tokens.shape
        H = W = int(N ** 0.5)
        return patch_tokens.transpose(1, 2).reshape(B, C, H, W)
