# -*- coding: utf-8 -*-
"""Ultrasound-CLIP backbone adapter — visual encoder from Ultrasound-CLIP (CVPR 2026).

Official repo: https://github.com/ZJUDataIntelligence/Ultrasound-CLIP
Architecture: Based on OpenCLIP visual encoder (ViT-B/16), with custom
              ultrasound-domain pretraining via semantic-aware contrastive learning.
Loading: Uses open_clip to create the base model, then loads custom weights.
         A valid --ultrasound_clip_weight is required for this comparison.
Requires: pip install open-clip-torch
"""
from __future__ import annotations

from pathlib import Path
from typing import Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


def _clean_state_dict(state_dict):
    cleaned = {}
    for k, v in state_dict.items():
        changed = True
        while changed:
            changed = False
            for prefix in [
                "module.",
                "model.",
                "clip_model.",
                "base_clip.",
            ]:
                if k.startswith(prefix):
                    k = k[len(prefix):]
                    changed = True
        cleaned[k] = v
    return cleaned


def load_ultrasound_clip_visual(
    weight_path: Union[str, Path],
    device: Union[str, torch.device] = "cpu",
) -> nn.Module:
    """Load Ultrasound-CLIP visual encoder.

    Tries to create via open_clip first, then loads custom weights manually if
    the direct path loader is not compatible with the checkpoint format.
    """
    try:
        import open_clip
    except ImportError as e:
        raise ImportError("Missing open_clip: pip install open-clip-torch") from e

    weight_path = Path(weight_path)
    if not str(weight_path) or not weight_path.is_file():
        raise FileNotFoundError(f"Ultrasound-CLIP weight not found: {weight_path}")

    # Try loading as standard OpenCLIP ViT-B-16 with custom weights.
    try:
        model, _, _ = open_clip.create_model_and_transforms(
            "ViT-B-16", pretrained=str(weight_path)
        )
        model.eval()
        model.to(device)
        return model
    except Exception as first_error:
        # Fallback: create base model and manually load state_dict
        try:
            model, _, _ = open_clip.create_model_and_transforms("ViT-B-16", pretrained=None)
            ckpt = torch.load(str(weight_path), map_location="cpu")
            state = ckpt.get("state_dict", ckpt.get("model", ckpt)) if isinstance(ckpt, dict) else ckpt
            state = _clean_state_dict(state)
            model_state = model.state_dict()
            matched = {
                key: value
                for key, value in state.items()
                if key in model_state and model_state[key].shape == value.shape
            }
            if not matched:
                visual_state = {}
                for key, value in state.items():
                    if key.startswith("visual."):
                        visual_state[key] = value
                    else:
                        visual_key = f"visual.{key}"
                        if visual_key in model_state:
                            visual_state[visual_key] = value
                matched = {
                    key: value
                    for key, value in visual_state.items()
                    if key in model_state and model_state[key].shape == value.shape
                }
            if not matched:
                raise RuntimeError(f"No Ultrasound-CLIP checkpoint keys matched: {weight_path}")
            missing, unexpected = model.load_state_dict(matched, strict=False)
            print(
                f"[Ultrasound-CLIP] manual state_dict load | "
                f"matched={len(matched)} missing={len(missing)} unexpected={len(unexpected)}"
            )
            model.eval()
            model.to(device)
            return model
        except Exception as second_error:
            raise RuntimeError(
                f"Failed to load Ultrasound-CLIP weights: {first_error}; {second_error}"
            )


class UltrasoundCLIPVisionBackbone(nn.Module):
    """Dense patch-token extractor from Ultrasound-CLIP visual encoder.

    Returns patch tokens reshaped as [B, 512, H/16, W/16].
    """

    def __init__(
        self,
        weight_path: Union[str, Path],
        freeze: bool = True,
        unfreeze_last_n_blocks: int = 0,
        input_size: int = 224,
    ) -> None:
        super().__init__()
        self.clip_model = load_ultrasound_clip_visual(weight_path, device="cpu")
        self.visual = self.clip_model.visual
        self.freeze = bool(freeze)
        self.input_size = int(input_size)
        self.width = self._infer_width()
        self.patch_size = self._infer_patch_size()

        for p in self.clip_model.parameters():
            p.requires_grad_(False)

        if not self.freeze:
            for p in self.visual.parameters():
                p.requires_grad_(True)

        if self.freeze and unfreeze_last_n_blocks > 0:
            self.unfreeze_last_blocks(unfreeze_last_n_blocks)
            self.freeze = False

    def _infer_width(self) -> int:
        if hasattr(self.visual, "conv1"):
            return int(self.visual.conv1.out_channels)
        return 512

    def _infer_patch_size(self) -> int:
        if hasattr(self.visual, "conv1"):
            k = self.visual.conv1.kernel_size
            return int(k[0] if isinstance(k, tuple) else k)
        return 16

    def unfreeze_last_blocks(self, n: int) -> None:
        """Unfreeze the last n transformer residual blocks of the visual encoder."""
        blocks = None
        if hasattr(self.visual, "transformer") and hasattr(self.visual.transformer, "resblocks"):
            blocks = self.visual.transformer.resblocks
        elif hasattr(self.visual, "trunk") and hasattr(self.visual.trunk, "blocks"):
            blocks = self.visual.trunk.blocks
        if blocks is None:
            print("[Ultrasound-CLIP] 未找到 transformer blocks，无法按层解冻；保持 backbone 冻结。")
            return
        for blk in list(blocks)[-int(n):]:
            for p in blk.parameters():
                p.requires_grad_(True)
        # Norm layers around tokens are safe to train when last blocks are unfrozen.
        for name in ["ln_pre", "ln_post", "norm"]:
            if hasattr(self.visual, name):
                for p in getattr(self.visual, name).parameters():
                    p.requires_grad_(True)

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze:
            self.visual.eval()
            self.clip_model.eval()
        return self

    def _interpolate_pos_embed(self, pos: torch.Tensor, grid_h: int, grid_w: int) -> torch.Tensor:
        if pos.dim() == 2:
            pos = pos.unsqueeze(0)
        if pos.shape[1] == 1 + grid_h * grid_w:
            return pos
        cls_pos = pos[:, :1]
        patch_pos = pos[:, 1:]
        old = int(patch_pos.shape[1] ** 0.5)
        patch_pos = patch_pos.reshape(1, old, old, -1).permute(0, 3, 1, 2)
        patch_pos = F.interpolate(patch_pos, size=(grid_h, grid_w), mode="bicubic", align_corners=False)
        patch_pos = patch_pos.permute(0, 2, 3, 1).reshape(1, grid_h * grid_w, -1)
        return torch.cat([cls_pos, patch_pos], dim=1)

    def _extract_tokens_openclip_vit(self, x: torch.Tensor) -> Tuple[torch.Tensor, Tuple[int, int]]:
        v = self.visual
        x = v.conv1(x)  # [B, C, H/patch, W/patch]
        b, c, gh, gw = x.shape
        x = x.reshape(b, c, gh * gw).permute(0, 2, 1)  # [B, N, C]

        cls = v.class_embedding.to(dtype=x.dtype, device=x.device)
        cls = cls.view(1, 1, -1).expand(b, -1, -1)
        x = torch.cat([cls, x], dim=1)

        if hasattr(v, "positional_embedding") and v.positional_embedding is not None:
            pos = v.positional_embedding.to(dtype=x.dtype, device=x.device)
            pos = self._interpolate_pos_embed(pos, gh, gw)
            x = x + pos

        if hasattr(v, "patch_dropout"):
            x = v.patch_dropout(x)
        if hasattr(v, "ln_pre"):
            x = v.ln_pre(x)

        try:
            x = v.transformer(x)
        except RuntimeError:
            x = v.transformer(x.permute(1, 0, 2)).permute(1, 0, 2)

        if hasattr(v, "ln_post") and v.ln_post is not None:
            try:
                x = v.ln_post(x)
            except Exception:
                pass

        tokens = x[:, 1:, :]  # remove CLS token
        feat = tokens.transpose(1, 2).reshape(b, -1, gh, gw).contiguous()
        return feat, (gh, gw)

    def _extract_tokens_generic(self, x: torch.Tensor) -> Tuple[torch.Tensor, Tuple[int, int]]:
        v = self.visual
        # Some timm-like visual trunks expose forward_features.
        out = v.forward_features(x)
        if isinstance(out, dict):
            out = out.get("x_norm_patchtokens", out.get("tokens", out.get("last_hidden_state", None)))
        if out is None:
            raise RuntimeError("visual.forward_features 返回格式无法解析。")
        if out.dim() == 4:
            return out, (out.shape[-2], out.shape[-1])
        if out.dim() == 3:
            # Remove class token if token count is 1+square.
            b, n, c = out.shape
            if int((n - 1) ** 0.5) ** 2 == n - 1:
                out = out[:, 1:, :]
                n = n - 1
            g = int(n ** 0.5)
            return out.transpose(1, 2).reshape(b, c, g, g).contiguous(), (g, g)
        raise RuntimeError(f"无法解析 visual features shape: {tuple(out.shape)}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.freeze:
            with torch.no_grad():
                return self._forward_impl(x)
        return self._forward_impl(x)

    def _forward_impl(self, x: torch.Tensor) -> torch.Tensor:
        if hasattr(self.visual, "conv1") and hasattr(self.visual, "class_embedding") and hasattr(self.visual, "transformer"):
            feat, _ = self._extract_tokens_openclip_vit(x)
        elif hasattr(self.visual, "forward_features"):
            feat, _ = self._extract_tokens_generic(x)
        else:
            raise RuntimeError("当前 open_clip visual 类型不支持密集 token 提取，请检查 open_clip 版本。")
        return feat


class UltrasoundCLIPFeatureBackbone(nn.Module):
    """Ultrasound-CLIP visual encoder adapter for classification."""

    def __init__(self, weight_path: Union[str, Path], freeze: bool = True) -> None:
        super().__init__()
        self.backbone = UltrasoundCLIPVisionBackbone(
            weight_path=weight_path,
            freeze=freeze,
            unfreeze_last_n_blocks=0,
            input_size=224,
        )
        self.out_dim = int(getattr(self.backbone, "width", 512))
        self.freeze = bool(freeze)

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze:
            self.backbone.eval()
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)
