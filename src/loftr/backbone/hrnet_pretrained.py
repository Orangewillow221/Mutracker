"""ImageNet-pretrained HRNet-W32 backbone adapted for EloFTR.

Uses timm hrnet_w32.ms_in1k weights. With features_only=True the reductions
already match EloFTR:
  feats_x1: 1/2, C=64  -> block_dims[0]
  feats_x2: 1/4, C=128 -> block_dims[1]
  feats_c:  1/8, C=256 -> block_dims[2]

Weight lookup order:
  1. Environment variable ELOFTR_HRNET_CKPT
  2. config['pretrained_path'] (yacs: LOFTR.BACKBONE.PRETRAINED_PATH)
  3. Any snapshot in the HuggingFace cache directory
  4. timm auto-download (requires network)
"""
from __future__ import annotations

import os
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
from loguru import logger

_TIMM_NAME = "hrnet_w32"
_HF_REPO = "models--timm--hrnet_w32.ms_in1k"


def _find_cached_ckpt() -> Path | None:
    base = Path.home() / ".cache" / "huggingface" / "hub" / _HF_REPO
    for name in ("pytorch_model.bin", "model.safetensors"):
        cands = list(base.rglob(name))
        if cands:
            return cands[0]
    return None


def _freeze_dead_branches(hrnet_model: nn.Module) -> list[str]:
    """Automatically detect and freeze timm HRNet parameters that do not participate in the requested feature outputs.

    features_only + out_indices=(0,1,2) only goes up to 1/8 features, but timm still builds
    deeper transitions (incre_modules) and the stage4 fusion layer; these parameters do not exist
    in the forward graph and never receive gradients, so DDP reports
    "Expected to have finished reduction ... parameters that were not used".
    Parameters with requires_grad=False do not enter DDP buckets, which fully solves the problem,
    and has no extra overhead compared to find_unused_parameters=True.
    """
    frozen: list[str] = []
    with torch.enable_grad():
        for p in hrnet_model.parameters():
            p.requires_grad_(True)
            p.grad = None
        # 64x64: HRNet deepest downsample 1/32 -> 2x2, the whole forward pass can run
        dummy = torch.zeros(1, 3, 64, 64)
        outs = hrnet_model(dummy)
        loss = sum(o.sum() for o in outs)
        loss.backward()
        for name, p in hrnet_model.named_parameters():
            if p.grad is None:
                p.requires_grad_(False)
                frozen.append(name)
        for p in hrnet_model.parameters():
            p.grad = None
    return frozen


def _load_weights(model: nn.Module, path: Path) -> None:
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file
        state = load_file(str(path))
    else:
        state = torch.load(str(path), map_location="cpu")
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    msg = model.load_state_dict(state, strict=False)
    logger.info(
        f"[HRNetPretrained] ImageNet load from {path} "
        f"missing={len(msg.missing_keys)} unexpected={len(msg.unexpected_keys)}"
    )


class HRNetPretrained_8_1_align(nn.Module):
    def __init__(self, config):
        super().__init__()
        block_dims = list(config["block_dims"])  # [64, 128, 256]
        pretrained = bool(config.get("pretrained", True))
        cfg_ckpt = config.get("pretrained_path", None)

        self.hrnet = timm.create_model(
            _TIMM_NAME,
            pretrained=False,
            features_only=True,
            out_indices=(0, 1, 2),  # 1/2, 1/4, 1/8
        )
        if pretrained:
            # Resolve weights path: env > config > HF cache; if none, let timm auto-download
            path = None
            env_ckpt = os.environ.get("ELOFTR_HRNET_CKPT")
            if env_ckpt and Path(env_ckpt).is_file():
                path = Path(env_ckpt)
            elif cfg_ckpt and Path(cfg_ckpt).is_file():
                path = Path(cfg_ckpt)
            else:
                path = _find_cached_ckpt()

            if path is not None:
                _load_weights(self.hrnet, path)
            else:
                logger.info(
                    "[HRNetPretrained] No local weights found, auto-downloading via timm "
                    "hrnet_w32.ms_in1k ..."
                )
                self.hrnet = timm.create_model(
                    _TIMM_NAME, pretrained=True, features_only=True,
                    out_indices=(0, 1, 2),
                )

        # Freeze dead branches that do not produce the requested features (DDP requires every trainable param to be used in backward)
        frozen = _freeze_dead_branches(self.hrnet)
        if frozen:
            logger.info(
                f"[HRNetPretrained] Frozen {len(frozen)} parameters that do not participate in the 1/2/1/4/1/8 "
                f"feature outputs (e.g. {frozen[0]}), avoiding the DDP unused-parameter error"
            )

        # grayscale: first conv is typically conv1 3->64 stride2
        old = self.hrnet.conv1
        new = nn.Conv2d(
            1, old.out_channels, kernel_size=old.kernel_size,
            stride=old.stride, padding=old.padding, bias=old.bias is not None,
        )
        if pretrained and old.weight.shape[1] == 3:
            with torch.no_grad():
                new.weight.copy_(old.weight.mean(dim=1, keepdim=True))
                if old.bias is not None:
                    new.bias.copy_(old.bias)
        self.hrnet.conv1 = new

        # channels already [64,128,256]; keep light 1x1 projectors for flexibility
        self.proj_x1 = nn.Identity() if block_dims[0] == 64 else nn.Conv2d(64, block_dims[0], 1, bias=False)
        self.proj_x2 = nn.Identity() if block_dims[1] == 128 else nn.Conv2d(128, block_dims[1], 1, bias=False)
        self.proj_c = nn.Identity() if block_dims[2] == 256 else nn.Conv2d(256, block_dims[2], 1, bias=False)
        for m in (self.proj_x1, self.proj_x2, self.proj_c):
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")

        tag = "ImageNet" if pretrained else "scratch/random-init"
        logger.info(f"[HRNetPretrained] ready (HRNet-W32, {tag})")

    def forward(self, x):
        _, _, H, W = x.shape
        f1, f2, f3 = self.hrnet(x)  # 1/2, 1/4, 1/8
        feats_x1 = self.proj_x1(f1)
        feats_x2 = self.proj_x2(f2)
        feats_c = self.proj_c(f3)
        if feats_x1.shape[-2:] != (H // 2, W // 2):
            feats_x1 = F.interpolate(feats_x1, size=(H // 2, W // 2), mode="bilinear", align_corners=False)
        if feats_x2.shape[-2:] != (H // 4, W // 4):
            feats_x2 = F.interpolate(feats_x2, size=(H // 4, W // 4), mode="bilinear", align_corners=False)
        if feats_c.shape[-2:] != (H // 8, W // 8):
            feats_c = F.interpolate(feats_c, size=(H // 8, W // 8), mode="bilinear", align_corners=False)
        return {
            "feats_c": feats_c,
            "feats_f": None,
            "feats_x2": feats_x2,
            "feats_x1": feats_x1,
        }
