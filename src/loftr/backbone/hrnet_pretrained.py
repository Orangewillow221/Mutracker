"""ImageNet-pretrained HRNet-W32 backbone adapted for EloFTR.

Uses timm hrnet_w32.ms_in1k weights. With features_only=True the reductions
already match EloFTR:
  feats_x1: 1/2, C=64  -> block_dims[0]
  feats_x2: 1/4, C=128 -> block_dims[1]
  feats_c:  1/8, C=256 -> block_dims[2]

权重查找顺序：
  1. 环境变量 ELOFTR_HRNET_CKPT
  2. config['pretrained_path']（yacs: LOFTR.BACKBONE.PRETRAINED_PATH）
  3. HuggingFace 缓存目录中的任意 snapshot
  4. timm 自动下载（需要网络）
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
    """自动检测并冻结不参与所请求特征输出的 timm HRNet 参数。

    features_only + out_indices=(0,1,2) 只取到 1/8 特征，但 timm 仍会构建
    更深的 transition（incre_modules）与 stage4 融合层，这些参数在 forward
    图中不存在、永远拿不到梯度，DDP 会报
    "Expected to have finished reduction ... parameters that were not used"。
    requires_grad=False 的参数不进入 DDP bucket，可彻底解决该问题，且比
    find_unused_parameters=True 没有额外开销。
    """
    frozen: list[str] = []
    with torch.enable_grad():
        for p in hrnet_model.parameters():
            p.requires_grad_(True)
            p.grad = None
        # 64x64：HRNet 最深下采样 1/32 -> 2x2，可走完整条 forward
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
            # 解析权重路径：env > config > HF cache；都没有则让 timm 自动下载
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
                    "[HRNetPretrained] 本地未找到权重，通过 timm 自动下载 "
                    "hrnet_w32.ms_in1k ..."
                )
                self.hrnet = timm.create_model(
                    _TIMM_NAME, pretrained=True, features_only=True,
                    out_indices=(0, 1, 2),
                )

        # 冻结不产出所请求特征的死分支（DDP 要求每个可训练参数都参与反传）
        frozen = _freeze_dead_branches(self.hrnet)
        if frozen:
            logger.info(
                f"[HRNetPretrained] 冻结 {len(frozen)} 个不参与 1/2/1/4/1/8 "
                f"特征输出的参数（如 {frozen[0]} 等），避免 DDP unused-parameter 报错"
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
