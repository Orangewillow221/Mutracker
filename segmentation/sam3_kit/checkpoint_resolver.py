"""SAM3 权重路径解析 —— 全项目唯一事实来源。

GUI（tap_web）和 CLI 流水线（tap）都通过本模块解析 SAM3 权重，
保证两边用到的是同一个文件、同一套优先级：

    1. project_ckpt   —— 项目设置里的 segmentation.sam3_ckpt（调用方先 resolve 成绝对路径）
    2. 环境变量 SAM3_CHECKPOINT（CLI 子进程传参通道）/ TAP_SAM3_CKPT（旧别名，兼容）
    3. <repo>/checkpoints/sam3.pt
    4. ~/.cache/modelscope/hub/models/facebook/sam3/sam3.pt

返回 (path, existed)：path 是最终选定的路径；existed 表示该文件是否真实存在。
调用方负责在 existed=False 时报错：
  - GUI 端直接提示去项目设置页修正路径（不会悄悄换成别的权重）；
  - CLI 端由 sam3.model_builder 兜底从 HuggingFace 下载。

纯标准库实现，不依赖 torch / sam3，可在无 GPU 的 Web 环境（eloftr_web）直接 import。
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional, Tuple

# segmentation/sam3_kit/checkpoint_resolver.py -> 上溯两级到仓库根
_REPO = Path(__file__).resolve().parents[2]


def default_ckpt_path(repo: Optional[Path] = None) -> Path:
    """仓库内默认权重位置 <repo>/checkpoints/sam3.pt。"""
    root = Path(repo) if repo else _REPO
    return root / "checkpoints" / "sam3.pt"


def modelscope_cache_path() -> Path:
    """modelscope 下载的 sam3 权重缓存位置（与 CLI 历史行为一致）。"""
    return (Path.home() / ".cache" / "modelscope" / "hub" / "models"
            / "facebook" / "sam3" / "sam3.pt")


def resolve_sam3_ckpt(project_ckpt: Optional[str] = None,
                      repo: Optional[Path] = None) -> Tuple[Path, bool]:
    """按统一优先级解析 SAM3 权重路径。

    Args:
        project_ckpt: 项目设置里的权重路径。建议调用方先用各自的 resolve 规则
                      （相对 repo 根 / project.yaml 所在目录）转成绝对路径再传入；
                      传 None 表示不走项目级，直接进入环境变量 / 默认值回退链。
        repo: 仓库根，用于算默认 <repo>/checkpoints/sam3.pt；None 时用本模块所在仓库。

    Returns:
        (path, existed): 选定的路径，以及该文件是否真实存在。
        所有候选都不存在时，返回优先级最高的那个候选（project_ckpt 或默认路径），
        existed=False，交由调用方报错。
    """
    # 指定了项目级路径时：只认它，不存在也不回退——由调用方报错，
    # 避免悄悄换成别的权重，导致 GUI 自动发现与「运行分割」用的不是同一个文件。
    if project_ckpt:
        p = Path(project_ckpt).expanduser()
        return p, p.is_file()

    # 未指定项目级：走环境变量 → 仓库默认 → modelscope 缓存的回退链
    candidates = []
    for envk in ("SAM3_CHECKPOINT", "TAP_SAM3_CKPT"):
        v = os.environ.get(envk)
        if v:
            candidates.append(Path(v).expanduser())
    candidates.append(default_ckpt_path(repo))
    candidates.append(modelscope_cache_path())

    for c in candidates:
        if c.is_file():
            return c, True
    return candidates[0], False
