"""Workspace 抽象：解耦 repo 路径，让 GUI 可以在任意目录跑。

设计思路：
- 一个 workspace 是一个顶层目录，里面每个项目是一个子目录。
- 项目目录内置 outputs/ logs/ data/ annotations/，不依赖 repo 结构。
- ProjectConfig 需要做两件事：
  1. 接受一个可选的 workspace_root，替代硬编码的 REPO_ROOT/outputs/<name>
  2. prepare 阶段写入的 generated_*.py dataset config 移到项目目录，不再写回 repo

本模块提供：
- Workspace / Project 抽象类
- 对 tap.config.ProjectConfig 的薄包装（WorkspaceConfig）
- 路径解析（保证所有硬编码的项目产物都落到项目目录内）
"""
from __future__ import annotations

import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml


# 默认 workspace：仓库根下的 workspace/，与 configs、checkpoints 同级，
# 项目产物跟着仓库走。可通过 TAP_WORKSPACE 或 --workspace 覆盖；
# 从 pip 安装运行时请用 TAP_WORKSPACE 指到可写目录。
DEFAULT_WORKSPACE = Path(__file__).resolve().parents[2] / "workspace"


@dataclass
class ProjectPaths:
    """一个项目在 workspace 内的标准目录结构。"""
    root: Path                      # <workspace>/<project_name>
    cfg: Path                       # project.yaml
    outputs: Path                   # 所有阶段产物（替代 REPO_ROOT/outputs/<name>）
    logs: Path                      # 训练日志、任务日志
    data: Path                      # 用户放入的原始帧目录、视频
    annotations: Path               # prompt_points.json / anchor_points.json
    configs_data: Path              # prepare 生成的 generated_*.py dataset config

    @classmethod
    def create(cls, project_root: Path) -> "ProjectPaths":
        return cls(
            root=project_root,
            cfg=project_root / "project.yaml",
            outputs=project_root / "outputs",
            logs=project_root / "logs",
            data=project_root / "data",
            annotations=project_root / "annotations",
            configs_data=project_root / "configs_data",
        )

    def ensure(self) -> None:
        for p in [self.outputs, self.logs, self.data, self.annotations, self.configs_data]:
            p.mkdir(parents=True, exist_ok=True)


class Workspace:
    """workspace 根目录，管理多个项目。"""

    def __init__(self, root: Optional[Path | str] = None):
        self.root = Path(root) if root else DEFAULT_WORKSPACE
        self.root.mkdir(parents=True, exist_ok=True)

    def list_projects(self) -> List[str]:
        return sorted(
            d.name for d in self.root.iterdir()
            if d.is_dir() and (d / "project.yaml").exists()
        )

    def _project_root(self, name: str) -> Optional[Path]:
        """项目名 → workspace 下的项目目录。

        只接受单层目录名：拒绝 "/"、"\\"、".."、绝对路径等写法，避免
        get/delete 被构造成 workspace 之外的路径（例如 name=".."）。
        """
        if not name or name in (".", "..") or "/" in name or "\\" in name \
                or Path(name).is_absolute():
            return None
        p = self.root / name
        return p if (p / "project.yaml").exists() else None

    def get_project(self, name: str) -> Optional[ProjectPaths]:
        p = self._project_root(name)
        return ProjectPaths.create(p) if p is not None else None

    def create_project(self, name: str) -> ProjectPaths:
        p = self.root / name
        if p.exists():
            raise FileExistsError(f"Project already exists: {p}")
        paths = ProjectPaths.create(p)
        paths.ensure()
        return paths

    def delete_project(self, name: str) -> bool:
        p = self._project_root(name)
        if p is None:
            return False
        shutil.rmtree(p)
        return True


def write_default_project_yaml(paths: ProjectPaths, name: str, ids: List[int],
                               training_hint: Optional[str] = None) -> Path:
    """写一个最小可用的 project.yaml，留空 videos 给 GUI 填。"""
    default: Dict[str, Any] = {
        "dataset": {
            "name": name,
            "ids": ids,
            "videos": [],
        },
        "segmentation": {
            "sam3_ckpt": "checkpoints/sam3.pt",
            "near_iou": 0.35,
            "bidir": True,
        },
        "preparation": {
            "val_pairs": 200,
            "num_keypoints": 12,
        },
        "training": {
            "epochs": 600,
            "batch_size": 4,     # per-GPU；单卡 48GB 可跑 bs4（峰值约 42GB）
            "model_config": "eloftr_full_sparse",   # 加速版（稀疏 query，结果等价但更快）；原版为 eloftr_full
            "backbone": "repvgg",            # repvgg（默认）| hrnet
        },
        "inference": {
            "search_radius_px": 0,   # 距离限制默认关闭；auto=自动（相邻帧位移 p99.9×2），数值=固定像素
            "ckpt": "best",
        },
        "evaluation": {
            "keypoints_per_id": 3,
            "metrics": ["rmse_all", "hota3d"],
        },
    }
    if training_hint:
        default["training"]["model_config"] = training_hint
    paths.cfg.write_text(yaml.safe_dump(default, allow_unicode=True, sort_keys=False))
    return paths.cfg
