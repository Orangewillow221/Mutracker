"""Workspace abstraction: decouples repo paths so the GUI can run in any directory.

Design notes:
- A workspace is a top-level directory; each project inside it is a subdirectory.
- A project directory contains outputs/ logs/ data/ annotations/ and does not
  depend on the repo layout.
- ProjectConfig needs to do two things:
  1. Accept an optional workspace_root instead of hardcoded REPO_ROOT/outputs/<name>
  2. Move generated_*.py dataset configs written during the prepare stage into the
     project directory instead of writing them back to the repo

This module provides:
- The Workspace / Project abstraction classes
- A thin wrapper over tap.config.ProjectConfig (WorkspaceConfig)
- Path resolution (ensuring all hardcoded project artifacts land inside the
  project directory)
"""
from __future__ import annotations

import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml


# Default workspace: workspace/ at the repo root, sibling of configs and
# checkpoints, so project artifacts follow the repo. Can be overridden via
# TAP_WORKSPACE or --workspace; when installed via pip, point TAP_WORKSPACE at a
# writable directory.
DEFAULT_WORKSPACE = Path(__file__).resolve().parents[2] / "workspace"


@dataclass
class ProjectPaths:
    """Standard directory layout of a project inside a workspace."""
    root: Path                      # <workspace>/<project_name>
    cfg: Path                       # project.yaml
    outputs: Path                   # all stage artifacts (replaces REPO_ROOT/outputs/<name>)
    logs: Path                      # training logs, job logs
    data: Path                      # user-provided raw frame directories, videos
    annotations: Path               # prompt_points.json / anchor_points.json
    configs_data: Path              # generated_*.py dataset config produced by prepare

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
    """Workspace root directory, manages multiple projects."""

    def __init__(self, root: Optional[Path | str] = None):
        self.root = Path(root) if root else DEFAULT_WORKSPACE
        self.root.mkdir(parents=True, exist_ok=True)

    def list_projects(self) -> List[str]:
        return sorted(
            d.name for d in self.root.iterdir()
            if d.is_dir() and (d / "project.yaml").exists()
        )

    def _project_root(self, name: str) -> Optional[Path]:
        """Project name -> project directory inside the workspace.

        Only single-level directory names are accepted: "/", "\\", ".." and
        absolute paths are rejected so get/delete cannot be tricked into paths
        outside the workspace (e.g. name="..").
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
    """Write a minimal usable project.yaml, leaving videos empty for the GUI to fill in."""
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
            "batch_size": 4,     # per-GPU; a single 48GB card can run bs4 (peak ~42GB)
            "model_config": "eloftr_full_sparse",   # accelerated variant (sparse query, same results but faster); the original is eloftr_full
            "backbone": "repvgg",            # repvgg (default) | hrnet
        },
        "inference": {
            "search_radius_px": 0,   # distance limit disabled by default; auto = automatic (adjacent-frame displacement p99.9 x 2), a number = fixed pixels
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
