"""Project path resolution.

A GUI project is described by project.yaml inside the workspace, but the actual
pipeline code and artifacts may live in another working repository (e.g.
mutracker_7worm). project.yaml optionally supports:

    web:
      repo_root: /path/to/mutracker_7worm
      python: /path/to/python            # optional, overrides the pipeline interpreter
      sleap_python: /path/to/python      # optional, interpreter for the eval stage

When repo_root is not set it falls back to the GUI's own repo root, preserving
the old behavior.

Path rules match tap/config.py:
  - absolute paths are used as-is
  - paths starting with "./" / "../" are relative to the directory of project.yaml
  - all other relative paths are relative to the working repo root
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

import yaml
from fastapi import HTTPException

from . import configs as _cfg

GUI_REPO = Path(__file__).resolve().parents[2]


@dataclass
class ProjectRef:
    project: str
    cfg_path: Path
    cfg_dir: Path
    raw: Dict[str, Any]
    repo: Path
    name: str
    variant: str
    out: Path
    log_dir: Path

    @property
    def match_dir(self) -> Path:
        return self.out / f"match{self.variant}"

    def match_dir_for(self, video: str) -> Path:
        """Prediction directory actually shown for a video: prefer <video>_smooth when smoothed output exists.

        Raw predictions are always kept in match/<video>; smoothing only writes an
        extra copy, so it can be deleted at any time to fall back.
        """
        smooth = self.match_dir / f"{video}_smooth"
        if smooth.is_dir() and any(smooth.glob("id_*/frameB_*_pred.txt")):
            return smooth
        return self.match_dir / video

    @property
    def metrics_dir(self) -> Path:
        return self.out / f"metrics{self.variant}"

    @property
    def web(self) -> Dict[str, Any]:
        return self.raw.get("web") or {}

    def python(self) -> Optional[str]:
        return self.web.get("python")

    def sleap_python(self) -> Optional[str]:
        return self.web.get("sleap_python")

    def resolve(self, p: str) -> Path:
        return resolve_path(p, self.cfg_dir, self.repo)


def resolve_path(p: str, cfg_dir: Path, repo: Path) -> Path:
    pp = Path(p).expanduser()
    if pp.is_absolute():
        return pp
    if p.startswith(("./", "../")):
        return (cfg_dir / pp).resolve()
    return (repo / pp).resolve()


def load_project(project: str) -> ProjectRef:
    cfg_path = _cfg.DEFAULT_WORKSPACE / project / "project.yaml"
    if not cfg_path.is_file():
        raise HTTPException(404, f"Project not found: {project}")
    raw = yaml.safe_load(cfg_path.read_text()) or {}

    ds = raw.get("dataset") or {}
    name = str(ds.get("name") or project)

    web = raw.get("web") or {}
    repo = Path(str(web.get("repo_root") or GUI_REPO)).expanduser()
    if not repo.is_absolute():
        repo = (cfg_path.parent / repo).resolve()
    else:
        repo = repo.resolve()

    # Consistent with tap/config.py:ProjectConfig.model_config():
    # model_config only selects the matching method (original/accelerated);
    # backbone is layered in from training.backbone
    model_cfg = str((raw.get("training") or {}).get("model_config") or "eloftr_full")
    backbone = str((raw.get("training") or {}).get("backbone") or "repvgg").strip().lower()
    if backbone.startswith("hrnet"):
        model_cfg = ("eloftr_full_sparse_hrnet" if model_cfg == "eloftr_full_sparse"
                     else "eloftr_hrnet_pretrained")
    variant = "" if model_cfg == "eloftr_full" else "_" + model_cfg

    out = repo / "outputs" / name
    log_dir = repo / "logs" / "tb_logs" / (name + variant)

    return ProjectRef(
        project=project,
        cfg_path=cfg_path,
        cfg_dir=cfg_path.parent,
        raw=raw,
        repo=repo,
        name=name,
        variant=variant,
        out=out,
        log_dir=log_dir,
    )
