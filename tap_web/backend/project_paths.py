"""项目路径解析。

一个 GUI 项目由 workspace 下的 project.yaml 描述，但真正的流水线代码与
产物可以位于另一个工作仓库（例如 trackanypoint_7worm）。project.yaml 可选：

    web:
      repo_root: /path/to/trackanypoint_7worm
      python: /path/to/python            # 可选，覆盖流水线解释器
      sleap_python: /path/to/python      # 可选，eval 阶段解释器

未设置 repo_root 时回退到 GUI 自身仓库根，保持旧行为。

路径规则与 tap/config.py 一致：
  - 绝对路径原样使用
  - "./" / "../" 开头相对 project.yaml 所在目录
  - 其余相对路径相对工作仓库根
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
        """某视频实际用于展示的预测目录：有平滑产物就优先 <video>_smooth。

        原始预测始终保留在 match/<video>；平滑只是另写一份，可随时删除回退。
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

    # 与 tap/config.py:ProjectConfig.model_config() 保持一致：
    # model_config 只选匹配方式（原版/加速版），backbone 由 training.backbone 叠加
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
