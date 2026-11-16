"""Stage 5: 指标计算。

评估依赖 sleap_io/sleap_nn（与训练/推理不同的 conda 环境），因此以子进程方式
调用 evaluation/run_eval.py。解释器由环境变量 TAP_PYTHON_SLEAP 指定，
默认就是当前 python（若已装 sleap 依赖）。
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

from ..config import ProjectConfig
from ..util import log, run_cmd

REPO = Path(__file__).resolve().parents[2]


def run(cfg: ProjectConfig, only: str | None = None) -> None:
    py = os.environ.get("TAP_PYTHON_SLEAP", sys.executable)
    cmd = [py, str(REPO / "evaluation" / "run_eval.py"), "--config", str(cfg.cfg_path)]
    if only:
        cmd += ["--only", only]
    run_cmd(cmd, log_path=cfg.out_root() / f"eval{cfg.variant_tag()}.log", cwd=REPO)
    log("eval", f"done, results in {cfg.metrics_dir()}")
