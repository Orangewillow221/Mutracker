"""Stage 5: metric computation.

Evaluation depends on sleap_io/sleap_nn (a different conda environment from training/inference), so
evaluation/run_eval.py is invoked as a subprocess. The interpreter is given by the TAP_PYTHON_SLEAP env var,
defaulting to the current python (if the sleap dependencies are installed).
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
