#!/usr/bin/env python3
"""trackanypoint 全流程入口。

用法:
  python run_pipeline.py --config configs/project_zzzworm.yaml --stage all
  python run_pipeline.py --config X.yaml --stage segment --gpus 0
  python run_pipeline.py --config X.yaml --stage infer --gpus 0,1 --only test1

阶段: segment -> prepare -> train -> infer -> eval
每阶段产物在 outputs/<dataset.name>/ 下，已完成的分割/推理目录自动跳过。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from tap.config import ProjectConfig  # noqa: E402
from tap.util import log  # noqa: E402
from tap.stages import eval as st_eval, infer as st_infer, prepare as st_prepare
from tap.stages import segment as st_segment, train as st_train

STAGES = ["segment", "prepare", "train", "infer", "eval"]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, help="project YAML")
    ap.add_argument("--stage", default="all", choices=STAGES + ["all"])
    ap.add_argument("--gpus", default="0", help="逗号分隔，如 0 或 0,1,2,3,4")
    ap.add_argument("--only", default=None, help="只处理指定名称的单个视频")
    args = ap.parse_args()

    cfg = ProjectConfig.load(args.config)
    problems = cfg.validate_inputs()
    if problems:
        for p in problems:
            print(f"[INPUT] {p}")
        return 2

    log("pipeline", f"project={cfg.name} stage={args.stage} gpus={args.gpus}")
    todo = STAGES if args.stage == "all" else [args.stage]

    for stage in todo:
        log("pipeline", f"===== stage: {stage} =====")
        if stage == "segment":
            st_segment.run(cfg, gpu=args.gpus.split(",")[0].strip(), only=args.only)
        elif stage == "prepare":
            st_prepare.run(cfg, only=args.only)
        elif stage == "train":
            if args.only:
                log("train", "--only 对 train 阶段无效，跳过")
                continue
            st_train.run(cfg, gpus=args.gpus)
        elif stage == "infer":
            st_infer.run(cfg, gpus=args.gpus, only=args.only)
        elif stage == "eval":
            st_eval.run(cfg, only=args.only)
    log("pipeline", "全部完成")
    return 0


if __name__ == "__main__":
    sys.exit(main())
