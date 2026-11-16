#!/usr/bin/env python3
"""trackanypoint 全流程入口。

用法:
  python run_pipeline.py --config configs/project_zzzworm.yaml --stage all
  python run_pipeline.py --config X.yaml --stage segment --gpus 0
  python run_pipeline.py --config X.yaml --stage infer --gpus 0,1 --only test1,test2

阶段: segment -> prepare -> train -> infer -> eval（cycle 为可选的推理后处理）
每阶段产物在 outputs/<dataset.name>/ 下，已完成的分割/推理目录自动跳过。
cycle 需要额外一次反向匹配（耗时≈一次推理），所以不并入 all，需显式 --stage cycle。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from tap.config import ProjectConfig  # noqa: E402
from tap.util import log, parse_only  # noqa: E402
from tap.stages import eval as st_eval, infer as st_infer, prepare as st_prepare
from tap.stages import correct as st_correct, cycle as st_cycle, segment as st_segment, train as st_train

# all 阶段按这个顺序跑；cycle 不在其中
STAGES = ["segment", "prepare", "train", "infer", "eval"]
OPTIONAL_STAGES = ["correct", "cycle"]


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Run the TrackAnyPoint pipeline stages (segment / prepare / train / infer / cycle / eval).",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, help="project YAML")
    ap.add_argument("--stage", default="all", choices=STAGES + OPTIONAL_STAGES + ["all"])
    ap.add_argument("--gpus", default="0", help="comma-separated, e.g. 0 or 0,1,2,3,4")
    ap.add_argument("--only", default=None,
                    help="process only the given videos (comma-separated names); train/prepare still run on all videos by role")
    args = ap.parse_args()

    cfg = ProjectConfig.load(args.config)
    problems = cfg.validate_inputs(None if args.stage == "all" else [args.stage],
                                   only=parse_only(args.only))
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
                log("train", "--only has no effect on the train stage, skipping")
                continue
            st_train.run(cfg, gpus=args.gpus)
        elif stage == "infer":
            st_infer.run(cfg, gpus=args.gpus, only=args.only)
        elif stage == "eval":
            st_eval.run(cfg, only=args.only)
        elif stage == "correct":
            st_correct.run(cfg, gpu=args.gpus.split(",")[0].strip(), only=args.only)
        elif stage == "cycle":
            st_cycle.run(cfg, gpus=args.gpus, only=args.only)
    log("pipeline", "all done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
