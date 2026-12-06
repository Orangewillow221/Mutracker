#!/usr/bin/env python3
"""trackanypoint 全流程入口。

用法:
  python run_pipeline.py --config configs/project_zzzworm.yaml --stage all
  python run_pipeline.py --config X.yaml --stage segment --gpus 0
  python run_pipeline.py --config X.yaml --stage infer --gpus 0,1 --only test1,test2

阶段: segment -> prepare -> train -> infer -> eval
每阶段产物在 outputs/<dataset.name>/ 下，已完成的分割/推理目录自动跳过。
infer 结束后会自动执行一次遮挡检测（cycle）并生成 *_cycle.txt sidecar，
随后做轨迹平滑，另写 match/<video>_smooth（原始预测不动）。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from tap.config import ProjectConfig  # noqa: E402
from tap.util import gui_notice, log, parse_only  # noqa: E402
from tap.stages import eval as st_eval, infer as st_infer, prepare as st_prepare
from tap.stages import correct as st_correct, cycle as st_cycle, segment as st_segment, train as st_train
from tap.stages import smooth as st_smooth

# all 阶段按这个顺序跑；cycle / smooth 已并入 infer（推理后自动遮挡检测 + 轨迹平滑）
STAGES = ["segment", "prepare", "train", "infer", "eval"]
OPTIONAL_STAGES = ["correct", "cycle", "smooth"]


def prepare_ready(cfg: ProjectConfig) -> bool:
    """prepare 是否已覆盖当前全部训练视频（与 Web 状态页口径一致）。

    新增/换了训练视频时返回 False，auto-prepare 只补导这些视频（prepare 阶段
    自带导出清单，不会把已有视频重复追加）。老项目没有清单时按 prepare_<video>.log
    判断，连日志都没有就保守认为已导出，避免重复 material。
    """
    from tap.stages.prepare import plan_prepare

    out = cfg.out_root()
    base = out / "preparation"
    gen_cfg = Path(__file__).resolve().parent / "configs" / "data" / f"generated_{cfg.name}.py"
    plan = plan_prepare(
        base / "material", base,
        [{"name": v.name, "frames": str(v.frames)} for v in cfg.train_videos],
        gen_cfg.is_file(),
    )
    return bool(plan["ready"])


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Run the TrackAnyPoint pipeline stages (segment / prepare / train / infer / cycle / eval).",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, help="project YAML")
    ap.add_argument("--stage", default="all", choices=STAGES + OPTIONAL_STAGES + ["all"])
    ap.add_argument("--gpus", default="0", help="comma-separated, e.g. 0 or 0,1,2,3,4")
    ap.add_argument("--only", default=None,
                    help="process only the given videos (comma-separated names); train/prepare still run on all videos by role")
    ap.add_argument("--shared-template", dest="shared_template", default="auto",
                    choices=["auto", "on", "off"],
                    help="inference mode: auto = per-video by annotation, on = single-template, off = multi-template")
    ap.add_argument("--resume", dest="resume", default=None,
                    choices=["auto", "best", "last", "off"],
                    help="train: resume full state from a checkpoint (auto = last.ckpt, else best; off = disable)")
    ap.add_argument("--finetune-epochs", type=int, default=None,
                    help="train: weights-only fine-tune from the project best ckpt for N epochs "
                         "(no warmup, LR x0.1)")
    ap.add_argument("--auto-prepare", action="store_true",
                    help="train/infer: run the prepare stage first only if the dataset has not been prepared yet")
    args = ap.parse_args()

    cfg = ProjectConfig.load(args.config)
    # 推理模式：GUI 会按标注方式显式传 on/off；未指定时按每个视频的标注自动判断
    cfg.raw.setdefault("inference", {})["shared_template_mode"] = args.shared_template
    # 续训：GUI 训练卡的开关显式传 auto/off，覆盖 project.yaml 里的 training.resume_from
    if args.resume is not None:
        cfg.raw.setdefault("training", {})["resume_from"] = args.resume
    # train/infer 依赖 prepare 产物：没准备过就先补跑 prepare；已准备则完全跳过
    auto_prepare = bool(args.auto_prepare and args.stage in ("train", "infer"))
    if auto_prepare and prepare_ready(cfg):
        log("pipeline", "prepare artifacts found; skipping auto-prepare (use --stage prepare to rebuild)")
        auto_prepare = False
    if auto_prepare:
        gui_notice("auto_prepare", "auto_prepare")
    check_stages = None if args.stage == "all" else (
        ["prepare", args.stage] if auto_prepare else [args.stage])
    problems = cfg.validate_inputs(check_stages, only=parse_only(args.only))
    if problems:
        for p in problems:
            print(f"[INPUT] {p}")
        return 2

    log("pipeline", f"project={cfg.name} stage={args.stage} gpus={args.gpus}")
    todo = STAGES if args.stage == "all" else [args.stage]
    if auto_prepare:
        todo = ["prepare", *todo]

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
            if args.finetune_epochs and args.resume:
                log("train", "--resume is ignored when --finetune-epochs is set")
            st_train.run(cfg, gpus=args.gpus, finetune_epochs=args.finetune_epochs)
        elif stage == "infer":
            st_infer.run(cfg, gpus=args.gpus, only=args.only)
            # 推理后先做轨迹平滑，另写 <video>_smooth，原始预测保持不动
            st_smooth.run(cfg, only=args.only)
            # 平滑完成后再做遮挡检测（反向匹配），产物为 *_cycle.txt sidecar
            st_cycle.run(cfg, gpus=args.gpus, only=args.only)
        elif stage == "eval":
            st_eval.run(cfg, only=args.only)
        elif stage == "correct":
            st_correct.run(cfg, gpu=args.gpus.split(",")[0].strip(), only=args.only)
        elif stage == "cycle":
            st_cycle.run(cfg, gpus=args.gpus, only=args.only)
        elif stage == "smooth":
            st_smooth.run(cfg, only=args.only)
    log("pipeline", "all done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
