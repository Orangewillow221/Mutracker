"""Stage 1: SAM3 双向 fused 矫正分割。

对 config 中每个 train/test 视频，用其 prompt_points.json 描述的播种帧与
正提示点运行 sam3_tracking_kit（bidir），产出每帧每 ID 的 PNG mask；
随后运行 fix_id_swaps.py 做身份交换修复。
"""
from __future__ import annotations

import sys
from pathlib import Path

from ..config import ProjectConfig, VideoSpec
from ..util import log, run_cmd, stage_done, mark_done, config_fingerprint

KIT = Path(__file__).resolve().parents[2] / "segmentation" / "sam3_kit"
TRACKER = KIT / "sam3_track_fused_v3_bidir.py"
SWAPFIX = KIT / "fix_id_swaps.py"


def _run_one(cfg: ProjectConfig, v: VideoSpec, out_root: Path, gpu: str) -> None:
    seg_cfg = cfg.sec("segmentation")
    masks_dir = out_root / v.name / "masks"
    if masks_dir.exists() and any(masks_dir.glob("*.png")):
        log("segment", f"[{v.name}] 已存在 mask，跳过分割（删除目录可重跑）")
    else:
        masks_dir.mkdir(parents=True, exist_ok=True)
        env = {
            "SAM3_CHECKPOINT": str(cfg.resolve(seg_cfg["sam3_ckpt"])),
            "CUDA_VISIBLE_DEVICES": gpu,
            "SAM3_GPU_ID": "0",  # CUDA_VISIBLE_DEVICES 已映射，kit 内用 device 0
        }
        if seg_cfg["near_iou"] is None:
            env["SAM3_FRAME0_FIX"] = "0"
        else:
            env["SAM3_FRAME0_NEAR_IOU"] = str(seg_cfg["near_iou"])
        cmd = [sys.executable, str(TRACKER), str(v.frames), str(masks_dir), str(v.prompt_points)]
        run_cmd(cmd, log_path=out_root / v.name / "segment.log", env_extra=env, cwd=KIT)

    swapfix_dir = Path(str(masks_dir) + "_swapfix")
    if swapfix_dir.exists() and any(swapfix_dir.glob("*.png")):
        log("segment", f"[{v.name}] swapfix 已存在，跳过")
        return
    run_cmd([sys.executable, str(SWAPFIX), str(masks_dir)],
            log_path=out_root / v.name / "swapfix.log", cwd=KIT)


def run(cfg: ProjectConfig, gpu: str = "0", only: str | None = None) -> None:
    out_root = cfg.out_root() / "segmentation"
    markers = cfg.out_root() / ".markers"
    fp = config_fingerprint(cfg, "segment")
    if stage_done(markers, "segment", fp) and not only:
        log("segment", f"已完成（fingerprint={fp}），跳过")
        return
    videos = cfg.train_videos + cfg.test_videos
    # test 视频也需要 mask（推理描边/遮挡依赖）
    for v in videos:
        if only and v.name != only:
            continue
        log("segment", f"=== {v.role} video: {v.name} ===")
        _run_one(cfg, v, out_root, gpu)
    if not only:
        mark_done(markers, "segment", fp)
    log("segment", "全部视频分割完成")
