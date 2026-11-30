"""Stage 1: SAM3 双向 fused 矫正分割。

对 config 中每个 train/test 视频，用其 prompt_points.json 描述的播种帧与
正提示点运行 sam3_tracking_kit（bidir），产出每帧每 ID 的 PNG mask；
随后运行 fix_id_swaps.py 做身份交换修复。
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

from ..config import ProjectConfig, VideoSpec
from ..formats import frame_size, validate_point_json, _FRAME_EXTS
from ..util import log, run_cmd, stage_done, mark_done, config_fingerprint, parse_only

KIT = Path(__file__).resolve().parents[2] / "segmentation" / "sam3_kit"
TRACKER = KIT / "sam3_track_fused_v3_bidir.py"
SWAPFIX = KIT / "fix_id_swaps.py"


def _n_frames(v: VideoSpec) -> int:
    return sum(1 for f in v.frames.iterdir()
               if f.is_file() and f.suffix.lower() in _FRAME_EXTS)


def _covered_frames(masks_dir: Path) -> set:
    """mask 命名 frame_000123_id_4 -> 提取已覆盖的帧号集合。"""
    out = set()
    for m in masks_dir.glob("frame_*_id_*.png"):
        parts = m.stem.split("_")
        if len(parts) >= 2:
            try:
                out.add(int(parts[1]))
            except ValueError:
                pass
    return out


def _is_complete(frames_dir: Path, masks_dir: Path) -> bool:
    """mask 是否覆盖帧目录的（几乎）全部帧；中途中断留下的目录判为不完整。"""
    n = sum(1 for f in Path(frames_dir).iterdir()
            if f.is_file() and f.suffix.lower() in _FRAME_EXTS)
    if n <= 0 or not masks_dir.is_dir():
        return False
    return len(_covered_frames(masks_dir)) >= max(1, int(n * 0.98))


def _run_one(cfg: ProjectConfig, v: VideoSpec, out_root: Path, gpu: str) -> None:
    seg_cfg = cfg.sec("segmentation")
    masks_dir = out_root / v.name / "masks"
    swapfix_dir = Path(str(masks_dir) + "_swapfix")

    # 播种点严格校验：单帧、帧号/坐标在范围内、至少一个点
    validate_point_json(v.prompt_points, kind="prompt", n_frames=_n_frames(v),
                        img_wh=frame_size(v.frames))

    # tracker 产物 mask 不完整（含上次中途中断）→ 清空重跑，否则续用
    if not _is_complete(v.frames, masks_dir):
        shutil.rmtree(masks_dir, ignore_errors=True)
        shutil.rmtree(swapfix_dir, ignore_errors=True)  # masks 重跑后 swapfix 随之失效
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

    # 身份交换修复产物不完整 → 补跑；完整 → 跳过
    if _is_complete(v.frames, swapfix_dir):
        log("segment", f"[{v.name}] masks complete"
                       f" ({len(_covered_frames(swapfix_dir))}/{_n_frames(v)} frames), skipping")
        return
    run_cmd([sys.executable, str(SWAPFIX), str(masks_dir)],
            log_path=out_root / v.name / "swapfix.log", cwd=KIT)


def run(cfg: ProjectConfig, gpu: str = "0", only: str | None = None) -> None:
    out_root = cfg.out_root() / "segmentation"
    markers = cfg.out_root() / ".markers"
    fp = config_fingerprint(cfg, "segment")
    only_names = parse_only(only)
    if stage_done(markers, "segment", fp) and not only_names:
        # 按视频清空后项目级标记仍在：缺 mask 的视频要能补跑，不能整体跳过
        missing = [v.name for v in cfg.videos
                   if not _is_complete(v.frames, out_root / v.name / "masks_swapfix")]
        if not missing:
            log("segment", f"already done (fingerprint={fp}), skipping")
            return
        log("segment", f"done marker exists, but these videos lack complete masks; re-running: {', '.join(missing)}")
    videos = cfg.videos
    # test 视频也需要 mask（推理描边/遮挡依赖）
    for v in videos:
        if only_names and v.name not in only_names:
            continue
        log("segment", f"=== {v.role} video: {v.name} ===")
        _run_one(cfg, v, out_root, gpu)
    if not only_names:
        mark_done(markers, "segment", fp)
    log("segment", "segmentation complete for all videos")
