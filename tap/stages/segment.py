"""Stage 1: SAM3 bidirectional fused corrected segmentation.

For each train/test video in the config, runs sam3_tracking_kit (bidir) using the seed frame and
positive prompt points described by its prompt_points.json, producing a PNG mask per frame per ID;
then runs fix_id_swaps.py to fix identity swaps.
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
    """mask names frame_000123_id_4 -> extract the set of covered frame numbers."""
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
    """Whether the masks cover (almost) all frames in the frames directory; a directory left by an interrupted run counts as incomplete."""
    n = sum(1 for f in Path(frames_dir).iterdir()
            if f.is_file() and f.suffix.lower() in _FRAME_EXTS)
    if n <= 0 or not masks_dir.is_dir():
        return False
    return len(_covered_frames(masks_dir)) >= max(1, int(n * 0.98))


def _run_one(cfg: ProjectConfig, v: VideoSpec, out_root: Path, gpu: str) -> None:
    seg_cfg = cfg.sec("segmentation")
    masks_dir = out_root / v.name / "masks"
    swapfix_dir = Path(str(masks_dir) + "_swapfix")

    # Strictly validate the seed points: single frame, frame index/coordinates in range, at least one point
    validate_point_json(v.prompt_points, kind="prompt", n_frames=_n_frames(v),
                        img_wh=frame_size(v.frames))

    # tracker masks incomplete (including a previously interrupted run) -> clear and rerun, otherwise reuse
    if not _is_complete(v.frames, masks_dir):
        shutil.rmtree(masks_dir, ignore_errors=True)
        shutil.rmtree(swapfix_dir, ignore_errors=True)  # swapfix becomes invalid once masks are rerun
        masks_dir.mkdir(parents=True, exist_ok=True)
        env = {
            "SAM3_CHECKPOINT": str(cfg.resolve(seg_cfg["sam3_ckpt"])),
            "CUDA_VISIBLE_DEVICES": gpu,
            "SAM3_GPU_ID": "0",  # CUDA_VISIBLE_DEVICES is already mapped, so the kit uses device 0
        }
        if seg_cfg["near_iou"] is None:
            env["SAM3_FRAME0_FIX"] = "0"
        else:
            env["SAM3_FRAME0_NEAR_IOU"] = str(seg_cfg["near_iou"])
        cmd = [sys.executable, str(TRACKER), str(v.frames), str(masks_dir), str(v.prompt_points)]
        run_cmd(cmd, log_path=out_root / v.name / "segment.log", env_extra=env, cwd=KIT)

    # Identity-swap-fix artifact incomplete -> rerun; complete -> skip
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
        # The project-level marker remains after clearing per video: videos missing masks must be re-runnable, not skipped wholesale
        missing = [v.name for v in cfg.videos
                   if not _is_complete(v.frames, out_root / v.name / "masks_swapfix")]
        if not missing:
            log("segment", f"already done (fingerprint={fp}), skipping")
            return
        log("segment", f"done marker exists, but these videos lack complete masks; re-running: {', '.join(missing)}")
    videos = cfg.videos
    # test videos also need masks (inference edge drawing / blackout depend on them)
    for v in videos:
        if only_names and v.name not in only_names:
            continue
        log("segment", f"=== {v.role} video: {v.name} ===")
        _run_one(cfg, v, out_root, gpu)
    if not only_names:
        mark_done(markers, "segment", fp)
    log("segment", "segmentation complete for all videos")
