"""Stage: segmentation correction (frame-level extra prompt re-segmentation).

Independent of the segment stage: reads the correction point files under the project's annotations/
and re-runs SAM3 propagation for the specified videos, replacing masks in place.
masks_swapfix is no longer rebuilt by default (derived data, and the ID swap check is expensive on every rerun):
after correction stale artifacts are deleted directly so prepare falls back to masks;
when needed, segmentation.swapfix_on_correct: true restores rebuilding after each correction.

Rerun semantics are "replay + correction": first seed from the beginning of the clip with the original masks and
propagate forward to the first correction frame to build tracking memory, then apply the positive/negative points
as a correction to the **already tracked mask** at that frame, and finally propagate forward to the end of the clip.
That is, the correction frame's mask is built on its own original trajectory instead of re-segmenting from scratch
with point prompts. Only the first correction frame and later are rewritten; earlier frames keep their original mask
(no reverse re-tracking -- measured to overwrite the first half with degraded results of IoU ~0.76 and ~19% area loss).

No existing segmentation code is modified; only segmentation/sam3_kit/sam3_correct_frame.py is called.
"""
from __future__ import annotations

import datetime as _dt
import shutil
import sys
from pathlib import Path

from ..config import ProjectConfig, VideoSpec
from ..util import log, run_cmd, parse_only

KIT = Path(__file__).resolve().parents[2] / "segmentation" / "sam3_kit"
CORRECTOR = KIT / "sam3_correct_frame.py"
SWAPFIX = KIT / "fix_id_swaps.py"


def corrections_file(cfg: ProjectConfig, v: VideoSpec) -> Path:
    return cfg.cfg_path.parent / "annotations" / f"video_{v.name}_correct_points.json"


def _as_bool(v, default: bool = False) -> bool:
    """Boolean values in the config may be bool, or written as strings."""
    if v is None:
        return default
    if isinstance(v, bool):
        return v
    return str(v).strip().lower() in ("1", "true", "yes", "on")


def has_corrections(p: Path) -> bool:
    if not p.is_file():
        return False
    import json
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    items = d.get("corrections") if isinstance(d, dict) else None
    if items is None:
        items = [d]
    return any(isinstance(i, dict) and (i.get("id_points") or i.get("neg_points")) for i in items)


def _run_one(cfg: ProjectConfig, v: VideoSpec, out_root: Path, gpu: str) -> None:
    seg_cfg = cfg.sec("segmentation")
    corr = corrections_file(cfg, v)
    if not has_corrections(corr):
        log("correct", f"[{v.name}] no correction points, skipping ({corr})")
        return

    masks_dir = out_root / v.name / "masks"
    if not masks_dir.is_dir() or not any(masks_dir.glob("*.png")):
        log("correct", f"[{v.name}] no segmentation results yet; run segment first")
        return

    out_dir = out_root / v.name / "masks_corrected"
    if out_dir.exists():
        shutil.rmtree(out_dir)

    env = {
        "SAM3_CHECKPOINT": str(cfg.resolve(seg_cfg["sam3_ckpt"])),
        "CUDA_VISIBLE_DEVICES": gpu,
        "SAM3_GPU_ID": "0",
    }
    log("correct", f"[{v.name}] re-running segmentation with correction points -> {out_dir}")
    run_cmd([sys.executable, str(CORRECTOR), str(v.frames), str(out_dir), str(corr),
             "--from-masks", str(masks_dir)],
            log_path=out_root / v.name / "correct.log", env_extra=env, cwd=KIT)

    # Replace in place (keeping a backup)
    ts = _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    bak = masks_dir.with_name(f"masks.bak_{ts}")
    masks_dir.rename(bak)
    out_dir.rename(masks_dir)
    log("correct", f"[{v.name}] masks replaced (previous version backed up as: {bak.name})")

    # ID-swap-fix artifact: after correction it must match masks, otherwise prepare (which prefers masks_swapfix)
    # would get the old masks. By default it is not re-run; the derived artifact is deleted so prepare falls back to the corrected masks.
    swap_dir = out_root / v.name / "masks_swapfix"
    if _as_bool(seg_cfg.get("swapfix_on_correct"), default=False):
        if swap_dir.exists():
            shutil.rmtree(swap_dir)
        run_cmd([sys.executable, str(SWAPFIX), str(masks_dir)],
                log_path=out_root / v.name / "swapfix.log", cwd=KIT)
        log("correct", f"[{v.name}] swapfix rebuilt")
    elif swap_dir.exists():
        shutil.rmtree(swap_dir)
        log("correct", f"[{v.name}] removed stale masks_swapfix (prepare will use the corrected masks)")


def run(cfg: ProjectConfig, gpu: str = "0", only: str | None = None) -> None:
    out_root = cfg.out_root() / "segmentation"
    only_names = parse_only(only)
    for v in cfg.videos:
        if only_names and v.name not in only_names:
            continue
        log("correct", f"=== {v.name} ===")
        _run_one(cfg, v, out_root, gpu)
    log("correct", "segmentation correction complete; downstream prepare/train/infer must be re-run with the new masks")
