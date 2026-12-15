"""Job progress estimation.

Pipeline scripts are not instrumented, so progress is estimated from "disk
artifact counts + log parsing":
  - segment: masked frames / total frames (masks named frame_000123_id_3.png)
  - prepare: material pair count / (total frames x number of IDs)
  - train  : log Epoch N (or the epoch of existing ckpts) / training.epochs
  - infer  : prediction file count / total frames
  - cycle  : frames covered by *_cycle.txt / predicted frames
  - smooth : predicted frames under <video>_smooth / raw predicted frames
  - eval   : videos whose RMSE has been printed in the log / test videos with gt
For stage=all, the current sub-stage is taken from the last "===== stage: X ====="
in the log.

All counts are cached for 2 seconds, so an SSE refresh every 0.5s does not rescan
the disk repeatedly.
"""
from __future__ import annotations

import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

_CACHE: Dict[str, tuple] = {}
_TTL = 2.0

_MASK_RE = re.compile(r"frame_(\d+)_id_\d+\.png$")
_PRED_RE = re.compile(r"frameB_(\d+)_id_\d+_pred\.txt$")
_CYCLE_RE = re.compile(r"frameB_(\d+)_id_\d+_cycle\.txt$")
_STAGE_RE = re.compile(r"=====\s*stage:\s*(\w+)\s*=====")
# Match only standalone "Epoch N" (tqdm progress bars / epoch end notices).
# Must exclude argument names like "<xxx>_epoch 1": the start of the training log
# echoes the whole command, where --check_val_every_n_epoch 1 would be mistaken for
# one completed epoch, making the progress bar show epoch 2 right away.
_EPOCH_RE = re.compile(r"(?<![A-Za-z0-9_])[Ee]poch\s+(\d+)")
_STAGES = ["segment", "prepare", "train", "infer", "cycle", "smooth", "eval", "correct"]


def _cached(key: str, fn) -> Any:
    now = time.time()
    hit = _CACHE.get(key)
    if hit and now - hit[0] < _TTL:
        return hit[1]
    try:
        val = fn()
    except OSError:
        val = 0
    _CACHE[key] = (now, val)
    return val


def _n_files(d: Path) -> int:
    if not d.is_dir():
        return 0
    return _cached(f"n::{d}", lambda: sum(1 for e in os.scandir(d) if e.is_file()))


def _mask_frames(d: Path) -> int:
    if not d.is_dir():
        return 0

    def go() -> int:
        seen = set()
        with os.scandir(d) as it:
            for e in it:
                m = _MASK_RE.search(e.name)
                if m:
                    seen.add(m.group(1))
        return len(seen)

    return _cached(f"mask::{d}", go)


def _n_glob(d: Path, pattern: str) -> int:
    if not d.is_dir():
        return 0
    return _cached(f"glob::{d}::{pattern}", lambda: sum(1 for _ in d.glob(pattern)))


def _pred_frames(d: Path) -> int:
    """Inferred frame count: each frame writes one *_pred.txt per ID, so counting must
    be deduplicated by frame number, otherwise the n_ids (default 5) duplicate count
    makes the progress bar 5x too fast."""
    if not d.is_dir():
        return 0

    def go() -> int:
        seen = set()
        for p in d.rglob("*_pred.txt"):
            m = _PRED_RE.search(p.name)
            if m:
                seen.add(m.group(1))
        return len(seen)

    return _cached(f"predf::{d}", go)


def _cycle_frames(d: Path) -> int:
    """Number of frames whose cycle consistency has been computed (one *_cycle.txt per ID per frame)."""
    if not d.is_dir():
        return 0

    def go() -> int:
        seen = set()
        for p in d.rglob("*_cycle.txt"):
            m = _CYCLE_RE.search(p.name)
            if m:
                seen.add(m.group(1))
        return len(seen)

    return _cached(f"cyclef::{d}", go)


def _current_stage(stage: str, lines: List[str]) -> str:
    """The last stage marker in the log takes precedence.

    Single-stage jobs also print the marker (run_pipeline prints
    "===== stage: X =====" for every stage); when train/infer auto-runs prepare,
    job.stage is still train, but prepare appears first in the log, so the progress
    basis must switch to prepare, otherwise the bar would show the previous
    training's epoch.
    """
    cur = None
    for ln in lines:
        m = _STAGE_RE.search(ln)
        if m:
            cur = m.group(1)
    return cur or ("segment" if stage == "all" else stage)


def _max_epoch(lines: List[str], log_dir: Path) -> int:
    ep = -1
    for ln in lines:
        for m in _EPOCH_RE.finditer(ln):
            ep = max(ep, int(m.group(1)))
    if log_dir.is_dir():
        for ck in log_dir.glob("version_*/checkpoints/epoch=*.ckpt"):
            m = re.search(r"epoch=(\d+)", ck.name)
            if m:
                ep = max(ep, int(m.group(1)))
    return ep


def _first_correction_frame(cfg_path: Path, video_name: str) -> Optional[int]:
    """First correction frame: correct only rewrites from this frame to the end; earlier frames keep their original masks."""
    p = cfg_path.parent / "annotations" / f"video_{video_name}_correct_points.json"
    if not p.is_file():
        return None

    def go() -> Optional[int]:
        import json

        d = json.loads(p.read_text(encoding="utf-8"))
        items = d.get("corrections") if isinstance(d, dict) else None
        if items is None:
            items = [d]
        frames = []
        for i in items:
            if not isinstance(i, dict):
                continue
            f = i.get("frame_idx", i.get("frame"))
            if f is not None:
                frames.append(int(f))
        return min(frames) if frames else None

    try:
        return _cached(f"corrf::{p}", go)
    except (OSError, ValueError):
        return None


def compute_progress(project: str, stage: str, only: Optional[str],
                     lines: List[str]) -> Optional[Dict[str, Any]]:
    from .project_paths import load_project

    ref = load_project(project)
    raw = ref.raw
    ds = raw.get("dataset") or {}
    vids = ds.get("videos") or (ds.get("train_videos") or []) + (ds.get("test_videos") or [])
    names = {x.strip() for x in only.split(",") if x.strip()} if only else None
    videos = [v for v in vids if not names or v.get("name") in names]
    n_ids = max(len(ds.get("ids") or []), 1)
    if not videos:
        return None
    cur_stage = _current_stage(stage, lines)

    n_frames = sum(_n_files(ref.resolve(v["frames"])) for v in videos if v.get("frames"))
    seg_frames = sum(_mask_frames(ref.out / "segmentation" / (v.get("name") or "") / "masks")
                     for v in videos)

    cur = total = 0
    label = ""
    if cur_stage == "segment":
        cur, total = seg_frames, n_frames
        label = f"Segmented {seg_frames}/{n_frames} frames"
    elif cur_stage == "prepare":
        pairs = _n_glob(ref.out / "preparation" / "material", "*_mask.png")
        total = n_frames * n_ids
        cur = pairs
        label = f"Materials {pairs}/{total} pairs"
    elif cur_stage == "train":
        epochs = int((raw.get("training") or {}).get("epochs") or 0)
        ep = _max_epoch(lines, ref.log_dir)
        # Lightning epochs are 0-based, so display them 1-based; the train stage counts
        # at least round 1 so "epoch 0" is not shown before the first progress update.
        done = max(ep + 1, 1)
        cur, total = done, epochs
        label = f"epoch {done}/{epochs}"
    elif cur_stage == "infer":
        cur = sum(_pred_frames(ref.match_dir / (v.get("name") or "")) for v in videos)
        total = n_frames
        label = f"Inferred {cur}/{total} frames"
    elif cur_stage == "cycle":
        # Reverse matching writes one *_cycle.txt per ID per frame, deduplicated by frame
        cur = sum(_cycle_frames(ref.match_dir / (v.get("name") or "")) for v in videos)
        total = sum(_pred_frames(ref.match_dir / (v.get("name") or "")) for v in videos) or n_frames
        label = f"Cycle checked {cur}/{total} frames"
    elif cur_stage == "eval":
        # Each evaluated video prints one line "... RMSE(all)=..."; the total is the
        # number of test videos with gt.
        # eval does not accept --only (with stage=all it evaluates all gt videos), so
        # it is not filtered by only.
        total = sum(1 for v in vids if v.get("gt"))
        cur = min(sum(1 for ln in lines if "RMSE(all)=" in ln), total)
        label = f"Evaluated {cur}/{total} videos"
    elif cur_stage == "smooth":
        # Smoothed output is written separately to <video>_smooth, so progress is
        # smoothed frames / raw predicted frames
        cur = sum(_pred_frames(ref.match_dir / f"{v.get('name')}_smooth") for v in videos)
        total = sum(_pred_frames(ref.match_dir / (v.get("name") or "")) for v in videos) or n_frames
        label = f"Smoothed {cur}/{total} frames"
    elif cur_stage == "correct":
        # Correction only rewrites "first correction frame -> end of clip", so the
        # progress bar counts that span instead of the whole video
        fixed = 0
        total = 0
        for v in videos:
            name = v.get("name") or ""
            n = _n_files(ref.resolve(v["frames"])) if v.get("frames") else 0
            first = _first_correction_frame(ref.cfg_path, name)
            if n <= 0 or first is None:
                continue
            span = max(n - first, 0)
            done = _mask_frames(ref.out / "segmentation" / name / "masks_corrected")
            fixed += min(done, span)
            total += span
        if total <= 0:  # fall back to the whole clip when correction frame info is unavailable
            fixed = sum(_mask_frames(ref.out / "segmentation" / (v.get("name") or "") / "masks_corrected")
                        for v in videos)
            total = n_frames
        label = f"Corrected {fixed}/{total} frames (from first correction frame)"
        cur = fixed

    if total <= 0:
        return None

    # Show at most 99% while running: multi-pass segmentation and the final flush to
    # disk are not really finished, so 100% is left to jobs.refresh_progress when the
    # job state becomes done.
    pct = min(round(min(cur / total, 1.0) * 100, 1), 99.0)
    return {
        "stage": cur_stage,
        "stage_index": (_STAGES.index(cur_stage) + 1) if cur_stage in _STAGES else 0,
        "n_stages": len(_STAGES),
        "cur": int(min(cur, total)),
        "total": int(total),
        "pct": pct,
        "label": label,
    }
