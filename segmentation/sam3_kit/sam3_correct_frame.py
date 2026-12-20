#!/usr/bin/env python3
"""SAM3 frame-level correction re-segmentation -- append prompts to existing
segmentation results and re-propagate.

Fully self-contained implementation; it does **not** modify existing segmentation
code such as sam3_track_fused_v3*.py, and only reuses its side-effect-free helper
functions (build temp video, read frames, save masks, create predictor).

Purpose: after a full segmentation run, if some animal's mask on a certain frame is
wrong, add a few positive (or negative) points on that frame so SAM3 corrects it on
top of the **existing tracking trajectory**, then propagate the corrected trajectory.

How it works ("replay + correct", i.e. SAM3's native correct-tracked-masks semantics):
  1. Find the earliest frame S on which every ID has a mask, and seed it with the
     [original masks] (add_new_mask);
  2. Propagate forward from S to the first corrected frame F -- this pass only builds
     up tracking memory, and the produced masks are **not written to disk**, so frames
     before F keep their original segmentation results;
  3. On F: IDs that are not corrected are anchored once more with the [original mask];
     corrected IDs get extra positive/negative points. Because this frame has already
     been tracked at this point, SAM3 treats the point prompt as a correction to the
     **already tracked mask** (see the is_init_cond_frame branch in
     sam3_tracking_predictor), i.e. it corrects on top of the original mask instead of
     segmenting from scratch with the points;
  4. Continue propagating forward from F and write to disk, repeating step 3 whenever
     another corrected frame is met;
  5. Frames **before** a corrected frame are never touched (copied verbatim from
     --from-masks). No backward propagation: reverse re-tracking would overwrite the
     first half with clearly worse masks (measured IoU~0.76, area shrinks by ~19%), and
     the correction points themselves cannot change earlier frames anyway.

Usage:
  python sam3_correct_frame.py <frames_dir> <masks_out_dir> <corrections.json> \
      [--from-masks <existing masks dir>]

corrections.json:
  {
    "corrections": [
      {"frame_idx": 120,
       "id_points":  {"3": [[x, y], ...]},     # extra positive points (on the target)
       "neg_points": {"3": [[x, y], ...]}}     # extra negative points (on the false positive)
    ]
  }
  A single entry without the "corrections" wrapper is also accepted:
  {"frame_idx": ..., "id_points": ...}

Env vars (consistent with the existing kit):
  SAM3_CHECKPOINT  checkpoint path (defaults to sam3_track_auto_recover's default)
  SAM3_GPU_ID      logical GPU index after CUDA_VISIBLE_DEVICES mapping (default 0)
  SAM3_MAX_FRAMES  optional, limit the number of processed frames (for debugging)
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

# Put temporary files in the system temp directory
_TMP = tempfile.gettempdir()
if os.path.isdir(_TMP):
    tempfile.tempdir = _TMP

import sam3_track_auto_recover as ar  # noqa: E402


def log(msg: str) -> None:
    print(f"[correct] {msg}", flush=True)


def load_corrections(path: Path) -> dict:
    """Read correction points, returning {frame_idx: {"pos": {id: Nx2}, "neg": {id: Nx2}}}."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    items = data.get("corrections") if isinstance(data, dict) and "corrections" in data else [data]

    out: dict = {}
    for it in items:
        if not isinstance(it, dict):
            continue
        fidx = int(it.get("frame_idx", it.get("ann_frame_idx", 0)))
        pos = {int(k): np.asarray(v, dtype=float).reshape(-1, 2)
               for k, v in (it.get("id_points") or {}).items()}
        neg = {int(k): np.asarray(v, dtype=float).reshape(-1, 2)
               for k, v in (it.get("neg_points") or {}).items()}
        # Backward-compatible with the legacy field name
        for k, v in (it.get("additional_points") or {}).items():
            pos.setdefault(int(k), np.asarray(v, dtype=float).reshape(-1, 2))
        if not pos and not neg:
            continue
        ent = out.setdefault(fidx, {"pos": {}, "neg": {}})
        for k, v in pos.items():
            ent["pos"][k] = np.vstack([ent["pos"][k], v]) if k in ent["pos"] else v
        for k, v in neg.items():
            ent["neg"][k] = np.vstack([ent["neg"][k], v]) if k in ent["neg"] else v
    return dict(sorted(out.items()))


def _mask_path(masks_dir: Path, frame_idx: int, oid: int) -> Path:
    return masks_dir / f"frame_{int(frame_idx):06d}_id_{int(oid)}.png"


def read_mask(masks_dir: Path, frame_idx: int, oid: int):
    p = _mask_path(masks_dir, frame_idx, oid)
    if not p.is_file():
        return None
    m = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
    if m is None:
        return None
    b = m > 127
    return b if int(b.sum()) >= 10 else None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("frames_dir", help="Frames directory (00000.png ...)")
    ap.add_argument("masks_out_dir", help="Output directory for corrected masks")
    ap.add_argument("corrections", help="Corrections JSON")
    ap.add_argument("--from-masks", default=None,
                    help="Existing masks directory (default = masks_out_dir; if different, only read from it, never write)")
    args = ap.parse_args()

    frames_dir = Path(args.frames_dir)
    out_dir = Path(args.masks_out_dir)
    src_dir = Path(args.from_masks) if args.from_masks else out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    corr = load_corrections(Path(args.corrections))
    if not corr:
        log("No corrections; exiting")
        return 1
    log(f"Corrected frames: {list(corr)}, source masks: {src_dir}")

    frame_files = ar.collect_frame_files(frames_dir)
    if not frame_files:
        raise RuntimeError(f"No images in frames directory: {frames_dir}")
    n_frames = len(frame_files)
    max_track = int(os.environ.get("SAM3_MAX_FRAMES", "0") or "0")
    if max_track > 0:
        n_frames = min(n_frames, max_track)
    for f in corr:
        if not (0 <= f < n_frames):
            raise RuntimeError(f"Corrected frame {f} is out of range (video has {n_frames} frames)")

    # -- Collect the IDs to track: those in corrections + those with masks on corrected
    #    frames + those with masks at the start of the clip --
    def _ids_at(fi: int) -> set:
        s = set()
        for p in src_dir.glob(f"frame_{int(fi):06d}_id_*.png"):
            try:
                s.add(int(p.stem.split("_id_")[-1]))
            except ValueError:
                pass
        return s

    first_corr = min(corr)
    ids = set()
    for f, ent in corr.items():
        ids |= set(ent["pos"]) | set(ent["neg"])
        ids |= _ids_at(f)
    ids |= _ids_at(0)
    if not ids:
        log("No usable IDs (neither corrections nor existing masks); exiting")
        return 1
    ar.ALL_IDS = sorted(ids)
    ar.save_per_frame_id_masks = True
    ar.per_frame_id_masks_dir = str(out_dir)
    log(f"Tracking IDs: {ar.ALL_IDS}")

    # -- Find the replay start S: walk back from the frame before the first corrected
    # frame and take the nearest frame where "all IDs have masks".
    # S must be < first_corr: only a forward replay (including the start frame) reaches
    # first_corr and marks it as already tracked (frames_already_tracked), so that the
    # correction points take the "correct on the existing mask" branch instead of
    # "segment from scratch".
    # Searching backwards from close by keeps the replay distance minimal, avoiding a
    # full replay from the start of the clip.
    seed_idx, best_cov = 0, -1
    for fi in range(first_corr - 1, -1, -1):
        cov = len(ids & _ids_at(fi))
        if cov > best_cov:
            seed_idx, best_cov = fi, cov
        if cov == len(ids):
            break
    log(f"Replay start S={seed_idx} ({best_cov}/{len(ids)} IDs have original masks, "
        f"{first_corr - seed_idx} frames before the first corrected frame), first corrected frame F={first_corr}")

    gpu_env = os.environ.get("SAM3_GPU_ID", "0").strip()
    try:
        gpus_to_use = [int(gpu_env)]
    except ValueError:
        gpus_to_use = [0]
    if gpus_to_use[0] >= torch.cuda.device_count():
        gpus_to_use = [0]

    try:
        first = ar._read_rgb(frame_files, 0)
        if first is None:
            raise RuntimeError("Could not read the first frame")
        height, width = first.shape[:2]
        log(f"Video {width}x{height}, {len(frame_files)} frames total (processing {n_frames})")

        predictor = ar.create_predictor_with_cpu_offload(
            checkpoint_path=ar.checkpoint_path, gpus_to_use=gpus_to_use)
        state = predictor.init_state(
            video_path=str(frames_dir),
            offload_video_to_cpu=True,
            offload_state_to_cpu=True,
            async_loading_frames=True,
        )
        predictor.clear_all_points_in_video(state)
        log("Inference state ready")

        # -- 1. Seed the replay start S with the original masks --
        seeded = []
        for oid in ar.ALL_IDS:
            m = read_mask(src_dir, seed_idx, oid)
            if m is None:
                continue
            predictor.add_new_mask(
                inference_state=state, frame_idx=seed_idx, obj_id=int(oid),
                mask=torch.from_numpy(m.astype(np.float32)),
            )
            seeded.append(oid)
        log(f"  S={seed_idx}: seeded {len(seeded)} IDs from original masks {seeded}")
        if not seeded:
            raise RuntimeError("No original masks at the replay start; cannot build tracking memory")

        n_written = 0

        def _propagate(start: int, count: int, reverse: bool, save: bool) -> int:
            """Propagate one segment. With save=False only tracking memory is built, nothing is written."""
            nonlocal n_written
            if count <= 0:
                return 0
            n = 0
            for frame_idx, obj_ids, _, video_res_masks, _ in predictor.propagate_in_video(
                    state, start_frame_idx=start, max_frame_num_to_track=count,
                    reverse=reverse, propagate_preflight=True):
                if save:
                    d = {}
                    for i, oid in enumerate(obj_ids):
                        mt = video_res_masks[i]
                        if hasattr(mt, "detach"):
                            mt = mt.detach()
                        d[int(oid)] = ar.mask_to_uint8((mt > 0.0).cpu().numpy())
                    ar._save_frame_masks(int(frame_idx), d)
                    n_written += 1
                n += 1
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            return n

        def _apply_correction(f: int, ent: dict, seed_others: bool) -> None:
            """Correct an already tracked frame: non-corrected IDs may be re-anchored to their
            original mask, corrected IDs get extra points."""
            nonlocal n_written
            corrected = set(ent["pos"]) | set(ent["neg"])
            if seed_others:
                anchored = []
                for oid in ar.ALL_IDS:
                    if oid in corrected:
                        continue
                    m = read_mask(src_dir, f, oid)
                    if m is None:
                        continue
                    predictor.add_new_mask(
                        inference_state=state, frame_idx=f, obj_id=int(oid),
                        mask=torch.from_numpy(m.astype(np.float32)),
                    )
                    anchored.append(oid)
                log(f"  frame {f}: re-anchored {len(anchored)} IDs to original masks")
            for oid in sorted(corrected):
                pos = ent["pos"].get(oid)
                neg = ent["neg"].get(oid)
                pts = np.vstack([p for p in (pos, neg) if p is not None and len(p)])
                labs = np.concatenate([
                    np.ones(len(pos), dtype=np.int32) if pos is not None and len(pos) else np.zeros(0, np.int32),
                    np.zeros(len(neg), dtype=np.int32) if neg is not None and len(neg) else np.zeros(0, np.int32),
                ])
                was_tracked = f in state.get("frames_already_tracked", {})
                rec = ar._add_points(predictor, state, f, int(oid), pts, labs, width, height)
                if rec is not None:
                    ar._save_frame_masks(f, {int(oid): rec})
                    n_written += 1
                log(f"  frame {f}: ID{oid} {'edited on existing track' if was_tracked else 'no prior track, point prompt only'}"
                    f" ({len(pos) if pos is not None else 0} pos / {len(neg) if neg is not None else 0} neg)")
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        # -- 2. Forward replay to the first corrected frame (build memory only, write nothing) --
        if first_corr > seed_idx:
            n = _propagate(seed_idx, first_corr - seed_idx, reverse=False, save=False)
            log(f"Replay done ({seed_idx} -> {first_corr - 1}, {n} frames, not saved)")

        # -- 3. Correct frame by frame + keep propagating (forward only, never write back) --
        prev = first_corr
        _apply_correction(first_corr, corr[first_corr], seed_others=True)

        for f in sorted(corr):
            if f == first_corr:
                continue
            n = _propagate(prev, f - prev, reverse=False, save=True)
            log(f"Forward propagation {prev} -> {f - 1} ({n} frames)")
            _apply_correction(f, corr[f], seed_others=False)
            prev = f

        n = _propagate(prev, n_frames - prev, reverse=False, save=True)
        log(f"Forward propagation done ({prev} -> {n_frames - 1}, {n} frames)")

        # -- 4. Frames/IDs not covered: fill in from the source directory (keep the output complete) --
        copied = 0
        if src_dir.resolve() != out_dir.resolve():
            for fi in range(n_frames):
                for oid in ar.ALL_IDS:
                    dst = _mask_path(out_dir, fi, oid)
                    if dst.exists():
                        continue
                    src = _mask_path(src_dir, fi, oid)
                    if src.is_file():
                        shutil.copy2(src, dst)
                        copied += 1
        log(f"Done: wrote {n_written} propagated frames, filled in {copied} mask files -> {out_dir}")
        return 0
    finally:
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass


if __name__ == "__main__":
    # main() already flushes stdout; os._exit skips Python's normal shutdown path,
    # which avoids the atexit handler destroying the CUDA context before leftover GPU
    # tensors are deallocated, touching a destroyed C++ context and triggering
    # std::terminate -> SIGABRT
    # (offload_state_to_cpu=True changes the GPU/CPU tensor mix and makes this PyTorch
    #  shutdown-ordering bug more likely to surface).
    _rc = 1
    try:
        _rc = main() or 0
    finally:
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass
        os._exit(_rc)
