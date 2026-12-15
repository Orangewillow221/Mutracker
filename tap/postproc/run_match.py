"""Apply the topology_smooth_export/run.py pipeline to our prediction directories.

The order matches run.py:
  1. spatial graph smoothing (link in annotation order into a chain, only move degree-2 interior points) -- disabled by default
  2. adaptive temporal smoothing (despike + blending slow/fast Gaussians by absolute speed)

All algorithms are imported unchanged from ``smooth.py`` / ``spatial_smooth.py`` in the same directory;
only the I/O is replaced here: read ``id_XX/frameB_*_pred.txt``, write ``<video>_smooth``.
The original predictions are not modified.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .smooth import (BODY_SLOW, DESPIKE_HALF, DESPIKE_MAX_DEV, PRED_RE, TAIL_FROM,
                     TAIL_SLOW, V0, V1, _read_xy, _write_xy, smooth_predictions)
from .spatial_smooth import smooth_pose_graph


def _chain_edges(k: int) -> list[tuple[int, int]]:
    """run.py's default edges: link into a chain 0—1—…—(k-1) in input point order."""
    return [(i, i + 1) for i in range(k - 1)]


def smooth_match_dir(
    match_dir: Path,
    out_dir: Path,
    edges: list[tuple[int, int]] | None = None,
    weights: dict[int, float] | None = None,
    *,
    enable_spatial: bool = False,
) -> dict:
    """Read ``id_XX/frameB_*_pred.txt``, smooth, and write into out_dir.

    By default only adaptive temporal smoothing is applied; chained spatial (Laplacian) smoothing is too
    aggressive on curled bodies and must be requested explicitly with ``enable_spatial=True``. When edges is
    None, each animal's points are linked into a chain (same as run.py's default).
    Returns the statistics meta (also written to out_dir/smooth_meta.json).
    """
    match_dir = Path(match_dir)
    out_dir = Path(out_dir)
    if match_dir.resolve() == out_dir.resolve():
        raise ValueError(f"refusing to overwrite the source directory: {match_dir}")

    by_id: dict[int, dict[int, np.ndarray]] = {}
    for id_dir in sorted(p for p in match_dir.iterdir() if p.is_dir() and p.name.startswith("id_")):
        oid = int(id_dir.name.split("_")[1])
        frames: dict[int, np.ndarray] = {}
        for f in id_dir.glob("frameB_*_pred.txt"):
            m = PRED_RE.match(f.name)
            if not m:
                continue
            frames[int(m.group(1))] = _read_xy(f)
        if frames:
            by_id[oid] = frames
    if not by_id:
        raise FileNotFoundError(f"no id_*/frameB_*_pred.txt under {match_dir}")

    all_idx = [fi for frames in by_id.values() for fi in frames]
    origin = min(all_idx)
    span = max(all_idx) - origin + 1
    per_id = {}
    total_fix = 0
    for oid, frames in sorted(by_id.items()):
        k = max(v.shape[0] for v in frames.values())
        if k == 0:
            continue
        arr = np.full((span, k, 2), np.nan, np.float64)
        present = []            # (frame, original row count of that frame): must not be padded to k rows when writing
        for fi, pts in frames.items():
            n = min(k, pts.shape[0])
            arr[fi - origin, :n] = pts[:n]
            present.append((fi, n))

        # 1. spatial smoothing (run.py: spatial_smooth.smooth_pose_graph); disabled by default
        spatial = (smooth_pose_graph(arr, edges if edges is not None else _chain_edges(k), weights)
                   if enable_spatial else arr)
        # 2. temporal smoothing (despike + adaptive Gaussian, collaborator's script as-is)
        preds = {
            f: {"1": [tuple(p) if np.isfinite(p).all() else None for p in row]}
            for f, row in enumerate(spatial)
        }
        smoothed, n_fix = smooth_predictions(preds, ["1"], span)
        result = np.full(arr.shape, np.nan)
        for f, row in smoothed.items():
            for i, point in enumerate(row["1"]):
                if point is not None:
                    result[f, i] = point
        total_fix += n_fix

        id_out = out_dir / f"id_{oid:02d}"
        for fi, n in present:
            # Write only that frame's original row count; do not pad NaN rows when row counts differ between frames
            _write_xy(id_out / f"frameB_{fi:06d}_id_{oid:02d}_pred.txt",
                      result[fi - origin, :n])
        per_id[str(oid)] = {
            "frames": len(present),
            "keypoints": int(k),
            "spikes_replaced": int(n_fix),
        }

    meta = {
        "method": ("graph_spatial+despike_adaptive" if enable_spatial
                   else "despike_adaptive"),
        "spatial": {
            "enabled": bool(enable_spatial),
            "strength": 0.3,
            "passes": 2,
            "edges": ("chain" if edges is None else [list(e) for e in edges])
                     if enable_spatial else [],
            "weights": {str(k): v for k, v in (weights or {}).items()} if enable_spatial else {},
        },
        "despike_half_frames": DESPIKE_HALF,
        "despike_max_dev_px": DESPIKE_MAX_DEV,
        "body_slow_sigma": BODY_SLOW,
        "tail_slow_sigma": TAIL_SLOW,
        "tail_from_keypoint": TAIL_FROM,
        "speed_v0": V0,
        "speed_v1": V1,
        "source": str(match_dir),
        "spikes_replaced": int(total_fix),
        "ids": per_id,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "smooth_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return meta
