"""Generic evaluation core: standard GT CSV + EloFTR prediction directory -> RMSE / HOTA.

Independent of the DLC/SLEAP projects; only depends on sleap_io/sleap_nn (environment environments/environment_sleap.yml).
Metric functions reuse the historically validated metrics_lib (Hungarian re-matching + missing-value interpolation + keypoint-HOTA).
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from sleap_io import Instance, LabeledFrame, Labels, PredictedInstance, Skeleton, Track, Video

LIB = Path(__file__).resolve().parent / "metrics_lib"
sys.path.insert(0, str(LIB))

import eval_global100_headtail as ht  # noqa: E402
from eval_rmse_hota_n_sweep import (  # noqa: E402
    mean_kp_hota,
    mean_kp_hota_combined,
    rematch_then_interp_rmse,
)

from tap.formats import load_gt_csv, load_point_json


def _skeleton(n_kp: int) -> Skeleton:
    return Skeleton(nodes=[f"kp{i}" for i in range(n_kp)], name="animal")


def _frame_path(frames_dir: Path, frame: int) -> Path:
    # Try 6-digit / 5-digit / unpadded frame names in turn (7worm frame images use 5-digit names)
    for fmt in (f"{frame:06d}", f"{frame:05d}", str(frame)):
        for ext in (".png", ".jpg", ".jpeg", ".bmp"):
            p = frames_dir / f"{fmt}{ext}"
            if p.exists():
                return p
    raise FileNotFoundError(f"frame {frame:06d} not found (tried png/jpg/...) in {frames_dir}")


def build_gt_labels(frames_dir: Path, gt_csv: Path, n_ids: int, n_kp: int
                    ) -> Tuple[Labels, List[int]]:
    gt = load_gt_csv(gt_csv)
    frames = sorted(gt)
    skel = _skeleton(n_kp)
    tracks = [Track(name=f"worm{i}") for i in range(1, n_ids + 1)]
    video = Video(backend="image", filename=[str(_frame_path(frames_dir, f)) for f in frames])

    lfs = []
    for idx, fr in enumerate(frames):
        insts = []
        for i in range(1, n_ids + 1):
            pts = np.full((n_kp, 2), np.nan, dtype=np.float64)
            for k, (x, y) in gt.get(fr, {}).get(i, {}).items():
                if 0 <= k < n_kp:
                    pts[k] = (x, y)
            if not np.all(np.isnan(pts)):
                insts.append(Instance(skeleton=skel, points=pts, track=tracks[i - 1]))
        lfs.append(LabeledFrame(video=video, frame_idx=idx, instances=insts))
    return Labels(labeled_frames=lfs, videos=[video], skeletons=[skel], tracks=tracks), frames


def _read_pred_xy(path: Path, n_kp: int) -> np.ndarray:
    pts = np.full((n_kp, 2), np.nan, dtype=np.float64)
    if not path.is_file():
        return pts
    lines = [ln for ln in path.read_text().splitlines() if ln.strip() and not ln.startswith("#")]
    for k, ln in enumerate(lines[:n_kp]):
        v = ln.split()
        if len(v) >= 2:
            try:
                pts[k] = (float(v[0]), float(v[1]))
            except ValueError:
                pass
    return pts


def build_pred_labels(gt_labels: Labels, frames: List[int], frames_dir: Path,
                      match_dir: Path, anchor_json: Path, anchor_frame: int,
                      n_ids: int, n_kp: int) -> Labels:
    _, anchor = load_point_json(anchor_json)
    video = gt_labels.videos[0]
    skel = gt_labels.skeletons[0]
    tracks = {t.name: t for t in gt_labels.tracks}

    by_idx: Dict[int, List[PredictedInstance]] = {}
    for idx, fr in enumerate(frames):
        insts = []
        for i in range(1, n_ids + 1):
            if fr == anchor_frame:
                pts = np.asarray(anchor.get(i, np.full((n_kp, 2), np.nan)), dtype=np.float64)
                pts = pts.reshape(-1, 2)
                if pts.shape[0] < n_kp:
                    pad = np.full((n_kp - pts.shape[0], 2), np.nan)
                    pts = np.vstack([pts, pad])
            else:
                pts = _read_pred_xy(
                    match_dir / f"id_{i:02d}" / f"frameB_{fr:06d}_id_{i:02d}_pred.txt", n_kp)
            if np.all(np.isnan(pts)):
                continue
            insts.append(PredictedInstance.from_numpy(
                points_data=pts, skeleton=skel,
                point_scores=np.ones(n_kp), score=1.0,
                track=tracks.get(f"worm{i}")))
        by_idx[idx] = insts

    lfs = [LabeledFrame(video=video, frame_idx=lf.frame_idx,
                        instances=by_idx.get(lf.frame_idx, []))
           for lf in gt_labels.labeled_frames]
    return Labels(labeled_frames=lfs, videos=[video], skeletons=[skel],
                  tracks=list(gt_labels.tracks))


def evaluate_video(frames_dir: Path, gt_csv: Path, match_dir: Path, anchor_json: Path,
                   anchor_frame: int, n_ids: int, n_kp: int, stddev: float = 0.1) -> dict:
    gt_lab, frames = build_gt_labels(frames_dir, gt_csv, n_ids, n_kp)
    pred_lab = build_pred_labels(gt_lab, frames, frames_dir, match_dir, anchor_json,
                                 anchor_frame, n_ids, n_kp)
    endpoints = (0, n_kp - 1)
    r_all = rematch_then_interp_rmse(gt_lab, pred_lab, stddev)
    r_end = ht.rematch_rmse_kps(gt_lab, pred_lab, stddev, endpoints)
    d_all = mean_kp_hota(gt_lab, pred_lab, stddev, False)
    d_end = ht.hota_kps(gt_lab, pred_lab, stddev, False, endpoints)
    return {
        "n_frames": len(frames),
        "rmse_all": r_all,
        "rmse_endpoints": r_end,
        "hota_all": d_all,
        "hota_endpoints": d_end,
        "_pair": (gt_lab, pred_lab),
    }


def combined(pairs: List[Tuple[Labels, Labels]], n_kp: int, stddev: float = 0.1) -> dict:
    endpoints = (0, n_kp - 1)
    return {
        "hota_all_combined": mean_kp_hota_combined(pairs, stddev, False),
        "hota_endpoints_combined": ht.hota_combined_kps(pairs, stddev, False, endpoints),
    }
