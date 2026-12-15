#!/usr/bin/env python3
"""Uniformly evaluate DLC / SLEAP / EloFTR predictions on 6worm following the official SLEAP evaluation protocol (sleap_nn.evaluation).

6worm (zzzworm): 5 sequences seq1..seq5, 6 worms worm1..worm6, 3 keypoints point1..point3 each.
GT comes from the original {DATA_WORM}/{1..5}/1.csv (DLC multi-animal format, column names point{1-3}/{1-6});
test frames are the even frames of each sequence (0,2,...,60, 31 frames per sequence), frame images are frame_XXXXXX.png in the same directory.

Differences from the project's original rmse_matched_visible:
  - Instance pairing uses OKS greedy matching (predictions sorted by descending score, greedily claiming GT) instead of MSE Hungarian;
  - The main metrics are keypoint Euclidean distance quantiles over matched pairs (p50/p90/...) plus mAP/mAR/PCK.

GT keypoints missing annotation (empty csv cells) are linearly interpolated per identity from the nearest valid frames before computing metrics.
Interpolation only changes GT; predictions are kept as-is.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import sleap_io as sio
from scipy.optimize import linear_sum_assignment
from sleap_io import Instance, LabeledFrame, Labels, PredictedInstance, Skeleton, Track, Video

from sleap_nn.evaluation import Evaluator, compute_dists, match_frame_pairs

PARTS = ["point1", "point2", "point3"]
EDGES = [
    ("point1", "point2"),
    ("point2", "point3"),
]
TRACK_NAMES = ["worm1", "worm2", "worm3", "worm4", "worm5", "worm6"]
N_INDIV = 6
SEGS = ["seq1", "seq2", "seq3", "seq4", "seq5"]
# The original frame directories are numbered 1..5 ({DATA_WORM}/{i}/1/), corresponding to sequence name seq{i}
RAW_DIR = {f"seq{i}": str(i) for i in range(1, 6)}


def build_skeleton() -> Skeleton:
    # Skeleton mutates the list it is given (str -> Node), so hand it a copy.
    skel = Skeleton(nodes=list(PARTS), name="worm")
    for a, b in EDGES:
        skel.add_edge(a, b)
    return skel


def parse_gt_csv(path: Path) -> Dict[str, np.ndarray]:
    """DLC-style multi-animal csv -> {filename: (6, 3, 2) array with NaN for missing}.

    Supports two column naming styles: the original 1.csv uses ``point1/1`` (slash) while the
    pooled train_labels.csv uses ``point1-1`` (hyphen).
    """
    with path.open(encoding="utf-8-sig") as f:
        rows = list(csv.reader(f))

    bp_row = next(i for i, r in enumerate(rows) if r and r[0].strip() == "bodyparts")
    coord_row = next(i for i, r in enumerate(rows) if r and r[0].strip() == "coords")
    header_bp, header_coord = rows[bp_row], rows[coord_row]
    # (part, indiv_id_1based) -> {"x": col, "y": col}
    col_of: Dict[Tuple[str, int, str], int] = {}
    for j in range(1, len(header_bp)):
        label = header_bp[j].strip().strip('"').replace("/", "-")
        coord = header_coord[j].strip().strip('"').lower()
        if not label or coord not in ("x", "y") or "-" not in label:
            continue
        part, _, sid = label.rpartition("-")
        if part in PARTS and sid.isdigit():
            col_of[(part, int(sid), coord)] = j

    out: Dict[str, np.ndarray] = {}
    for row in rows[max(bp_row, coord_row) + 1:]:
        if not row or not row[0].strip():
            continue
        name = Path(row[0].strip()).name
        arr = np.full((N_INDIV, len(PARTS), 2), np.nan, dtype=np.float64)
        for i in range(N_INDIV):
            for k, part in enumerate(PARTS):
                for c, coord in enumerate(("x", "y")):
                    j = col_of.get((part, i + 1, coord))
                    if j is None or j >= len(row):
                        continue
                    val = row[j].strip()
                    if val:
                        try:
                            arr[i, k, c] = float(val)
                        except ValueError:
                            pass
        out[name] = arr
    return out


def _time_from_name(name: str) -> float:
    """Zero-padded frame number in the file name -> time (works with both frame_000000.png and 000000.png)."""
    stem = Path(name).stem
    token = stem.rsplit("_", 1)[-1] if "_" in stem else stem
    try:
        return float(int(token))
    except ValueError:
        return float("nan")


def interpolate_one_track(
    pts: np.ndarray,
    times: np.ndarray,
    max_gap: Optional[float] = None,
) -> Tuple[np.ndarray, int]:
    """Single animal (T, K, 2): fill in missing keypoints along time.

    Valid frames on both sides: linear interpolation. Only one side (start/end of the sequence): copy the nearest frame's coordinates.
    A point counts as missing as soon as x or y is non-finite, and x/y share the same support pair so only one dimension is never filled.
    max_gap limits the support span (same unit as times); for single-sided nearest copying it checks |t-t_near|.
    """
    out = np.array(pts, dtype=np.float64, copy=True)
    n_filled = 0
    if out.ndim != 3 or out.shape[-1] != 2:
        raise ValueError(f"expected (T, K, 2), got {out.shape}")
    t_len, n_k, _ = out.shape
    if t_len == 0:
        return out, 0
    for k in range(n_k):
        valid = np.isfinite(out[:, k, 0]) & np.isfinite(out[:, k, 1])
        if int(valid.sum()) == 0:
            continue
        valid_idx = np.flatnonzero(valid)
        for t in np.flatnonzero(~valid):
            left = valid_idx[valid_idx < t]
            right = valid_idx[valid_idx > t]
            if left.size and right.size:
                i0, i1 = int(left[-1]), int(right[0])
                t0, t1 = float(times[i0]), float(times[i1])
                if t1 <= t0:
                    continue
                if max_gap is not None and (t1 - t0) > max_gap:
                    continue
                w = (float(times[t]) - t0) / (t1 - t0)
                out[t, k] = (1.0 - w) * out[i0, k] + w * out[i1, k]
                n_filled += 1
                continue
            near = int(left[-1]) if left.size else (int(right[0]) if right.size else -1)
            if near < 0:
                continue
            if max_gap is not None and abs(float(times[t]) - float(times[near])) > max_gap:
                continue
            out[t, k] = out[near, k]
            n_filled += 1
    return out, n_filled


def interpolate_instance_tensor(
    pts: np.ndarray,
    times: np.ndarray,
    max_gap: Optional[float] = None,
) -> Tuple[np.ndarray, dict]:
    """pts (T, N, K, 2) interpolated per individual. Returns the filled array and the counts."""
    if pts.ndim != 4:
        raise ValueError(f"expected (T, N, K, 2), got {pts.shape}")
    out = pts.copy()
    n_filled = 0
    for i in range(pts.shape[1]):
        out[:, i], n = interpolate_one_track(pts[:, i], times, max_gap=max_gap)
        n_filled += n
    n_miss_before = int(np.sum(~np.isfinite(pts).all(axis=-1)))
    n_miss_after = int(np.sum(~np.isfinite(out).all(axis=-1)))
    return out, {
        "n_filled": n_filled,
        "n_missing_before": n_miss_before,
        "n_missing_after": n_miss_after,
        "n_total": int(np.prod(pts.shape[:3])),
    }


def load_split_frames(path: Path) -> List[str]:
    names: List[str] = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split(",", 1)
            name = parts[1].strip() if len(parts) == 2 else parts[0]
            names.append(Path(name).name)
    return names


def build_gt_labels(
    seg: str,
    split_root: Path,
    data_worm: Path,
    interpolate_missing: bool = True,
    max_gap: Optional[float] = None,
) -> Tuple[Labels, Dict[str, int]]:
    """Rebuild GT labels in the same frame order used to create the test .slp files."""
    frames_file = split_root / "N100" / seg / "test_frames.txt"
    if not frames_file.is_file():
        cands = sorted(split_root.glob(f"N*/{seg}/test_frames.txt"))
        if not cands:
            raise FileNotFoundError(f"No test_frames for {seg} under {split_root}")
        frames_file = cands[0]

    # Original layout: {DATA_WORM}/{numeric dir}/1.csv annotations; {numeric dir}/1/frame_XXXXXX.png frames
    seg_root = data_worm / RAW_DIR[seg]
    frame_dir = seg_root / "1"
    gt_map = parse_gt_csv(seg_root / "1.csv")

    items: List[Tuple[str, np.ndarray]] = []
    for fn in load_split_frames(frames_file):
        name = Path(fn).name
        if name not in gt_map:
            continue
        if not (frame_dir / name).is_file():
            continue
        items.append((name, gt_map[name]))
    if not items:
        raise RuntimeError(f"No GT frames resolved for {seg}")

    names = [n for n, _ in items]
    raw = np.stack([p for _, p in items], axis=0)
    times = np.array([_time_from_name(n) for n in names], dtype=np.float64)
    if not np.isfinite(times).all():
        times = np.arange(len(names), dtype=np.float64)
    if interpolate_missing:
        filled, stats = interpolate_instance_tensor(raw, times, max_gap=max_gap)
        if stats["n_filled"] or stats["n_missing_before"]:
            print(
                f"[interp] {seg}: filled {stats['n_filled']}/{stats['n_missing_before']} "
                f"missing keypoints, leftover={stats['n_missing_after']}",
                flush=True,
            )
        items = [(n, filled[i]) for i, n in enumerate(names)]

    skeleton = build_skeleton()
    tracks = [Track(name=n) for n in TRACK_NAMES]
    video = Video(backend="image", filename=[str(frame_dir / n) for n, _ in items])

    lfs: List[LabeledFrame] = []
    name_to_idx: Dict[str, int] = {}
    for idx, (name, pts) in enumerate(items):
        name_to_idx[name] = idx
        instances = [
            Instance(skeleton=skeleton, points=pts[i], track=tracks[i])
            for i in range(N_INDIV)
            if not np.all(np.isnan(pts[i]))
        ]
        lfs.append(LabeledFrame(video=video, frame_idx=idx, instances=instances))

    labels = Labels(labeled_frames=lfs, videos=[video], skeletons=[skeleton], tracks=tracks)
    return labels, name_to_idx


class PairedEvaluator(Evaluator):
    """Evaluator with explicit frame pairing.

    GT and predictions are built here against the same frame list, so the video-level
    matching in the stock `find_frame_pairs` is unnecessary (and fails on the synthetic
    image-backed videos we construct). Instance matching and all metrics stay stock.
    """

    def __init__(self, frame_pairs, **kwargs):
        self._paired_frames = frame_pairs
        super().__init__(**kwargs)

    def _process_frames(self):
        self.frame_pairs = self._paired_frames
        self.positive_pairs, self.false_negatives = match_frame_pairs(
            self.frame_pairs,
            stddev=self.oks_stddev,
            scale=self.oks_scale,
            threshold=self.match_threshold,
        )
        self.dists_dict = compute_dists(self.positive_pairs)


def _read_dlc_table(pred_dir: Path) -> pd.DataFrame:
    """Read a maDLC prediction table, preferring csv (no pytables dependency)."""
    csvs = [c for c in sorted(pred_dir.glob("*.csv")) if c.name.startswith("image_predictions")]
    if csvs:
        return pd.read_csv(csvs[0], header=[0, 1, 2, 3], index_col=0)
    h5s = sorted(pred_dir.glob("*.h5"))
    if not h5s:
        raise FileNotFoundError(f"No DLC prediction table in {pred_dir}")
    return pd.read_hdf(h5s[0])


def dlc_to_labels(pred_dir: Path, gt_labels: Labels, name_to_idx: Dict[str, int]) -> Labels:
    """Convert a maDLC prediction table into predicted Labels sharing the GT video."""
    df = _read_dlc_table(pred_dir)
    dfx = df.xs("x", level="coords", axis=1)
    dfy = df.xs("y", level="coords", axis=1)
    try:
        dfl = df.xs("likelihood", level="coords", axis=1)
    except KeyError:
        dfl = None
    if "scorer" in (dfx.columns.names or []):
        scorer = dfx.columns.get_level_values("scorer").unique()[0]
        dfx = dfx.xs(scorer, level="scorer", axis=1)
        dfy = dfy.xs(scorer, level="scorer", axis=1)
        if dfl is not None:
            dfl = dfl.xs(scorer, level="scorer", axis=1)
    indivs = list(dfx.columns.get_level_values("individuals").unique())

    video = gt_labels.videos[0]
    skeleton = gt_labels.skeletons[0]
    tracks = {t.name: t for t in gt_labels.tracks}

    by_idx: Dict[int, List[PredictedInstance]] = {}
    for row_idx in dfx.index:
        name = Path(str(row_idx)).name
        if name not in name_to_idx:
            continue
        frame_idx = name_to_idx[name]
        insts: List[PredictedInstance] = []
        for indiv in indivs:
            pts = np.full((len(PARTS), 2), np.nan, dtype=np.float64)
            scores = np.full(len(PARTS), np.nan, dtype=np.float64)
            for k, part in enumerate(PARTS):
                try:
                    pts[k, 0] = float(dfx.loc[row_idx, (indiv, part)])
                    pts[k, 1] = float(dfy.loc[row_idx, (indiv, part)])
                except (KeyError, TypeError, ValueError):
                    continue
                if dfl is not None:
                    try:
                        scores[k] = float(dfl.loc[row_idx, (indiv, part)])
                    except (KeyError, TypeError, ValueError):
                        pass
            if np.all(np.isnan(pts)):
                continue
            point_scores = np.where(np.isnan(scores), 0.0, scores)
            inst_score = float(np.nanmean(scores)) if np.any(~np.isnan(scores)) else 1.0
            insts.append(
                PredictedInstance.from_numpy(
                    points_data=pts,
                    skeleton=skeleton,
                    point_scores=point_scores,
                    score=inst_score,
                    track=tracks.get(str(indiv)),
                )
            )
        by_idx[frame_idx] = insts

    lfs = [
        LabeledFrame(video=video, frame_idx=lf.frame_idx, instances=by_idx.get(lf.frame_idx, []))
        for lf in gt_labels.labeled_frames
    ]
    return Labels(
        labeled_frames=lfs,
        videos=[video],
        skeletons=[skeleton],
        tracks=list(gt_labels.tracks),
    )


def gt_bbox_npz_to_labels(
    npz_path: Path, seg: str, gt_labels: Labels, name_to_idx: Dict[str, int]
) -> Labels:
    """Predictions from DLC's pose head driven by GT boxes (see infer_dlc_3mice_gt_bbox.py)."""
    data = np.load(npz_path)
    video = gt_labels.videos[0]
    skeleton = gt_labels.skeletons[0]
    track_list = list(gt_labels.tracks)

    by_idx: Dict[int, List[PredictedInstance]] = {}
    for key in data.files:
        key_seg, _, name = key.partition("/")
        if key_seg != seg or name not in name_to_idx:
            continue
        pose = data[key]
        insts: List[PredictedInstance] = []
        for i in range(pose.shape[0]):
            pts = pose[i, :, :2]
            if np.all(np.isnan(pts)):
                continue
            conf = pose[i, :, 2]
            conf = np.where(np.isnan(conf), 0.0, conf)
            insts.append(
                PredictedInstance.from_numpy(
                    points_data=pts,
                    skeleton=skeleton,
                    point_scores=conf,
                    score=float(np.mean(conf)) if conf.size else 1.0,
                    track=track_list[i] if i < len(track_list) else None,
                )
            )
        by_idx[name_to_idx[name]] = insts

    lfs = [
        LabeledFrame(video=video, frame_idx=lf.frame_idx, instances=by_idx.get(lf.frame_idx, []))
        for lf in gt_labels.labeled_frames
    ]
    return Labels(
        labeled_frames=lfs, videos=[video], skeletons=[skeleton], tracks=track_list
    )


def sleap_slp_to_labels(slp_path: Path, gt_labels: Labels) -> Labels:
    """Rebind SLEAP predictions onto the GT video so both methods share one GT object."""
    pred = sio.load_slp(str(slp_path))
    video = gt_labels.videos[0]
    skeleton = gt_labels.skeletons[0]
    tracks = {t.name: t for t in gt_labels.tracks}

    by_idx: Dict[int, List[PredictedInstance]] = {}
    for lf in pred.labeled_frames:
        insts: List[PredictedInstance] = []
        for inst in lf.instances:
            pts = inst.numpy()
            if np.all(np.isnan(pts)):
                continue
            point_scores = getattr(inst, "point_scores", None)
            if point_scores is None:
                point_scores = np.ones(len(PARTS))
            point_scores = np.asarray(point_scores, dtype=np.float64)
            point_scores = np.where(np.isnan(point_scores), 0.0, point_scores)
            track = inst.track
            if track is not None and track.name not in tracks:
                tracks[track.name] = Track(name=track.name)
            insts.append(
                PredictedInstance.from_numpy(
                    points_data=pts,
                    skeleton=skeleton,
                    point_scores=point_scores,
                    score=float(getattr(inst, "score", 1.0) or 1.0),
                    track=tracks.get(track.name) if track is not None else None,
                )
            )
        by_idx[lf.frame_idx] = insts

    lfs = [
        LabeledFrame(video=video, frame_idx=lf.frame_idx, instances=by_idx.get(lf.frame_idx, []))
        for lf in gt_labels.labeled_frames
    ]
    return Labels(
        labeled_frames=lfs,
        videos=[video],
        skeletons=[skeleton],
        tracks=list(gt_labels.tracks),
    )


def _pair_cost(pred: np.ndarray, gt: np.ndarray) -> float:
    """Mean squared distance on jointly visible keypoints; large if no overlap."""
    valid = ~(np.isnan(pred).any(axis=1) | np.isnan(gt).any(axis=1))
    if not valid.any():
        return 1e12
    return float(np.mean(np.sum((pred[valid] - gt[valid]) ** 2, axis=1)))


def interpolate_pred_tracks(
    pred_labels: Labels,
    max_gap: Optional[float] = None,
) -> Tuple[Labels, dict]:
    """Fill missing keypoints on existing instances of SLEAP predictions only, along each
    prediction's own track. Does not use GT.

    For every body part of every track: interior gaps are linearly interpolated, endpoints copy
    the nearest neighbor. Instances without a track are kept as-is.
    Nothing is filled when a track has no instance on that frame, so short tracks are not
    stretched across the whole test set.
    """
    lfs_in = sorted(pred_labels.labeled_frames, key=lambda lf: lf.frame_idx)
    if not lfs_in:
        return pred_labels, {"n_filled": 0, "n_missing_before": 0, "n_tracks": 0}

    n_k = len(PARTS)
    frame_idxs = [lf.frame_idx for lf in lfs_in]
    t_len = len(frame_idxs)
    names: List[str] = []
    track_objs: Dict[str, Track] = {}
    for lf in lfs_in:
        for inst in lf.instances:
            if inst.track is None:
                continue
            if inst.track.name not in track_objs:
                names.append(inst.track.name)
                track_objs[inst.track.name] = inst.track
    if not names:
        n_miss = 0
        for lf in lfs_in:
            for inst in lf.instances:
                pts = inst.numpy()
                n_miss += int(np.sum(~np.isfinite(pts).all(axis=-1)))
        return pred_labels, {"n_filled": 0, "n_missing_before": n_miss, "n_tracks": 0}

    n_tr = len(names)
    name_i = {n: i for i, n in enumerate(names)}
    pred_pts = np.full((t_len, n_tr, n_k, 2), np.nan, dtype=np.float64)
    pred_score = np.full((t_len, n_tr), np.nan, dtype=np.float64)
    pred_ps = np.full((t_len, n_tr, n_k), np.nan, dtype=np.float64)
    untracked: List[List[PredictedInstance]] = [[] for _ in range(t_len)]

    for t, lf in enumerate(lfs_in):
        for inst in lf.instances:
            pts = inst.numpy()
            if inst.track is None:
                untracked[t].append(inst)
                continue
            i = name_i[inst.track.name]
            pred_pts[t, i] = pts
            pred_score[t, i] = float(getattr(inst, "score", 1.0) or 1.0)
            ps = getattr(inst, "point_scores", None)
            if ps is None:
                ps = np.ones(n_k, dtype=np.float64)
            pred_ps[t, i] = np.where(np.isnan(ps), 0.0, np.asarray(ps, dtype=np.float64))

    times = np.asarray(frame_idxs, dtype=np.float64)
    filled, _ = interpolate_instance_tensor(pred_pts, times, max_gap=max_gap)
    # Only fill points where "this track already has an instance on this frame but some body part is NaN".
    # Frames where a track is absent stay empty; no new instances are fabricated for the whole sequence.
    inst_exists = np.isfinite(pred_pts).all(axis=-1).any(axis=-1)
    was_nan = ~np.isfinite(pred_pts).all(axis=-1)
    now_ok = np.isfinite(filled).all(axis=-1)
    apply = was_nan & now_ok & inst_exists[..., None]
    out_pts = pred_pts.copy()
    out_pts[apply] = filled[apply]
    n_filled = int(apply.sum())

    skeleton = pred_labels.skeletons[0]
    video = pred_labels.videos[0] if pred_labels.videos else None
    lfs: List[LabeledFrame] = []
    for t, lf in enumerate(lfs_in):
        insts: List[PredictedInstance] = list(untracked[t])
        for i, name in enumerate(names):
            pts = out_pts[t, i]
            if np.all(np.isnan(pts)):
                continue
            ps = pred_ps[t, i].copy()
            ps = np.where(apply[t, i], 0.0, ps)
            ps = np.where(np.isnan(ps), np.where(np.isfinite(pts).all(axis=-1), 1.0, 0.0), ps)
            sc = pred_score[t, i]
            if not np.isfinite(sc):
                sc = float(np.mean(ps)) if ps.size else 0.0
            insts.append(
                PredictedInstance.from_numpy(
                    points_data=pts,
                    skeleton=skeleton,
                    point_scores=ps,
                    score=float(sc),
                    track=track_objs[name],
                )
            )
        lfs.append(LabeledFrame(video=lf.video, frame_idx=lf.frame_idx, instances=insts))
    return Labels(
        labeled_frames=lfs,
        videos=pred_labels.videos,
        skeletons=pred_labels.skeletons,
        tracks=list(track_objs.values()),
    ), {
        "n_filled": n_filled,
        "n_missing_before": int(was_nan.sum()),
        "n_tracks": n_tr,
    }


IMAGE_WH = (614, 612)


def hungarian_rmse(
    gt_labels: Labels, pred_labels: Labels, image_wh: Tuple[int, int] = IMAGE_WH
) -> dict:
    """The project's original DLC definition: per-frame Hungarian one-to-one matching, accumulating the squared error of all jointly visible keypoints.

    The difference from OKS greedy matching is that no similarity threshold is applied -- as long as the frame has predictions, every GT instance is paired with a predicted instance. OKS greedy matching treats pairs with low similarity as misses and drops them entirely, effectively removing the hardest samples from RMSE, so the worse the localization the smaller the denominator. Here those pairs are kept so RMSE covers all GT-visible points; the price is that identity mismatches count at the scale of the inter-animal distance (which is exactly the penalty they deserve).

    The denominator is unified as "GT-visible points": points that GT annotated but the prediction missed count into n_gt_visible_points while contributing no distance, so coverage will be below 100% and must be reported alongside.

    Prediction coordinates are clipped to the image range first. When the centroid threshold is 0, SLEAP is forced to output a noise peak for a non-existent third mouse in the frame; integral refinement taking a weighted centroid over a nearly all-zero heatmap diverges numerically, with coordinates reaching several times beyond the image (measured -1961..2335), a single-point error of 2850px far exceeding the 1120px diagonal. Clipping keeps the error large, faithfully reflecting this detection failure, without letting one diverging point dominate the whole sequence's RMSE. DLC boxes are generated by the RPN and already lie inside the image, so clipping does not affect them.
    """
    w, h = image_wh
    lo = np.array([0.0, 0.0])
    hi = np.array([float(w), float(h)])
    pred_by_idx = {lf.frame_idx: lf for lf in pred_labels.labeled_frames}
    sq_all: List[float] = []
    n_used = 0
    n_gt_visible = 0

    for lf in gt_labels.labeled_frames:
        gts = [inst.numpy()[:, :2] for inst in lf.instances]
        n_gt_visible += sum(
            int(np.sum(~np.isnan(g).any(axis=1))) for g in gts
        )
        plf = pred_by_idx.get(lf.frame_idx)
        if plf is None or not gts:
            continue
        preds = [np.clip(inst.numpy()[:, :2], lo, hi) for inst in plf.instances]
        if not preds:
            continue

        n_p, n_g = len(preds), len(gts)
        n = max(n_p, n_g)
        cost = np.full((n, n), 1e12, dtype=np.float64)
        for i, pr in enumerate(preds):
            for j, gt in enumerate(gts):
                cost[i, j] = _pair_cost(pr, gt)

        ri, ci = linear_sum_assignment(cost)
        for i, j in zip(ri, ci):
            if i >= n_p or j >= n_g or cost[i, j] >= 1e11:
                continue
            valid = ~(
                np.isnan(preds[i]).any(axis=1) | np.isnan(gts[j]).any(axis=1)
            )
            if not valid.any():
                continue
            sq_all.extend(
                np.sum((preds[i][valid] - gts[j][valid]) ** 2, axis=1).tolist()
            )
            n_used += int(valid.sum())

    rmse = float(np.sqrt(np.mean(sq_all))) if sq_all else float("nan")
    dists = np.sqrt(np.asarray(sq_all)) if sq_all else np.array([])
    return {
        "hung_rmse": rmse,
        "hung_mae": float(dists.mean()) if dists.size else float("nan"),
        "hung_p50": float(np.percentile(dists, 50)) if dists.size else float("nan"),
        "hung_p90": float(np.percentile(dists, 90)) if dists.size else float("nan"),
        "hung_points": n_used,
        "hung_gt_visible_points": n_gt_visible,
        "hung_coverage_pct": (
            100.0 * n_used / n_gt_visible if n_gt_visible else float("nan")
        ),
    }


def evaluate(gt_labels: Labels, pred_labels: Labels, oks_stddev: float) -> dict:
    pred_by_idx = {lf.frame_idx: lf for lf in pred_labels.labeled_frames}
    frame_pairs = [
        (lf, pred_by_idx[lf.frame_idx])
        for lf in gt_labels.labeled_frames
        if lf.instances and lf.frame_idx in pred_by_idx
    ]
    ev = PairedEvaluator(
        frame_pairs=frame_pairs,
        ground_truth_instances=gt_labels,
        predicted_instances=pred_labels,
        oks_stddev=oks_stddev,
        match_threshold=0.0,
        user_labels_only=True,
    )
    metrics = ev.evaluate()
    dists = metrics["distance_metrics"]["dists"]
    finite = dists[~np.isnan(dists)]
    voc = metrics["voc_metrics"]

    # RMSE is computed only over instance pairs that OKS matched successfully; keypoints of
    # missed instances never enter dists. A method with a high miss rate effectively excludes the
    # hardest samples and may look better on RMSE, so coverage must be reported too: points used
    # in RMSE / total GT-visible points.
    def _visible(match_inst) -> int:
        # The Evaluator wraps sio.Instance in MatchInstance.
        inst = getattr(match_inst, "instance", match_inst)
        pts = inst.numpy()[:, :2]
        return int(np.sum(~np.isnan(pts).any(axis=1)))

    gt_pts_matched = sum(_visible(pair[0]) for pair in ev.positive_pairs)
    gt_pts_missed = sum(_visible(fn) for fn in ev.false_negatives)
    gt_pts_total = gt_pts_matched + gt_pts_missed

    hung = hungarian_rmse(gt_labels, pred_labels)

    return {
        **hung,
        "n_gt_instances": len(ev.positive_pairs) + len(ev.false_negatives),
        "n_matched": len(ev.positive_pairs),
        "n_missed": len(ev.false_negatives),
        "n_rmse_points": int(finite.size),
        "n_gt_visible_points": int(gt_pts_total),
        "rmse_coverage_pct": (
            100.0 * finite.size / gt_pts_total if gt_pts_total else float("nan")
        ),
        "dist_avg": float(np.nanmean(dists)) if finite.size else float("nan"),
        "dist_p50": float(metrics["distance_metrics"]["p50"]),
        "dist_p90": float(metrics["distance_metrics"]["p90"]),
        "dist_p95": float(metrics["distance_metrics"]["p95"]),
        "dist_p99": float(metrics["distance_metrics"]["p99"]),
        "rmse": float(np.sqrt(np.mean(finite**2))) if finite.size else float("nan"),
        "mOKS": float(metrics["mOKS"]["mOKS"]),
        "oks_mAP": float(voc["oks_voc.mAP"]),
        "oks_mAR": float(voc["oks_voc.mAR"]),
        "PCK@5": float(metrics["pck_metrics"]["PCK@5"]),
        "PCK@10": float(metrics["pck_metrics"]["PCK@10"]),
        "_dists": dists,
    }


def main() -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from _env import (  # type: ignore  # noqa: E402
        DATA_WORM,
        DLC_FULLSEQ_OUT,
        DLC_PROJECTS,
        DLC_SPLIT_ROOT,
        ELOFTR_MATCH_ROOT,
        SLEAP_GUI_PRED,
    )
    from eval_per_kp_hota_oks import load_pred  # type: ignore  # noqa: E402

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--methods", nargs="+", default=["dlc_plain", "sleap_gui", "eloftr_r16"]
    )
    p.add_argument("--n-list", nargs="+", type=int, default=list(range(10, 101, 10)))
    p.add_argument("--segs", nargs="+", default=SEGS)
    p.add_argument("--oks-stddev", type=float, default=0.1)
    p.add_argument(
        "--no-interpolate-missing",
        action="store_true",
        help="Do not fill GT missing points (filling is the default; the RMSE/HOTA main path itself uses raw visible points)",
    )
    p.add_argument("--interp-max-gap", type=float, default=None)
    p.add_argument("--eloftr-tag", default=None, help="EloFTR match directory timestamp (default: latest)")
    p.add_argument("--out-csv", type=Path, required=True)
    args = p.parse_args()

    split_root = DLC_SPLIT_ROOT / (
        "train_size_sweep" if args.seed == 42 else f"train_size_sweep_seed{args.seed}"
    )
    if not split_root.is_dir():
        raise SystemExit(f"missing split root: {split_root}")

    gt_cache: Dict[str, Tuple[Labels, Dict[str, int]]] = {}
    for seg in args.segs:
        gt_cache[seg] = build_gt_labels(
            seg,
            split_root,
            DATA_WORM,
            interpolate_missing=not args.no_interpolate_missing,
            max_gap=args.interp_max_gap,
        )

    rows: List[dict] = []
    for method in args.methods:
        for N in args.n_list:
            per_seg: Dict[str, dict] = {}
            pooled_dists: List[np.ndarray] = []
            for seg in args.segs:
                gt_labels, name_to_idx = gt_cache[seg]
                try:
                    pred_labels = load_pred(
                        method,
                        args.seed,
                        N,
                        seg,
                        gt_labels,
                        name_to_idx,
                        DLC_FULLSEQ_OUT,
                        DLC_PROJECTS,
                        SLEAP_GUI_PRED,
                        ELOFTR_MATCH_ROOT,
                        eloftr_tag=args.eloftr_tag,
                    )
                except Exception as exc:  # noqa: BLE001
                    print(f"[warn] {method} N={N} {seg}: {exc}")
                    continue
                if pred_labels is None:
                    continue

                res = evaluate(gt_labels, pred_labels, args.oks_stddev)
                pooled_dists.append(res.pop("_dists"))
                per_seg[seg] = res
                rows.append({"method": method, "N": N, "seg": seg, **res})
                print(
                    f"{method:11} N={N:3d} {seg:5} "
                    f"p50={res['dist_p50']:6.2f} avg={res['dist_avg']:7.2f} "
                    f"rmse={res['rmse']:7.2f} mAP={res['oks_mAP']:.3f} "
                    f"matched={res['n_matched']}/{res['n_gt_instances']}"
                )

            if per_seg:
                alld = np.concatenate([d.ravel() for d in pooled_dists])
                allf = alld[~np.isnan(alld)]
                rows.append({
                    "method": method,
                    "N": N,
                    "seg": "ALL",
                    "n_gt_instances": sum(r["n_gt_instances"] for r in per_seg.values()),
                    "n_matched": sum(r["n_matched"] for r in per_seg.values()),
                    "n_missed": sum(r["n_missed"] for r in per_seg.values()),
                    # When merging the Hungarian RMSE of each sequence, weight the squares by point count; a plain average is not valid.
                    "hung_rmse": float(
                        np.sqrt(
                            sum(
                                r["hung_points"] * r["hung_rmse"] ** 2
                                for r in per_seg.values()
                                if r["hung_points"]
                            )
                            / max(1, sum(r["hung_points"] for r in per_seg.values()))
                        )
                    ),
                    "hung_mae": float(
                        sum(
                            r["hung_points"] * r["hung_mae"]
                            for r in per_seg.values()
                            if r["hung_points"]
                        )
                        / max(1, sum(r["hung_points"] for r in per_seg.values()))
                    ),
                    "hung_points": sum(r["hung_points"] for r in per_seg.values()),
                    "hung_gt_visible_points": sum(
                        r["hung_gt_visible_points"] for r in per_seg.values()
                    ),
                    "hung_coverage_pct": 100.0
                    * sum(r["hung_points"] for r in per_seg.values())
                    / max(1, sum(r["hung_gt_visible_points"] for r in per_seg.values())),
                    "n_rmse_points": int(allf.size),
                    "n_gt_visible_points": sum(
                        r["n_gt_visible_points"] for r in per_seg.values()
                    ),
                    "rmse_coverage_pct": 100.0 * allf.size / max(
                        1, sum(r["n_gt_visible_points"] for r in per_seg.values())
                    ),
                    "dist_avg": float(allf.mean()),
                    "dist_p50": float(np.percentile(allf, 50)),
                    "dist_p90": float(np.percentile(allf, 90)),
                    "dist_p95": float(np.percentile(allf, 95)),
                    "dist_p99": float(np.percentile(allf, 99)),
                    "rmse": float(np.sqrt(np.mean(allf**2))),
                    "mOKS": float(np.mean([r["mOKS"] for r in per_seg.values()])),
                    "oks_mAP": float(np.mean([r["oks_mAP"] for r in per_seg.values()])),
                    "oks_mAR": float(np.mean([r["oks_mAR"] for r in per_seg.values()])),
                    "PCK@5": float((allf < 5).mean()),
                    "PCK@10": float((allf < 10).mean()),
                })

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "method", "N", "seg", "n_gt_instances", "n_matched", "n_missed",
        "hung_rmse", "hung_mae", "hung_p50", "hung_p90",
        "hung_points", "hung_gt_visible_points", "hung_coverage_pct",
        "n_rmse_points", "n_gt_visible_points", "rmse_coverage_pct",
        "dist_avg", "dist_p50", "dist_p90", "dist_p95", "dist_p99", "rmse",
        "mOKS", "oks_mAP", "oks_mAR", "PCK@5", "PCK@10",
    ]
    with args.out_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})
    print(f"\nWrote {len(rows)} rows -> {args.out_csv}")


if __name__ == "__main__":
    main()
