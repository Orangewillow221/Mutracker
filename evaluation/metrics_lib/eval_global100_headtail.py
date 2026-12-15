#!/usr/bin/env python3
"""global100: recompute the three methods' metrics using only the head and tail points (point1 head + point3 tail).

Definitions (the only difference from eval_global100.py):
  - Instance identity matching: still full 3-point OKS Hungarian (identity alignment identical to the original evaluation)
  - RMSE: after matching/interpolation only accumulate the errors of point1 and point3 (excluding point2)
  - HOTA: average only over the two keypoints kp_idx=0 (head) and 2 (tail) (originally a 3-point average)

Outputs to logs/metrics/sleap_protocol_6worm/metrics_global100_headtail/.
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path
from typing import List, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment
from sleap_io import Labels
from sleap_nn.evaluation import compute_oks

import eval_global100 as eg
import eval_protocol as proto
from _env import (
    DATA_WORM,
    DLC_FULLSEQ_OUT,
    DLC_PROJECTS,
    DLC_SPLIT_ROOT,
    ELOFTR_MATCH_ROOT,
    METRICS_OUT,
    SLEAP_GUI_PRED,
)
from eval_per_kp_hota_oks import (
    combine_sequences,
    extract_per_kp_sequence,
    hota_eval_sequence,
)
from eval_rmse_hota_n_sweep import (
    combine_sequences_ignore,
    hota_eval_sequence_ignore_fp,
    hota_wframe,
    mean5,
    rmse_wframe,
)

HEADTAIL_KP = (0, 2)  # point1 head, point3 tail


def rematch_rmse_kps(gt_labels: Labels, pred_labels: Labels,
                     stddev: float, kp_idxs: Tuple[int, ...]) -> float:
    """Same matching as rematch_then_interp_rmse (full 3-point OKS), but only accumulate errors over kp_idxs."""
    gt_lfs = sorted(gt_labels.labeled_frames, key=lambda lf: lf.frame_idx)
    if not gt_lfs:
        return float("nan")
    track_to_i = {str(t.name): i for i, t in enumerate(gt_labels.tracks)}
    n_g = len(track_to_i)
    n_k = 3
    T = len(gt_lfs)
    gt_pts = np.full((T, n_g, n_k, 2), np.nan)
    pr_aligned = np.full((T, n_g, n_k, 2), np.nan)
    pred_by = {lf.frame_idx: lf for lf in pred_labels.labeled_frames}

    for t, glf in enumerate(gt_lfs):
        g_insts = [i for i in glf.instances if i.track is not None]
        for ginst in g_insts:
            gi = track_to_i.get(str(ginst.track.name))
            if gi is not None:
                gt_pts[t, gi] = ginst.numpy()[:, :2]
        plf = pred_by.get(glf.frame_idx)
        if plf is None or not g_insts:
            continue
        p_insts = list(plf.instances)
        if not p_insts:
            continue
        n_gg, n_pp = len(g_insts), len(p_insts)
        n = max(n_gg, n_pp)
        cost = np.full((n, n), 1e6)
        for i, ginst in enumerate(g_insts):
            gpt = ginst.numpy()[:, :2]
            for j, pinst in enumerate(p_insts):
                ppt = pinst.numpy()[:, :2]
                oks = float(np.squeeze(compute_oks(
                    np.expand_dims(gpt, 0), np.expand_dims(ppt, 0), stddev=stddev)))
                cost[i, j] = -oks if np.isfinite(oks) else 1e6
        ri, ci = linear_sum_assignment(cost)
        for i, j in zip(ri, ci):
            if i >= n_gg or j >= n_pp or cost[i, j] >= 1e5:
                continue
            gi = track_to_i.get(str(g_insts[i].track.name))
            if gi is not None:
                pr_aligned[t, gi] = p_insts[j].numpy()[:, :2]

    times = np.asarray([lf.frame_idx for lf in gt_lfs], dtype=np.float64)
    filled, _ = proto.interpolate_instance_tensor(pr_aligned, times, max_gap=None)

    sq: List[float] = []
    for t in range(T):
        for gi in range(n_g):
            g, p = gt_pts[t, gi], filled[t, gi]
            for ki in kp_idxs:
                if np.isfinite(g[ki]).all() and np.isfinite(p[ki]).all():
                    d = np.linalg.norm(g[ki] - p[ki])
                    sq.append(float(d * d))
    return float(np.sqrt(np.mean(sq))) if sq else float("nan")


def hota_kps(gt: Labels, pred: Labels, stddev: float,
             ignore_fp: bool, kp_idxs: Tuple[int, ...]) -> float:
    hotas = []
    for ki in kp_idxs:
        gids, tids, sims = extract_per_kp_sequence(gt, pred, ki, stddev)
        res = (hota_eval_sequence_ignore_fp(gids, tids, sims) if ignore_fp
               else hota_eval_sequence(gids, tids, sims))
        hotas.append(float(np.mean(res["HOTA"])))
    return float(np.mean(hotas)) if hotas else float("nan")


def hota_combined_kps(seg_preds, stddev, ignore_fp, kp_idxs) -> float:
    """HOTA for a chunk that may span multiple sequences.

    Each (gt, pred) pair in *seg_preds* comes from a single video sequence and
    is evaluated independently by ``hota_eval_sequence`` — this builds a
    per-sequence ``matches_counts`` matrix whose ID space is local to that
    sequence only.  ``combine_sequences`` (TrackEval standard) then merges
    results at the **count level** (TP/FN/FP summed, AssA TP-weighted-averaged)
    without merging ID spaces.  Consequently, GT track IDs need only be
    consistent *within* a sequence, not across sequences — even when a chunk
    contains frames from different sequences whose ID assignments are
    independent.

    Parameters
    ----------
    seg_preds : list[(Labels, Labels)]
        One (gt, pred) pair per sequence within the chunk.
    stddev : float
        OKS σ (e.g. 0.132 for 6worm, 0.1 for manyfly).
    ignore_fp : bool
        True → clear all FP after matching (FP≡FN when #GT==#pred per frame);
        False → standard TrackEval (FP counted in DetA).
    kp_idxs : tuple[int, ...]
        Which keypoint indices to evaluate (e.g. (0, 2) for head+tail).
    """
    hotas = []
    for ki in kp_idxs:
        per_seg = []
        for gt, pred in seg_preds:
            gids, tids, sims = extract_per_kp_sequence(gt, pred, ki, stddev)
            per_seg.append(
                hota_eval_sequence_ignore_fp(gids, tids, sims) if ignore_fp
                else hota_eval_sequence(gids, tids, sims)
            )
        # The ignore_fp version uses the corresponding ignore combine
        comb = (combine_sequences_ignore(per_seg) if ignore_fp
                else combine_sequences(per_seg))
        hotas.append(float(np.mean(comb["HOTA"])))
    return float(np.mean(hotas)) if hotas else float("nan")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--split-root", type=Path, default=DLC_SPLIT_ROOT / "global100")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--data-worm", type=Path, default=DATA_WORM)
    ap.add_argument("--dlc-fullseq", type=Path, default=DLC_FULLSEQ_OUT)
    ap.add_argument("--dlc-projects", type=Path, default=DLC_PROJECTS)
    ap.add_argument("--sleap-pred", type=Path, default=SLEAP_GUI_PRED)
    ap.add_argument("--eloftr-root", type=Path, default=ELOFTR_MATCH_ROOT)
    ap.add_argument("--eloftr-stage", type=Path, default=Path(
        os.environ.get("TAP_EVAL_DATA", "data/ourdataset/zzzworm_global100")))
    ap.add_argument("--eloftr-tag", default=None)
    ap.add_argument("--stddev", type=float, default=0.1)
    args = ap.parse_args()

    out_dir = METRICS_OUT.parent / "metrics_global100_headtail"
    out_dir.mkdir(parents=True, exist_ok=True)

    chunks_rows = eg.read_chunks(args.split_root)
    frame_dirs = {f"seq{i}": args.data_worm / str(i) / "1" for i in range(1, 6)}
    gt_maps = {f"seq{i}": proto.parse_gt_csv(args.data_worm / str(i) / "1.csv")
               for i in range(1, 6)}

    summary_rows, byseg_rows = [], []
    for method in ["dlc_plain", "sleap_gui", "eloftr_r16"]:
        print(f"\n===== {method} (head+tail only) =====", flush=True)
        seg_pairs, rmses, hota_d, hota_i = [], [], [], []
        for chunk in eg.CHUNKS:
            rows = chunks_rows[chunk]
            gt, _ = eg.build_chunk_gt(rows, gt_maps, frame_dirs, interpolate_missing=True)
            skel = gt.skeletons[0]
            if method.startswith("dlc"):
                pts = eg.load_dlc_chunk_pts(rows, args.seed, args.n, args.dlc_fullseq, args.dlc_projects)
                pred = eg._pred_labels_from_pts(rows, frame_dirs, skel, pts)
            elif method.startswith("sleap"):
                pts = eg.load_sleap_chunk_pts(rows, args.seed, args.n, args.sleap_pred)
                pred = eg._pred_labels_from_pts(rows, frame_dirs, skel, pts)
            else:
                pred = eg.load_eloftr_chunk(chunk, rows, frame_dirs, skel, gt.tracks,
                                            args.eloftr_root, args.eloftr_stage, args.eloftr_tag)

            rmse = rematch_rmse_kps(gt, pred, args.stddev, HEADTAIL_KP)
            hd = hota_kps(gt, pred, args.stddev, False, HEADTAIL_KP)
            hi = hota_kps(gt, pred, args.stddev, True, HEADTAIL_KP)
            seg_pairs.append((gt, pred))
            rmses.append(rmse); hota_d.append(hd); hota_i.append(hi)
            byseg_rows.append({"dataset": "6worm_global100_headtail", "seed": args.seed,
                               "method": method, "N": args.n, "seg": chunk,
                               "n_frames": eg.CHUNK_SIZE,
                               "RMSE_headtail": rmse, "HOTA_direct": hd, "HOTA_ignore": hi})
            print(f"  {chunk}: RMSE_HT={rmse:8.3f}  HOTA_d={hd:.4f}  HOTA_i={hi:.4f}", flush=True)

        weights = [eg.CHUNK_SIZE] * len(eg.CHUNKS)
        summary_rows.append({
            "dataset": "6worm_global100_headtail", "seed": args.seed, "method": method,
            "N": args.n, "n_segs": len(eg.CHUNKS), "n_frames": len(eg.CHUNKS) * eg.CHUNK_SIZE,
            "RMSE_headtail": mean5(rmses), "RMSE_headtail_wframe": rmse_wframe(rmses, weights),
            "HOTA_direct": hota_combined_kps(seg_pairs, args.stddev, False, HEADTAIL_KP),
            "HOTA_direct_wframe": hota_wframe(hota_d, weights),
            "HOTA_ignore": hota_combined_kps(seg_pairs, args.stddev, True, HEADTAIL_KP),
            "HOTA_ignore_wframe": hota_wframe(hota_i, weights),
        })

    sp = out_dir / f"summary_seed{args.seed}.csv"
    with sp.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys())); w.writeheader(); w.writerows(summary_rows)
    bp = out_dir / f"by_seg_seed{args.seed}.csv"
    with bp.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(byseg_rows[0].keys())); w.writeheader(); w.writerows(byseg_rows)
    print(f"\nwrote {sp}\nwrote {bp}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
