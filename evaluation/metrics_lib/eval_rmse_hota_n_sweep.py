#!/usr/bin/env python3
"""6worm: sweep N=10..100 on one seed, comparing DLC plain / SLEAP GUI / EloFTR under unified definitions.

Main metrics:
1. RMSE_oks_match / RMSE_oks_match_wframe
   per-frame OKS Hungarian rematch -> align pred by GT identity -> interpolate along time -> RMSE
   - mean5: arithmetic mean of the five sequences
   - wframe: sqrt of RMSE^2 weighted by each sequence's test frame count (31/sequence)
2. HOTA_direct / HOTA_direct_wframe: per-keypoint OKS-HOTA; unmatched preds count as FP
3. HOTA_ignore / HOTA_ignore_wframe: unmatched preds do not count as FP

Example
-------
python python/eval_rmse_hota_n_sweep.py --seed 42
python python/eval_rmse_hota_n_sweep.py --methods eloftr_r16 --n-list 100
"""

from __future__ import annotations

import argparse
import csv
import itertools
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment
from sleap_io import Labels
from sleap_nn.evaluation import compute_oks

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from _env import (  # noqa: E402
    DATA_WORM,
    DLC_FULLSEQ_OUT,
    DLC_PROJECTS,
    DLC_SPLIT_ROOT,
    ELOFTR_MATCH_ROOT,
    METRICS_OUT,
    REPO,
    SLEAP_GUI_PRED,
)

import eval_protocol as proto  # noqa: E402
from eval_per_kp_hota_oks import (  # noqa: E402
    ALPHAS,
    PARTS,
    SEGS,
    combine_sequences,
    extract_per_kp_sequence,
    hota_eval_sequence,
    load_pred,
    mean_over_alphas,
)

# 6worm even test frame count: 31 per sequence (0,2,...,60)
SEG_N_FRAMES: Dict[str, int] = {seg: 42 for seg in SEGS}

DEFAULT_OUT = METRICS_OUT



# ---------------------------------------------------------------------------
# RMSE helpers
# ---------------------------------------------------------------------------

def first_frame_oks_map(gt_labels: Labels, pred_labels: Labels, stddev: float = 0.1):
    pred_by = {lf.frame_idx: lf for lf in pred_labels.labeled_frames}
    for glf in sorted(gt_labels.labeled_frames, key=lambda x: x.frame_idx):
        plf = pred_by.get(glf.frame_idx)
        if plf is None:
            continue
        g_insts = [i for i in glf.instances if i.track is not None]
        p_insts = [i for i in plf.instances if i.track is not None]
        if not g_insts or not p_insts:
            continue
        g_names = [str(i.track.name) for i in g_insts]
        p_names = [str(i.track.name) for i in p_insts]
        C = np.zeros((len(g_insts), len(p_insts)))
        for gi, ginst in enumerate(g_insts):
            gpt = ginst.numpy()[:, :2]
            for pj, pinst in enumerate(p_insts):
                ppt = pinst.numpy()[:, :2]
                oks = float(
                    np.squeeze(
                        compute_oks(
                            np.expand_dims(gpt, 0),
                            np.expand_dims(ppt, 0),
                            stddev=stddev,
                        )
                    )
                )
                C[gi, pj] = 0.0 if np.isnan(oks) else oks
        best_map, best_score = {}, -1.0
        n = len(g_insts)
        if len(p_insts) >= n:
            for perm in itertools.permutations(range(len(p_insts)), n):
                score = sum(C[i, perm[i]] for i in range(n))
                if score > best_score:
                    best_score = score
                    best_map = {g_names[i]: p_names[perm[i]] for i in range(n)}
        else:
            for perm in itertools.permutations(range(n), len(p_insts)):
                score = sum(C[perm[j], j] for j in range(len(p_insts)))
                if score > best_score:
                    best_score = score
                    best_map = {g_names[perm[j]]: p_names[j] for j in range(len(p_insts))}
        return best_map
    return {}


def identity_rmse(gt_labels: Labels, pred_labels: Labels, name_map: Dict[str, str]) -> float:
    pred_by = {lf.frame_idx: lf for lf in pred_labels.labeled_frames}
    sq: List[float] = []
    for glf in gt_labels.labeled_frames:
        plf = pred_by.get(glf.frame_idx)
        pmap = {}
        if plf is not None:
            for inst in plf.instances:
                if inst.track is not None:
                    pmap[str(inst.track.name)] = inst
        for ginst in glf.instances:
            if ginst.track is None:
                continue
            gname = str(ginst.track.name)
            pname = name_map.get(gname)
            if pname is None or pname not in pmap:
                continue
            gpt = ginst.numpy()[:, :2]
            ppt = pmap[pname].numpy()[:, :2]
            both = (~np.isnan(gpt).any(1)) & (~np.isnan(ppt).any(1))
            if both.any():
                d = np.linalg.norm(gpt[both] - ppt[both], axis=1)
                sq.extend((d * d).tolist())
    return float(np.sqrt(np.mean(sq))) if sq else float("nan")


def rematch_rmse(gt_labels: Labels, pred_labels: Labels, stddev: float = 0.1) -> float:
    m = proto.evaluate(gt_labels, pred_labels, oks_stddev=stddev)
    return float(m["hung_rmse"])


def rematch_then_interp_rmse(
    gt_labels: Labels, pred_labels: Labels, stddev: float = 0.1
) -> float:
    """Per-frame OKS Hungarian rematch -> align by GT track -> interpolate along time -> RMSE."""
    gt_lfs = sorted(gt_labels.labeled_frames, key=lambda lf: lf.frame_idx)
    if not gt_lfs:
        return float("nan")
    track_to_i = {str(t.name): i for i, t in enumerate(gt_labels.tracks)}
    n_g = len(track_to_i)
    n_k = len(PARTS)
    T = len(gt_lfs)
    gt_pts = np.full((T, n_g, n_k, 2), np.nan, dtype=np.float64)
    pr_aligned = np.full((T, n_g, n_k, 2), np.nan, dtype=np.float64)
    pred_by = {lf.frame_idx: lf for lf in pred_labels.labeled_frames}

    for t, glf in enumerate(gt_lfs):
        g_insts = [inst for inst in glf.instances if inst.track is not None]
        for ginst in g_insts:
            gi = track_to_i.get(str(ginst.track.name))
            if gi is None:
                continue
            gt_pts[t, gi] = ginst.numpy()[:, :2]

        plf = pred_by.get(glf.frame_idx)
        if plf is None or not g_insts:
            continue
        p_insts = list(plf.instances)
        if not p_insts:
            continue

        n_gg, n_pp = len(g_insts), len(p_insts)
        # maximize OKS ≡ minimize -OKS; pad to square
        n = max(n_gg, n_pp)
        cost = np.full((n, n), 1e6, dtype=np.float64)
        for i, ginst in enumerate(g_insts):
            gpt = ginst.numpy()[:, :2]
            for j, pinst in enumerate(p_insts):
                ppt = pinst.numpy()[:, :2]
                oks = float(
                    np.squeeze(
                        compute_oks(
                            np.expand_dims(gpt, 0),
                            np.expand_dims(ppt, 0),
                            stddev=stddev,
                        )
                    )
                )
                cost[i, j] = -oks if np.isfinite(oks) else 1e6
        ri, ci = linear_sum_assignment(cost)
        for i, j in zip(ri, ci):
            if i >= n_gg or j >= n_pp or cost[i, j] >= 1e5:
                continue
            gi = track_to_i.get(str(g_insts[i].track.name))
            if gi is None:
                continue
            pr_aligned[t, gi] = p_insts[j].numpy()[:, :2]

    times = np.asarray([lf.frame_idx for lf in gt_lfs], dtype=np.float64)
    filled, _ = proto.interpolate_instance_tensor(pr_aligned, times, max_gap=None)

    sq: List[float] = []
    for t in range(T):
        for gi in range(n_g):
            g = gt_pts[t, gi]
            p = filled[t, gi]
            both = (~np.isnan(g).any(1)) & (~np.isnan(p).any(1))
            if both.any():
                d = np.linalg.norm(g[both] - p[both], axis=1)
                sq.extend((d * d).tolist())
    return float(np.sqrt(np.mean(sq))) if sq else float("nan")


def mean5(vals: List[float]) -> float:
    ok = [v for v in vals if np.isfinite(v)]
    return float(np.mean(ok)) if ok else float("nan")


def rmse_wframe(seg_rmses: Sequence[float], seg_weights: Sequence[float]) -> float:
    """Weight RMSE^2 by frame count, then take the square root (RMSE must not be linearly averaged)."""
    wacc = wsum = 0.0
    for v, w in zip(seg_rmses, seg_weights):
        if not np.isfinite(v) or w <= 0:
            continue
        wacc += float(w) * float(v) * float(v)
        wsum += float(w)
    return float(math.sqrt(wacc / wsum)) if wsum else float("nan")


def hota_wframe(seg_hotas: Sequence[float], seg_weights: Sequence[float]) -> float:
    """Linearly weight each sequence's HOTA by frame count."""
    acc = wsum = 0.0
    for v, w in zip(seg_hotas, seg_weights):
        if not np.isfinite(v) or w <= 0:
            continue
        acc += float(w) * float(v)
        wsum += float(w)
    return float(acc / wsum) if wsum else float("nan")


# ---------------------------------------------------------------------------
# HOTA ignore: unmatched preds not counted as FP
# ---------------------------------------------------------------------------

def hota_eval_sequence_ignore_fp(
    gt_ids: Sequence[np.ndarray],
    tracker_ids: Sequence[np.ndarray],
    similarity_scores: Sequence[np.ndarray],
) -> dict:
    """Same as hota_eval_sequence, but unmatched preds do not count as FP (ignore)."""
    res = hota_eval_sequence(gt_ids, tracker_ids, similarity_scores)
    # Recompute Det* with FP forced to 0; AssA/LocA keep TrackEval values from matches.
    res = dict(res)
    res["HOTA_FP"] = np.zeros_like(res["HOTA_TP"])
    res["DetRe"] = res["HOTA_TP"] / np.maximum(1, res["HOTA_TP"] + res["HOTA_FN"])
    res["DetPr"] = np.ones_like(res["HOTA_TP"])  # no FP → precision=1 when TP>0 else nan-ish
    res["DetPr"] = np.where(res["HOTA_TP"] > 0, 1.0, 0.0)
    res["DetA"] = res["HOTA_TP"] / np.maximum(1, res["HOTA_TP"] + res["HOTA_FN"])  # = DetRe
    res["HOTA"] = np.sqrt(res["DetA"] * res["AssA"])
    res["OWTA"] = np.sqrt(res["DetRe"] * res["AssA"])
    res["HOTA(0)"] = float(res["HOTA"][0])
    res["LocA(0)"] = float(res["LocA"][0])
    res["HOTALocA(0)"] = res["HOTA(0)"] * res["LocA(0)"]
    return res


def combine_sequences_ignore(all_res: List[dict]) -> dict:
    from eval_per_kp_hota_oks import _finalize_hota

    out = {f: np.zeros(len(ALPHAS), dtype=float) for f in ("HOTA_TP", "HOTA_FN", "HOTA_FP")}
    for r in all_res:
        out["HOTA_TP"] += r["HOTA_TP"]
        out["HOTA_FN"] += r["HOTA_FN"]
        # ignore FP
    for f in ("AssA", "AssRe", "AssPr"):
        out[f] = sum(r[f] * r["HOTA_TP"] for r in all_res) / np.maximum(
            1e-10, out["HOTA_TP"]
        )
    out["LocA"] = sum(r["LocA"] * r["HOTA_TP"] for r in all_res) / np.maximum(
        1e-10, out["HOTA_TP"]
    )
    out["DetRe"] = out["HOTA_TP"] / np.maximum(1, out["HOTA_TP"] + out["HOTA_FN"])
    out["DetPr"] = np.where(out["HOTA_TP"] > 0, 1.0, 0.0)
    out["DetA"] = out["DetRe"].copy()
    out["HOTA"] = np.sqrt(out["DetA"] * out["AssA"])
    out["OWTA"] = np.sqrt(out["DetRe"] * out["AssA"])
    out["HOTA(0)"] = float(out["HOTA"][0])
    out["LocA(0)"] = float(out["LocA"][0])
    out["HOTALocA(0)"] = out["HOTA(0)"] * out["LocA(0)"]
    return out


def mean_kp_hota(
    gt: Labels, pred: Labels, stddev: float, ignore_fp: bool
) -> float:
    hotas = []
    for ki in range(len(PARTS)):
        gids, tids, sims = extract_per_kp_sequence(gt, pred, ki, stddev)
        if ignore_fp:
            res = hota_eval_sequence_ignore_fp(gids, tids, sims)
        else:
            res = hota_eval_sequence(gids, tids, sims)
        hotas.append(float(np.mean(res["HOTA"])))
    return float(np.mean(hotas)) if hotas else float("nan")


def mean_kp_hota_combined(
    seg_preds: List[Tuple[Labels, Labels]], stddev: float, ignore_fp: bool
) -> float:
    """Combine over segs per keypoint (TrackEval), then mean over keypoints."""
    hotas = []
    for ki in range(len(PARTS)):
        per_seg = []
        for gt, pred in seg_preds:
            gids, tids, sims = extract_per_kp_sequence(gt, pred, ki, stddev)
            if ignore_fp:
                per_seg.append(hota_eval_sequence_ignore_fp(gids, tids, sims))
            else:
                per_seg.append(hota_eval_sequence(gids, tids, sims))
        if ignore_fp:
            comb = combine_sequences_ignore(per_seg)
        else:
            comb = combine_sequences(per_seg)
        hotas.append(float(np.mean(comb["HOTA"])))
    return float(np.mean(hotas)) if hotas else float("nan")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-list", type=int, nargs="+", default=list(range(10, 101, 10)))
    ap.add_argument(
        "--methods",
        nargs="+",
        default=["dlc_plain", "sleap_gui", "eloftr_r16"],
    )
    ap.add_argument("--oks-stddev", type=float, default=0.1)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--split-root", type=Path, default=DLC_SPLIT_ROOT)
    ap.add_argument("--frames-root", type=Path, default=DATA_WORM)
    ap.add_argument("--dlc-fullseq", type=Path, default=DLC_FULLSEQ_OUT)
    ap.add_argument("--dlc-projects", type=Path, default=DLC_PROJECTS)
    ap.add_argument("--sleap-gui", type=Path, default=SLEAP_GUI_PRED)
    ap.add_argument(
        "--eloftr-root",
        type=Path,
        default=ELOFTR_MATCH_ROOT,
    )
    ap.add_argument(
        "--eloftr-tag",
        default=None,
        help="EloFTR match directory timestamp; defaults to the latest per sequence",
    )
    ap.add_argument(
        "--full",
        action="store_true",
        help="Also report RMSE_direct / RMSE_interp_then_rematch",
    )
    return ap.parse_args()


def main() -> int:
    ns = parse_args()

    split_root = ns.split_root / (
        "train_size_sweep" if ns.seed == 42 else f"train_size_sweep_seed{ns.seed}"
    )
    if not split_root.is_dir():
        raise SystemExit(f"missing split root: {split_root}")

    gt_cache = {
        seg: proto.build_gt_labels(
            seg, split_root, ns.frames_root, interpolate_missing=False
        )
        for seg in SEGS
    }

    ns.out.mkdir(parents=True, exist_ok=True)
    rows: List[dict] = []
    by_seg_rows: List[dict] = []

    print(
        f"{'method':10} {'N':>3} {'RMSE_m5':>9} {'RMSE_wf':>9} "
        f"{'HOTA_d':>8} {'HOTA_dw':>8} {'HOTA_i':>8} {'HOTA_iw':>8}",
        flush=True,
    )

    for N in ns.n_list:
        for method in ns.methods:
            rmse_d, rmse_o, rmse_i2r = [], [], []
            hota_dir_segs: List[float] = []
            hota_ign_segs: List[float] = []
            weights: List[float] = []
            segs_ok: List[str] = []
            seg_preds_raw: List[Tuple[Labels, Labels]] = []
            skipped = 0
            for seg in SEGS:
                gt, nti = gt_cache[seg]
                pred_raw = load_pred(
                    method,
                    ns.seed,
                    N,
                    seg,
                    gt,
                    nti,
                    ns.dlc_fullseq,
                    ns.dlc_projects,
                    ns.sleap_gui,
                    ns.eloftr_root,
                    eloftr_tag=ns.eloftr_tag,
                )
                if pred_raw is None:
                    skipped += 1
                    continue

                # Fixed table: 31 even test frames per sequence
                w_frames = float(
                    SEG_N_FRAMES.get(seg, len(gt.labeled_frames) or 0)
                )
                weights.append(w_frames)
                segs_ok.append(seg)

                # RMSE: per-frame OKS rematch -> align to GT -> then interpolate
                rmse_seg = rematch_then_interp_rmse(gt, pred_raw, ns.oks_stddev)
                rmse_o.append(rmse_seg)

                if ns.full:
                    pred_fill, _ = proto.interpolate_pred_tracks(pred_raw)
                    name_map = first_frame_oks_map(gt, pred_fill, ns.oks_stddev)
                    rmse_d.append(identity_rmse(gt, pred_fill, name_map))
                    rmse_i2r.append(rematch_rmse(gt, pred_fill, ns.oks_stddev))

                # Per-sequence HOTA (for wframe); cross-sequence combine still uses TrackEval
                hd = mean_kp_hota(gt, pred_raw, ns.oks_stddev, ignore_fp=False)
                hi = mean_kp_hota(gt, pred_raw, ns.oks_stddev, ignore_fp=True)
                hota_dir_segs.append(hd)
                hota_ign_segs.append(hi)
                seg_preds_raw.append((gt, pred_raw))

                by_seg_rows.append(
                    {
                        "dataset": "6worm",
                        "seed": ns.seed,
                        "method": method,
                        "N": N,
                        "seg": seg,
                        "n_frames": int(w_frames),
                        "RMSE_oks_match": rmse_seg,
                        "HOTA_direct": hd,
                        "HOTA_ignore": hi,
                    }
                )

            if skipped == len(SEGS):
                print(f"[skip all] {method} N{N}", flush=True)
                continue

            hota_dir = mean_kp_hota_combined(
                seg_preds_raw, ns.oks_stddev, ignore_fp=False
            )
            hota_ign = mean_kp_hota_combined(
                seg_preds_raw, ns.oks_stddev, ignore_fp=True
            )
            row = {
                "dataset": "6worm",
                "seed": ns.seed,
                "method": method,
                "N": N,
                "n_segs": len(SEGS) - skipped,
                "n_frames": int(sum(weights)),
                "RMSE_oks_match": mean5(rmse_o),
                "RMSE_oks_match_wframe": rmse_wframe(rmse_o, weights),
                "HOTA_direct": hota_dir,
                "HOTA_direct_wframe": hota_wframe(hota_dir_segs, weights),
                "HOTA_ignore": hota_ign,
                "HOTA_ignore_wframe": hota_wframe(hota_ign_segs, weights),
            }
            # Wide table: one column per sequence, easy to compare
            for seg, rv, hd, hi, wf in zip(
                segs_ok, rmse_o, hota_dir_segs, hota_ign_segs, weights
            ):
                row[f"RMSE_oks_match__{seg}"] = rv
                row[f"HOTA_direct__{seg}"] = hd
                row[f"HOTA_ignore__{seg}"] = hi
                row[f"n_frames__{seg}"] = int(wf)
            if ns.full:
                row["RMSE_direct"] = mean5(rmse_d)
                row["RMSE_direct_wframe"] = rmse_wframe(rmse_d, weights)
                row["RMSE_interp_then_rematch"] = mean5(rmse_i2r)
                row["RMSE_interp_then_rematch_wframe"] = rmse_wframe(rmse_i2r, weights)
            rows.append(row)
            print(
                f"{method:10} {N:3d} "
                f"{row['RMSE_oks_match']:9.2f} {row['RMSE_oks_match_wframe']:9.2f} "
                f"{row['HOTA_direct']:8.4f} {row['HOTA_direct_wframe']:8.4f} "
                f"{row['HOTA_ignore']:8.4f} {row['HOTA_ignore_wframe']:8.4f}",
                flush=True,
            )

    keys = [
        "dataset",
        "seed",
        "method",
        "N",
        "n_segs",
        "n_frames",
        "RMSE_oks_match",
        "RMSE_oks_match_wframe",
        "HOTA_direct",
        "HOTA_direct_wframe",
        "HOTA_ignore",
        "HOTA_ignore_wframe",
    ]
    for seg in SEGS:
        keys += [
            f"RMSE_oks_match__{seg}",
            f"HOTA_direct__{seg}",
            f"HOTA_ignore__{seg}",
            f"n_frames__{seg}",
        ]
    if ns.full:
        keys = [
            "dataset",
            "seed",
            "method",
            "N",
            "n_segs",
            "n_frames",
            "RMSE_direct",
            "RMSE_direct_wframe",
            "RMSE_oks_match",
            "RMSE_oks_match_wframe",
            "RMSE_interp_then_rematch",
            "RMSE_interp_then_rematch_wframe",
            "HOTA_direct",
            "HOTA_direct_wframe",
            "HOTA_ignore",
            "HOTA_ignore_wframe",
        ]
        for seg in SEGS:
            keys += [
                f"RMSE_oks_match__{seg}",
                f"HOTA_direct__{seg}",
                f"HOTA_ignore__{seg}",
                f"n_frames__{seg}",
            ]

    out_csv = ns.out / f"summary_seed{ns.seed}.csv"
    with out_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in keys})

    by_seg_keys = [
        "dataset",
        "seed",
        "method",
        "N",
        "seg",
        "n_frames",
        "RMSE_oks_match",
        "HOTA_direct",
        "HOTA_ignore",
    ]
    by_seg_csv = ns.out / f"by_seg_seed{ns.seed}.csv"
    with by_seg_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=by_seg_keys)
        w.writeheader()
        for r in by_seg_rows:
            w.writerow({k: r.get(k, "") for k in by_seg_keys})

    (ns.out / "README.md").write_text(
        """# Metrics: RMSE (OKS rematch → interp) + HOTA×2

- `RMSE_oks_match`: mean5 of per-seg RMSE (OKS rematch → align → interpolate)
- `RMSE_oks_match_wframe`: `sqrt(sum(n_i * rmse_i^2) / sum(n_i))` with n=(31,31,31,31,31)
- `HOTA_direct` / `HOTA_ignore`: TrackEval combine over segs (TP-weighted)
- `HOTA_*_wframe`: per-seg MEAN_KP HOTA, linear frame-weighted
- `by_seg_seed*.csv`: one row per method×N×segment
- `summary_seed*.csv` also has `*__{seg}` wide columns

Generated by `python/eval_rmse_hota_n_sweep.py`.
""",
        encoding="utf-8",
    )
    print(f"wrote {out_csv}", flush=True)
    print(f"wrote {by_seg_csv}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
