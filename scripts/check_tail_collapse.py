"""Tail collapse detection (standalone experiment script, not wired into the pipeline).

Idea: tail keypoints should always sit at the far end of the mask; when the tail is occluded and the match is forced onto the body,
its normalized radius to the mask centroid shrinks markedly. This only uses the predicted points and the per-frame mask, not cycle.

Normalized radius:
    c = mask foreground centroid
    s = sqrt(foreground area)   # use area as the scale; more stable than "max radius" when the tail is occluded
    r_i = ||p_i - c|| / s

The reference radius is the 90th percentile of each keypoint's r (the tail is usually extended); an alarm fires only when r is clearly below the reference.
An alarm requires >= min_run consecutive frames, to avoid single-frame noise.

Usage:
    python scripts/check_tail_collapse.py \
        --match-dir outputs/3mouse/match_eloftr_full_sparse/4_10-30s_smooth \
        --masks-dir outputs/3mouse/segmentation/4_10-30s/masks_swapfix \
        --out-csv /tmp/tail_4.csv
"""
from __future__ import annotations

import argparse
import csv
import glob
import math
import os
import re
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np


def _pred_frames(id_dir: Path) -> list[tuple[int, Path]]:
    out = []
    for p in id_dir.glob("frameB_*_pred.txt"):
        m = re.search(r"frameB_(\d+)_", p.name)
        if m:
            out.append((int(m.group(1)), p))
    return sorted(out)


def _mask_path(masks_dir: Path, frame: int, id_num: int) -> Path | None:
    for name in (f"frame_{frame:06d}_id_{id_num}.png",
                 f"frame_{frame:06d}_id_{id_num:02d}.png"):
        p = masks_dir / name
        if p.is_file():
            return p
    return None


def _mask_geom(path: Path) -> tuple[np.ndarray, float] | None:
    """Return (centroid [x,y], sqrt(area)); returns None for an empty mask."""
    m = cv2.imread(str(path), 0)
    if m is None:
        return None
    mo = cv2.moments(m, binaryImage=True)
    area = float(mo["m00"])
    if area <= 0:
        return None
    c = np.array([mo["m10"] / area, mo["m01"] / area], dtype=np.float64)
    return c, math.sqrt(area)


def _runs(flags: list[bool]) -> list[tuple[int, int]]:
    out, i, n = [], 0, len(flags)
    while i < n:
        if not flags[i]:
            i += 1
            continue
        j = i
        while j < n and flags[j]:
            j += 1
        out.append((i, j))
        i = j
    return out


def _filter_min_run(flags: list[bool], min_run: int) -> list[bool]:
    out = [False] * len(flags)
    for a, b in _runs(flags):
        if b - a >= min_run:
            for i in range(a, b):
                out[i] = True
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--match-dir", required=True, help="Per-video prediction directory (prefer *_smooth)")
    ap.add_argument("--masks-dir", required=True)
    ap.add_argument("--tail-count", type=int, default=3, help="Number of consecutive tail keypoints at the end (index 9 is often the tail base; default takes only 10-12)")
    ap.add_argument("--tau-r", type=float, default=0.6,
                    help="How far the normalized radius must fall below the reference to alarm (area-scale units, per-point diagnosis only)")
    ap.add_argument("--tau-ratio", type=float, default=0.3,
                    help="Alarm when the median of the tail points' r/ref falls below 1-tau_ratio (joint criterion)")
    ap.add_argument("--ref-pct", type=float, default=90.0, help="Percentile for the reference radius / tail chain length")
    ap.add_argument("--min-run", type=int, default=2)
    ap.add_argument("--chain-ratio", type=float, default=0.6,
                    help="Also count as collapse when the tail chain length is below this fraction of the reference (statistics only, not used for the radius alarm)")
    ap.add_argument("--tau-thick", type=float, default=0.45,
                    help="Distance from the point to the mask boundary divided by that frame's body thickness; above this is treated as inside the body")
    ap.add_argument("--out-csv", default=None)
    a = ap.parse_args()

    match_dir = Path(a.match_dir)
    masks_dir = Path(a.masks_dir)
    id_dirs = sorted([d for d in match_dir.glob("id_*") if d.is_dir()])
    if not id_dirs:
        raise SystemExit(f"no id_* dirs under {match_dir}")

    csv_rows = []
    print(f"[tail] {match_dir}")
    print(f"[tail] ids: {[d.name for d in id_dirs]}")
    grand = defaultdict(int)

    for id_dir in id_dirs:
        id_num = int(id_dir.name.split("_")[1])
        frames = _pred_frames(id_dir)
        if not frames:
            continue
        # Load all radii + mask thickness (distance transform)
        radii, thicks, tail_frames = [], [], []
        for fr, p in frames:
            mp = _mask_path(masks_dir, fr, id_num)
            if mp is None:
                continue
            geom = _mask_geom(mp)
            if geom is None:
                continue
            pts = np.loadtxt(p)
            if pts.ndim == 1:
                pts = pts[None, :]
            if pts.shape[1] < 2:
                continue
            c, s = geom
            r = np.linalg.norm(pts[:, :2] - c, axis=1) / s
            m = cv2.imread(str(mp), 0)
            dt = cv2.distanceTransform((m > 0).astype(np.uint8), cv2.DIST_L2, 5)
            fg = dt[dt > 0]
            body_thick = float(np.percentile(fg, 90)) if fg.size else 1.0
            h, w = m.shape
            xi = np.clip(pts[:, 0].round().astype(int), 0, w - 1)
            yi = np.clip(pts[:, 1].round().astype(int), 0, h - 1)
            # Normalize by "that frame's body thickness": the tail is thin (~0.1) and the body interior is near 0.5-1.0.
            # A curled tail stays thin and does not cause a false alarm; the value only rises when the point is forced onto the body.
            thick = dt[yi, xi].astype(np.float64) / max(body_thick, 1e-3)
            radii.append(r)
            thicks.append(thick)
            tail_frames.append(fr)
        if not radii:
            continue
        R = np.stack(radii)                     # [T, K]
        TH = np.stack(thicks)                   # [T, K]
        K = R.shape[1]
        finite = np.isfinite(R)
        med = np.array([np.nanmedian(R[finite[:, k], k]) if finite[:, k].any() else -1
                        for k in range(K)])
        # Keypoints are ordered body -> tail tip, so the tail is the consecutive run at the end; it cannot be picked by radius,
        # otherwise large-radius points on the nose/head would also be selected and break the tail chain.
        n_tail = max(1, min(a.tail_count, K))
        tail_k = list(range(K - n_tail, K))
        ref = {}
        for k in tail_k:
            v = R[finite[:, k], k]
            ref[k] = float(np.percentile(v, a.ref_pct)) if len(v) else float("nan")

        # Radius alarm + consecutive-frame filtering
        T = R.shape[0]
        flags = {k: [False] * T for k in tail_k}
        for k in tail_k:
            rk = R[:, k]
            flags[k] = [bool(np.isfinite(v) and np.isfinite(ref[k]) and v < ref[k] - a.tau_r)
                        for v in rk]
        flags = {k: _filter_min_run(v, a.min_run) for k, v in flags.items()}

        # Thickness criterion: tail points should hug the mask boundary (thin); when forced into the body the distance transform rises markedly.
        # This quantity is insensitive to "a curled tail" -- a curled tail is still thin.
        tref = {}
        for k in tail_k:
            v = TH[finite[:, k], k]
            tref[k] = float(np.median(v)) if len(v) else float("nan")
        th_flags = {}
        for k in tail_k:
            th_flags[k] = [bool(np.isfinite(v) and v > a.tau_thick) for v in TH[:, k]]
        th_flags = {k: _filter_min_run(v, a.min_run) for k, v in th_flags.items()}
        med_th = np.nanmedian(TH[:, tail_k], axis=1) if len(tail_k) else np.full(T, np.nan)
        joint_th = [bool(np.isfinite(v) and v > a.tau_thick) for v in med_th]
        joint_th = _filter_min_run(joint_th, a.min_run)

        # Joint criterion: the median r/ref over the tail points drops clearly (a single curled point does not trigger it)
        ratio = np.full((T, len(tail_k)), np.nan)
        for j, k in enumerate(tail_k):
            if np.isfinite(ref[k]) and ref[k] > 0:
                ratio[:, j] = R[:, k] / ref[k]
        med_ratio = np.nanmedian(ratio, axis=1) if len(tail_k) else np.full(T, np.nan)
        joint = [bool(np.isfinite(v) and v < 1.0 - a.tau_ratio) for v in med_ratio]
        joint = _filter_min_run(joint, a.min_run)

        # Tail chain length (in keypoint order), for reference only
        order = sorted(tail_k)
        pts_by_t = []
        for fr, p in frames:
            if fr not in tail_frames:
                continue
            pts = np.loadtxt(p)
            if pts.ndim == 1:
                pts = pts[None, :]
            pts_by_t.append(pts)
        chain = []
        for t in range(T):
            if len(order) < 2:
                chain.append(float("nan")); continue
            P = pts_by_t[t]
            L = sum(float(np.linalg.norm(P[order[i + 1], :2] - P[order[i], :2]))
                    for i in range(len(order) - 1))
            mp = _mask_path(masks_dir, tail_frames[t], id_num)
            geom = _mask_geom(mp) if mp else None
            chain.append(L / geom[1] if geom else float("nan"))
        cv = [v for v in chain if np.isfinite(v)]
        chain_ref = float(np.percentile(cv, a.ref_pct)) if cv else float("nan")
        chain_bad = [bool(np.isfinite(v) and np.isfinite(chain_ref)
                          and v < a.chain_ratio * chain_ref) for v in chain]
        chain_bad = _filter_min_run(chain_bad, a.min_run)

        n_tail_pts = sum(sum(v) for v in flags.values())
        n_frames_bad = len({i for k in tail_k for i, v in enumerate(flags[k]) if v})
        n_chain = sum(chain_bad)
        print(f"\n[{id_dir.name}] frames={T} K={K} tail_k={[k + 1 for k in tail_k]}")
        print("  median r:", [round(float(med[k]), 2) for k in tail_k],
              " ref r(p%d):" % int(a.ref_pct), [round(ref[k], 2) for k in tail_k])
        for k in tail_k:
            rk = R[:, k]
            v = rk[np.isfinite(rk)]
            tk = TH[:, k]
            tv = tk[np.isfinite(tk)]
            print(f"  kpt{k+1}: r p10/p50/p90={np.percentile(v,10):.2f}/{np.percentile(v,50):.2f}/"
                  f"{np.percentile(v,90):.2f}  thick p10/p50/p90="
                  f"{np.percentile(tv,10):.2f}/{np.percentile(tv,50):.2f}/{np.percentile(tv,90):.2f}"
                  f"  r_flag={sum(flags[k])}  thick_flag={sum(th_flags[k])}")
        print(f"  total flagged point-frames={n_tail_pts} ({100*n_tail_pts/(T*len(tail_k)):.2f}% of tail points)")
        print(f"  frames with >=1 flagged tail point={n_frames_bad} ({100*n_frames_bad/T:.1f}%)")
        print(f"  joint radius drop (median ratio < {1-a.tau_ratio:.2f}): "
              f"{sum(joint)} frames ({100*sum(joint)/T:.1f}%), episodes={len(_runs(joint))}")
        print(f"  joint thickness (median > {a.tau_thick:.2f}): "
              f"{sum(joint_th)} frames ({100*sum(joint_th)/T:.1f}%), episodes={len(_runs(joint_th))}")
        thick_eps = []
        for k in tail_k:
            for x, y in _runs(th_flags[k]):
                thick_eps.append((y - x, tail_frames[x], tail_frames[y - 1], k + 1))
        thick_eps.sort(reverse=True)
        n_thick_frames = len({i for k in tail_k for i, v in enumerate(th_flags[k]) if v})
        print(f"  per-point thick flags={sum(sum(v) for v in th_flags.values())}, "
              f"frames with any={n_thick_frames} ({100*n_thick_frames/T:.1f}%)")
        if thick_eps:
            print(f"  top thick episodes (len,start,end,kpt): {thick_eps[:5]}")
        print(f"  chain: ref={chain_ref:.2f}, frames below {a.chain_ratio:.2f}*ref={n_chain} "
              f"({100*n_chain/T:.1f}%), episodes={len(_runs(chain_bad))}")
        grand["frames"] += T
        grand["tail_pts"] += T * len(tail_k)
        grand["flagged"] += n_tail_pts
        grand["bad_frames"] += n_frames_bad
        grand["joint"] += sum(joint)
        grand["chain"] += n_chain
        grand["thick"] += sum(joint_th)
        grand["thick_pts"] += sum(sum(v) for v in th_flags.values())
        grand["thick_frames"] += n_thick_frames

        if a.out_csv:
            for k in tail_k:
                for i in range(T):
                    if flags[k][i] or th_flags[k][i]:
                        why = "r+thick" if flags[k][i] and th_flags[k][i] else (
                            "radius" if flags[k][i] else "thick")
                        csv_rows.append([tail_frames[i], id_dir.name, k + 1, why,
                                         f"{R[i, k]:.3f}", f"{ref[k]:.3f}",
                                         f"{TH[i, k]:.3f}", f"{tref[k]:.3f}"])

    if grand["tail_pts"]:
        print(f"\n[summary] flagged tail point-frames: {grand['flagged']}/{grand['tail_pts']} "
              f"({100*grand['flagged']/grand['tail_pts']:.2f}%), "
              f"frames with any: {grand['bad_frames']}/{grand['frames']} "
              f"({100*grand['bad_frames']/max(1,grand['frames']):.1f}%)")
        print(f"[summary] joint radius-drop frames: {grand['joint']} "
              f"({100*grand['joint']/max(1,grand['frames']):.1f}%), "
              f"joint thick frames: {grand['thick']} "
              f"({100*grand['thick']/max(1,grand['frames']):.1f}%), "
              f"chain-collapse frames: {grand['chain']} "
              f"({100*grand['chain']/max(1,grand['frames']):.1f}%)")
        print(f"[summary] per-point body-thickness flags: {grand['thick_pts']} point-frames, "
              f"frames with any: {grand['thick_frames']}/{grand['frames']} "
              f"({100*grand['thick_frames']/max(1,grand['frames']):.1f}%)")
    if a.out_csv and csv_rows:
        Path(a.out_csv).parent.mkdir(parents=True, exist_ok=True)
        with open(a.out_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["frame", "id_dir", "kpt", "reason", "r", "r_ref", "thick", "thick_ref"])
            w.writerows(csv_rows)
        print(f"[tail] wrote {len(csv_rows)} rows -> {a.out_csv}")


if __name__ == "__main__":
    main()
