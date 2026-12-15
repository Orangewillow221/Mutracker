#!/usr/bin/env python3
"""Offline ID swap detection and repair (post-processing, does not touch SAM3).

Usage:
    python3 fix_id_swaps.py <mask_dir>                      # fix, output to <mask_dir>_swapfix
    python3 fix_id_swaps.py <mask_dir> --report-only        # report only, write no files
    python3 fix_id_swaps.py <mask_dir> --inplace            # replace in place (write to a temp dir, then swap)
    Optional: --close-scale --window --confirm --max-look --min-speed

Principle:
    1. Read all masks, compute per-ID per-frame centroid/area
    2. Find all "approach events" (two IDs' centroid distance < close_scale * body length)
    3. Estimate each ID's average velocity from the `window` frames before the event
       (only pre-event data, so it is uncontaminated)
    4. Within `max_look` frames after the event, if the cumulative displacement of both
       IDs matches "the other one's velocity" extrapolation for `confirm` consecutive
       frames (bidirectional violation) -> declare an ID swap
    5. Compose the permutations of all swap events in time order and rewrite the mask
       files of the affected frames
"""

import argparse
import os
import re
import shutil
import sys

import cv2
import numpy as np

PAT = re.compile(r"frame_(\d{6})_id_(\d+)\.png$")


def load_masks(mask_dir):
    """Return ids, frames, cent[(fr,oid)]->xy|None, area[(fr,oid)]->int"""
    ids, frames, files = set(), set(), {}
    for fn in os.listdir(mask_dir):
        m = PAT.match(fn)
        if m:
            fr, oid = int(m.group(1)), int(m.group(2))
            files[(fr, oid)] = fn
            frames.add(fr)
            ids.add(oid)
    ids, frames = sorted(ids), sorted(frames)
    cent, area = {}, {}
    n = len(files)
    for k, ((fr, oid), fn) in enumerate(sorted(files.items())):
        m = cv2.imread(os.path.join(mask_dir, fn), cv2.IMREAD_GRAYSCALE)
        if m is None:
            cent[(fr, oid)], area[(fr, oid)] = None, 0
        else:
            ys, xs = np.nonzero(m)
            if len(xs) == 0:
                cent[(fr, oid)], area[(fr, oid)] = None, 0
            else:
                cent[(fr, oid)] = np.array([xs.mean(), ys.mean()], dtype=np.float64)
                area[(fr, oid)] = int(len(xs))
        if (k + 1) % 2000 == 0:
            print(f"  Reading {k + 1}/{n}", flush=True)
    return ids, frames, cent, area


def body_len(med_area):
    # Estimate body length as 2.5 * sqrt(median area) (same order of magnitude as calib's major)
    return 2.5 * np.sqrt(max(med_area, 1.0))


def find_episodes(presence, dist, close_d, max_gap=3):
    """Return [(T0, T1)] approach events (T0 first close frame, T1 last close frame),
    merging gaps <= max_gap"""
    close = [t for t in presence if dist[t] is not None and dist[t] < close_d]
    eps = []
    for t in close:
        if eps and t - eps[-1][1] <= max_gap + 1:
            eps[-1][1] = t
        else:
            eps.append([t, t])
    return eps


def estimate_velocity(cent, area, oid, frames, anchor, window, min_area):
    """Average per-frame displacement over the `window` frames before `anchor`;
    returns None if there are too few samples or the area is too small"""
    pts, ts = [], []
    f = anchor
    while f in frames and len(ts) < window + 1:
        c = cent.get((f, oid))
        if c is not None and area.get((f, oid), 0) >= min_area:
            pts.append(c)
            ts.append(f)
        f -= 1
    if len(pts) < 3:
        return None
    pts = pts[::-1]
    ts = ts[::-1]
    span = ts[-1] - ts[0]
    if span <= 0:
        return None
    return (pts[-1] - pts[0]) / span


def step_costs(cent, area, i, j, t0, horizon, min_area, v_i, v_j):
    """Fit cost of per-frame steps against the two velocities inside the window.
    Returns (cost_self, cost_cross): self=each keeps its own velocity, cross=velocities swapped."""
    cs_self = cs_cross = 0.0
    n = 0
    for t in range(t0, t0 + horizon):
        ci, cj = cent.get((t, i)), cent.get((t, j))
        ci_p, cj_p = cent.get((t - 1, i)), cent.get((t - 1, j))
        if ci is None or cj is None or ci_p is None or cj_p is None:
            continue
        if area.get((t, i), 0) < min_area or area.get((t, j), 0) < min_area:
            continue
        si, sj = ci - ci_p, cj - cj_p
        cs_self += float(np.sum((si - v_i) ** 2) + np.sum((sj - v_j) ** 2))
        cs_cross += float(np.sum((si - v_j) ** 2) + np.sum((sj - v_i) ** 2))
        n += 1
    return cs_self, cs_cross, n


def detect_swaps(ids, frames, cent, area, args):
    med_area = float(np.median([a for a in area.values() if a > 0])) if any(
        a > 0 for a in area.values()
    ) else 1.0
    min_area = 0.15 * med_area  # frames with too small an area do not participate in the decision
    blen = body_len(med_area)
    close_d = args.close_scale * blen
    print(f"med_area={med_area:.0f} body_len={blen:.1f} close_d={close_d:.1f}")

    events = []  # (t_start, confirmed_at, (i, j))
    for a_i in range(len(ids)):
        for b_i in range(a_i + 1, len(ids)):
            i, j = ids[a_i], ids[b_i]
            both = [t for t in frames if cent.get((t, i)) is not None and cent.get((t, j)) is not None]
            if not both:
                continue
            dist = {t: float(np.linalg.norm(cent[(t, i)] - cent[(t, j)])) for t in both}
            for T0, T1 in find_episodes(both, dist, close_d):
                # Crossing point Tc = frame with the smallest distance inside the episode;
                # everything is anchored on it
                cand = [t for t in both if T0 <= t <= T1]
                Tc = min(cand, key=lambda t: dist[t])
                if dist[Tc] > 0.35 * close_d:
                    continue  # only came close without really crossing; relabeling would create a big jump
                anchor = Tc - 1
                if anchor not in frames:
                    continue
                # Velocities are estimated before the crossing point (not polluted by the swap)
                v_i = estimate_velocity(cent, area, i, frames, anchor, args.window, min_area)
                v_j = estimate_velocity(cent, area, j, frames, anchor, args.window, min_area)
                if v_i is None or v_j is None:
                    continue
                ni, nj = np.linalg.norm(v_i), np.linalg.norm(v_j)
                if ni < args.min_speed or nj < args.min_speed:
                    continue  # speed too low, the prediction has no discriminative power; skip (genuinely ambiguous)
                dvel = float(np.linalg.norm(v_i - v_j))
                if dvel < 2.5 or dvel < 0.8 * max(ni, nj):
                    continue  # the two fish are indistinguishable by velocity, so a swap is moot (same direction/speed filtered out)
                # Candidate trigger: bidirectional local step violations for `confirm`
                # consecutive frames after the crossing point
                streak = 0
                ok = False
                for t in [x for x in frames if Tc + 1 <= x <= Tc + args.max_look]:
                    ci, cj = cent.get((t, i)), cent.get((t, j))
                    ci_p, cj_p = cent.get((t - 1, i)), cent.get((t - 1, j))
                    if ci is None or cj is None or ci_p is None or cj_p is None:
                        streak = 0
                        continue
                    step_i, step_j = ci - ci_p, cj - cj_p
                    viol_i = np.linalg.norm(step_i - v_j) < np.linalg.norm(step_i - v_i)
                    viol_j = np.linalg.norm(step_j - v_i) < np.linalg.norm(step_j - v_j)
                    if viol_i and viol_j:
                        streak += 1
                        if streak >= args.confirm:
                            ok = True
                            break
                    else:
                        streak = 0
                if not ok:
                    continue
                # Improvement check: the swapped-velocity fit must be clearly better than each own velocity
                cs_self, cs_cross, n = step_costs(
                    cent, area, i, j, Tc + 1, args.verify_horizon, min_area, v_i, v_j)
                if n < 5 or cs_self <= 0:
                    continue
                ratio = cs_cross / cs_self
                if ratio >= args.verify_ratio:
                    continue
                # Deduplicate the same pair: keep only the first event within 40 frames
                if any(p == (i, j) and Tc - t0 < 40 for t0, _, p in events):
                    continue
                print(f"SWAP: ID{i}<->ID{j}  cross_frame={Tc}(d={dist[Tc]:.1f})  "
                      f"|v{i}|={ni:.1f} |v{j}|={nj:.1f} |dv|={dvel:.1f}  "
                      f"cost ratio cross/self={ratio:.2f} ({n}f)")
                # Relabel start point: the frame near Tc with the smallest "relabel gap sum"
                # gap(t) = |P_i(t-1)-P_j(t)| + |P_j(t-1)-P_i(t)|; the smaller it is, the smoother the relabel
                best_t, best_gap = Tc, None
                for t in [x for x in both if Tc - 3 <= x <= Tc + 3]:
                    pi1, pj1 = cent.get((t - 1, i)), cent.get((t - 1, j))
                    pi0, pj0 = cent.get((t, i)), cent.get((t, j))
                    if pi1 is None or pj1 is None or pi0 is None or pj0 is None:
                        continue
                    gap = float(np.linalg.norm(pi1 - pj0) + np.linalg.norm(pj1 - pi0))
                    if best_gap is None or gap < best_gap:
                        best_t, best_gap = t, gap
                events.append((best_t, best_t + args.confirm, (i, j)))
    events.sort(key=lambda e: e[0])
    return events, med_area


def continuity_stats(ids, frames, cent):
    stats = {}
    for oid in ids:
        steps = []
        prev = None
        for t in frames:
            c = cent.get((t, oid))
            if c is None:
                continue
            if prev is not None and t - prev[0] == 1:
                steps.append(float(np.linalg.norm(c - prev[1])))
            prev = (t, c)
        if steps:
            stats[oid] = (max(steps), float(np.median(steps)), len(steps))
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mask_dir")
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--inplace", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--close-scale", type=float, default=2.0)
    ap.add_argument("--window", type=int, default=8)
    ap.add_argument("--confirm", type=int, default=3)
    ap.add_argument("--max-look", type=int, default=15)
    ap.add_argument("--min-speed", type=float, default=1.5)
    ap.add_argument("--verify-horizon", type=int, default=12)
    ap.add_argument("--verify-ratio", type=float, default=0.7)
    args = ap.parse_args()

    print(f"Reading {args.mask_dir}")
    ids, frames, cent, area = load_masks(args.mask_dir)
    print(f"IDs={ids}  frames={len(frames)}")

    print("\n[1/3] Detect swap events")
    events, med_area = detect_swaps(ids, frames, cent, area, args)
    if not events:
        print("No ID swaps detected; nothing to fix.")
        if args.report_only:
            return
        # A complete swapfix directory must still be produced (verbatim copies): the segment
        # stage uses its completeness to decide whether a re-run is needed, and returning
        # early here would make every pipeline scan all masks again (with a single animal a
        # swap can never be detected).

    print("\n[2/3] Continuity before fix (max_step, median_step, n)")
    for oid, s in sorted(continuity_stats(ids, frames, cent).items()):
        print(f"  ID{oid}: max={s[0]:.1f} med={s[1]:.2f} n={s[2]}")

    if args.report_only:
        print("\n(--report-only, no files written)")
        return

    print("\n[3/3] Relabel and write")
    out_dir = args.out or (args.mask_dir.rstrip("/") + "_swapfix")
    if args.inplace:
        tmp_dir = args.mask_dir.rstrip("/") + "_swapfix_tmp"
        if os.path.exists(tmp_dir):
            shutil.rmtree(tmp_dir)
        os.makedirs(tmp_dir)
        target = tmp_dir
    else:
        if os.path.exists(out_dir):
            shutil.rmtree(out_dir)
        os.makedirs(out_dir)
        target = out_dir

    # Compose permutations (in event time order)
    events.sort(key=lambda e: e[0])
    live = {}  # orig_id -> current_label
    n_relabel = 0
    ei = 0
    for t in frames:
        while ei < len(events) and events[ei][0] <= t:
            i, j = events[ei][2]
            src_i = [k for k, v in live.items() if v == i]
            src_j = [k for k, v in live.items() if v == j]
            si = src_i[0] if src_i else i
            sj = src_j[0] if src_j else j
            live[si], live[sj] = j, i
            ei += 1
        for oid in ids:
            src = os.path.join(args.mask_dir, f"frame_{t:06d}_id_{oid}.png")
            if not os.path.exists(src):
                continue
            new_oid = live.get(oid, oid)
            dst = os.path.join(target, f"frame_{t:06d}_id_{new_oid}.png")
            shutil.copy2(src, dst)
            if new_oid != oid:
                n_relabel += 1

    if args.inplace:
        backup = args.mask_dir.rstrip("/") + "_orig"
        if os.path.exists(backup):
            shutil.rmtree(backup)
        os.rename(args.mask_dir, backup)
        os.rename(tmp_dir, args.mask_dir)
        print(f"Replaced in place; original backed up at {backup}")

    # Continuity after the fix (recomputed with the relabeled centroids)
    cent2 = {}
    for t in frames:
        for oid in ids:
            c = cent.get((t, oid))
            cent2[(t, live.get(oid, oid))] = c
    stats2 = {}
    for new_oid in ids:
        steps = []
        prev = None
        for t in frames:
            c = cent2.get((t, new_oid))
            if c is None:
                continue
            if prev is not None and t - prev[0] == 1:
                steps.append(float(np.linalg.norm(c - prev[1])))
            prev = (t, c)
        if steps:
            stats2[new_oid] = (max(steps), float(np.median(steps)))
    print("Continuity after fix (max_step, median_step)")
    for oid, s in sorted(stats2.items()):
        print(f"  ID{oid}: max={s[0]:.1f} med={s[1]:.2f}")
    print(f"\nDone: relabeled {n_relabel} files -> {target if not args.inplace else args.mask_dir}")


if __name__ == "__main__":
    main()
