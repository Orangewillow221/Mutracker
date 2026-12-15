#!/usr/bin/env python3
"""Unified visualization + analysis: same code for fish/worms, all paths parameterized.

Usage:
  python3 visualize_tracking.py <frames_dir> <masks_dir> \
      --out <out_dir> --log <track.log> [--log <fix_swap.log>] [--fps 30] [--name 7fish]

Outputs:
  area_trajectory.png   per-ID area curves + vertical lines for intervention events
  max_iou.png           per-frame max pairwise IoU + COLLAPSE=0.85
  centroid_map.png      centroid spatial trajectories
  presence_timeline.png mask presence timeline
  step_trajectory.png   per-ID per-frame step (detects large jumps / ID swap traces)
  overlay_frames/       per-frame overlay PNGs
  overlay.mp4           overlay video
Frame images are matched to masks (frame_XXXXXX) by "the real frame number in the file
name", which works with both fish naming (starting at 00000.jpg) and worm naming
(starting at 000001.jpg).
"""
import argparse
import os
import re

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

MASK_PAT = re.compile(r"frame_(\d{6})_id_(\d+)\.png$")
NUM_PAT = re.compile(r"(\d+)")

# BGR (cv2) / RGB (matplotlib) variants, up to 10 IDs supported
COLORS_BGR = {
    1: (0, 0, 255), 2: (0, 255, 0), 3: (255, 0, 0), 4: (0, 255, 255),
    5: (255, 0, 255), 6: (255, 255, 0), 7: (128, 0, 255),
    8: (0, 128, 255), 9: (255, 128, 0), 10: (128, 255, 0),
}
COLORS_RGB = {k: (b / 255, g / 255, r / 255) for k, (b, g, r) in COLORS_BGR.items()}


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("frames_dir")
    ap.add_argument("masks_dir")
    ap.add_argument("--out", required=True)
    ap.add_argument("--log", action="append", default=[],
                    help="Tracking logs, may be given multiple times; parses RECOVER/ANOMALY/EARLY frames")
    ap.add_argument("--fps", type=float, default=15.0)
    ap.add_argument("--name", default="tracking")
    return ap.parse_args()


def discover(masks_dir, frames_dir):
    ids, mask_frames, files = set(), set(), {}
    for fn in os.listdir(masks_dir):
        m = MASK_PAT.match(fn)
        if m:
            fr, oid = int(m.group(1)), int(m.group(2))
            files[(fr, oid)] = fn
            mask_frames.add(fr)
            ids.add(oid)
    ids, mask_frames = sorted(ids), sorted(mask_frames)
    # Frame images: number in the file name -> path
    frame_map = {}
    for fn in os.listdir(frames_dir):
        if fn.lower().endswith((".jpg", ".png")):
            mm = NUM_PAT.findall(os.path.splitext(fn)[0])
            if mm:
                frame_map[int(mm[-1])] = os.path.join(frames_dir, fn)
    return ids, mask_frames, files, frame_map


def parse_events(log_paths):
    """Return {'RECOVER':[...], 'ANOMALY':[...], 'EARLY':[...]} lists of frame numbers."""
    ev = {"RECOVER": [], "ANOMALY": [], "EARLY": []}
    pat = re.compile(r"\b(RECOVER|ANOMALY|EARLY)\s+frame\s+(\d+)")
    for lp in log_paths:
        if not lp or not os.path.exists(lp):
            continue
        with open(lp, errors="ignore") as f:
            for line in f:
                m = pat.search(line)
                if m:
                    ev[m.group(1)].append(int(m.group(2)))
    return ev


def main():
    args = parse_args()
    os.makedirs(args.out, exist_ok=True)
    os.makedirs(os.path.join(args.out, "overlay_frames"), exist_ok=True)

    ids, frames, files, frame_map = discover(args.masks_dir, args.frames_dir)
    n = len(frames)
    print(f"IDs={ids} mask frames={n} frame images={len(frame_map)}")
    events = parse_events(args.log)
    n_rec = len(set(events["RECOVER"]))
    print(f"Intervention events: RECOVER={len(events['RECOVER'])} ANOMALY={len(events['ANOMALY'])} "
          f"EARLY={len(events['EARLY'])}")

    # ---------- Read centroid/area/presence ----------
    areas = {i: np.zeros(n) for i in ids}
    cxs = {i: np.full(n, np.nan) for i in ids}
    cys = {i: np.full(n, np.nan) for i in ids}
    present = {i: np.zeros(n, dtype=bool) for i in ids}
    for k, fr in enumerate(frames):
        for oid in ids:
            fn = files.get((fr, oid))
            if fn is None:
                continue
            m = cv2.imread(os.path.join(args.masks_dir, fn), cv2.IMREAD_GRAYSCALE)
            if m is None:
                continue
            b = m > 127
            a = int(b.sum())
            areas[oid][k] = a
            if a > 0:
                ys, xs = np.where(b)
                cxs[oid][k], cys[oid][k] = float(xs.mean()), float(ys.mean())
                present[oid][k] = True
        if (k + 1) % 500 == 0:
            print(f"  stats {k + 1}/{n}", flush=True)

    # ---------- Per-frame max pairwise IoU ----------
    max_iou = np.zeros(n)
    for k, fr in enumerate(frames):
        masks_b, best = [], 0.0
        for oid in ids:
            fn = files.get((fr, oid))
            if fn is None:
                masks_b.append(None)
                continue
            m = cv2.imread(os.path.join(args.masks_dir, fn), cv2.IMREAD_GRAYSCALE)
            masks_b.append(None if m is None else m > 127)
        for a_i in range(len(ids)):
            if masks_b[a_i] is None:
                continue
            for b_i in range(a_i + 1, len(ids)):
                if masks_b[b_i] is None:
                    continue
                inter = np.logical_and(masks_b[a_i], masks_b[b_i]).sum()
                uni = np.logical_or(masks_b[a_i], masks_b[b_i]).sum()
                if uni > 0:
                    best = max(best, inter / uni)
        max_iou[k] = best
        if (k + 1) % 500 == 0:
            print(f"  IoU {k + 1}/{n}", flush=True)

    # ---------- Per-ID step ----------
    steps = {}
    for oid in ids:
        s = np.full(n, np.nan)
        for k in range(1, n):
            if present[oid][k] and present[oid][k - 1] and frames[k] - frames[k - 1] == 1:
                s[k] = np.hypot(cxs[oid][k] - cxs[oid][k - 1],
                                cys[oid][k] - cys[oid][k - 1])
        steps[oid] = s

    ev_colors = {"RECOVER": "red", "ANOMALY": "purple", "EARLY": "orange"}

    # ---------- Plot 1: area ----------
    fig, ax = plt.subplots(figsize=(14, 5))
    for oid in ids:
        ax.plot(frames, areas[oid], label=f"ID{oid}", color=COLORS_RGB[oid],
                alpha=0.85, linewidth=0.8)
    for kind, col in ev_colors.items():
        for fr in events[kind]:
            ax.axvline(fr, color=col, alpha=0.25, linewidth=0.5)
    ax.set_xlabel("Frame"); ax.set_ylabel("Mask area (px)")
    ax.set_title(f"{args.name} unified: per-ID area (red=RECOVER purple=ANOMALY orange=EARLY)")
    ax.legend(ncol=min(len(ids), 8), fontsize=8)
    ax.set_xlim(frames[0], frames[-1])
    fig.tight_layout(); fig.savefig(os.path.join(args.out, "area_trajectory.png"), dpi=150)
    plt.close(fig)

    # ---------- Plot 2: max IoU ----------
    fig, ax = plt.subplots(figsize=(14, 4))
    ax.plot(frames, max_iou, color="darkred", linewidth=0.8)
    ax.axhline(0.85, color="orange", linestyle="--", linewidth=0.8, label="COLLAPSE=0.85")
    for kind, col in ev_colors.items():
        for fr in events[kind]:
            ax.axvline(fr, color=col, alpha=0.25, linewidth=0.5)
    ax.set_xlabel("Frame"); ax.set_ylabel("Max pairwise IoU")
    ax.set_title(f"{args.name} unified: max pairwise IoU")
    ax.legend(); ax.set_xlim(frames[0], frames[-1]); ax.set_ylim(0, 1)
    fig.tight_layout(); fig.savefig(os.path.join(args.out, "max_iou.png"), dpi=150)
    plt.close(fig)

    # ---------- Plot 3: centroid trajectories ----------
    fig, ax = plt.subplots(figsize=(10, 6))
    for oid in ids:
        ax.plot(cxs[oid], cys[oid], label=f"ID{oid}", color=COLORS_RGB[oid],
                alpha=0.7, linewidth=0.6)
        ok = ~np.isnan(cxs[oid])
        if ok.any():
            fi = np.argmax(ok)
            ax.scatter(cxs[oid][fi], cys[oid][fi], color=COLORS_RGB[oid], s=30,
                       zorder=5, marker="o")
    ax.set_xlabel("X"); ax.set_ylabel("Y")
    ax.set_title(f"{args.name} unified: centroid trajectories (start=dot)")
    ax.invert_yaxis(); ax.legend(ncol=min(len(ids), 8), fontsize=8)
    ax.set_aspect("equal", adjustable="datalim")
    fig.tight_layout(); fig.savefig(os.path.join(args.out, "centroid_map.png"), dpi=150)
    plt.close(fig)

    # ---------- Plot 4: presence timeline ----------
    fig, ax = plt.subplots(figsize=(14, 3))
    for i, oid in enumerate(ids):
        ax.fill_between(frames, i, i + 0.8, where=present[oid],
                        color=COLORS_RGB[oid], alpha=0.7)
    ax.set_yticks(np.arange(len(ids)) + 0.4)
    ax.set_yticklabels([f"ID{i}" for i in ids])
    ax.set_xlabel("Frame"); ax.set_title(f"{args.name} unified: mask presence timeline")
    ax.set_xlim(frames[0], frames[-1])
    for fr in set(events["RECOVER"]):
        ax.axvline(fr, color="red", alpha=0.4, linewidth=0.5)
    fig.tight_layout(); fig.savefig(os.path.join(args.out, "presence_timeline.png"), dpi=150)
    plt.close(fig)

    # ---------- Plot 5: step ----------
    fig, ax = plt.subplots(figsize=(14, 4))
    for oid in ids:
        ax.plot(frames, steps[oid], label=f"ID{oid}", color=COLORS_RGB[oid],
                alpha=0.8, linewidth=0.6)
    allmed = np.nanmedian(np.concatenate([steps[o][~np.isnan(steps[o])] for o in ids]))
    ax.axhline(5 * allmed, color="k", linestyle="--", linewidth=0.7,
               label=f"5x median step ({5*allmed:.0f}px)")
    for fr in set(events["RECOVER"]):
        ax.axvline(fr, color="red", alpha=0.25, linewidth=0.5)
    ax.set_xlabel("Frame"); ax.set_ylabel("Centroid step (px/frame)")
    ax.set_title(f"{args.name} unified: per-ID centroid step (spikes => swap/drift)")
    ax.legend(ncol=min(len(ids), 8), fontsize=8)
    ax.set_xlim(frames[0], frames[-1])
    fig.tight_layout(); fig.savefig(os.path.join(args.out, "step_trajectory.png"), dpi=150)
    plt.close(fig)

    # ---------- Overlay video + per-frame PNG (frame images matched by real frame number) ----------
    matched = [fr for fr in frames if fr in frame_map]
    sample = cv2.imread(frame_map[matched[0]])
    h, w = sample.shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    vw = cv2.VideoWriter(os.path.join(args.out, "overlay.mp4"), fourcc, args.fps, (w, h))
    print(f"Rendering overlays for {len(matched)} frames {w}x{h} (fps={args.fps})...")
    for k, fr in enumerate(matched):
        img = cv2.imread(frame_map[fr])
        ov = img.copy()
        for oid in ids:
            fn = files.get((fr, oid))
            if fn is None:
                continue
            m = cv2.imread(os.path.join(args.masks_dir, fn), cv2.IMREAD_GRAYSCALE)
            if m is None:
                continue
            b = m > 127
            colored = np.zeros_like(img)
            colored[b] = COLORS_BGR[oid]
            ov = cv2.addWeighted(ov, 1.0, colored, 0.4, 0)
            cnts, _ = cv2.findContours(b.astype(np.uint8), cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(ov, cnts, -1, COLORS_BGR[oid], 1)
            if b.sum() > 0:
                ys, xs = np.where(b)
                cv2.putText(ov, str(oid), (int(xs.mean()) - 8, int(ys.mean()) - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        tag = ""
        if fr in set(events["RECOVER"]):
            tag = " RECOVER"
        elif fr in set(events["ANOMALY"]):
            tag = " ANOM"
        elif fr in set(events["EARLY"]):
            tag = " EARLY"
        cv2.putText(ov, f"f{fr}{tag}", (10, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255) if tag else (255, 255, 0), 2)
        vw.write(ov)
        cv2.imwrite(os.path.join(args.out, "overlay_frames", f"overlay_{fr:06d}.png"), ov)
        if (k + 1) % 300 == 0:
            print(f"  overlay {k + 1}/{len(matched)}", flush=True)
    vw.release()

    # ---------- Summary ----------
    print("\n" + "=" * 78)
    print(f"{args.name} unified summary  masks={os.path.basename(args.masks_dir)}")
    print("=" * 78)
    print(f"frames={n} IDs={ids} RECOVER(unique)={n_rec}")
    print(f"{'ID':>3} {'present':>7} {'area_mean':>9} {'area_std':>8} {'area_min':>8} "
          f"{'area_max':>8} {'step_med':>8} {'step_max':>8} {'miss':>5}")
    for oid in ids:
        v = areas[oid][present[oid]]
        sv = steps[oid][~np.isnan(steps[oid])]
        n_p = int(present[oid].sum())
        print(f"{oid:>3} {n_p:>7} {v.mean():>9.0f} {v.std():>8.0f} {v.min():>8.0f} "
              f"{v.max():>8.0} {np.median(sv):>8.2f} {sv.max():>8.1f} {n - n_p:>5}")
    print(f"\nMaxIoU: mean={max_iou.mean():.4f} max={max_iou.max():.4f} "
          f"frames>=0.85={int((max_iou >= 0.85).sum())}")
    print(f"Output: {args.out}")


if __name__ == "__main__":
    main()
