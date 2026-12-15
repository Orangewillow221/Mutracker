"""Before/after comparison of "hiding tail points that fall inside the body" (standalone experiment script, not wired into the pipeline).

Left: the smoothed original points; right: when any of tail points 10-12 falls inside the body,
the whole tail (10-12) is hidden (the hidden positions are marked with gray hollow circles).

Usage:
    python scripts/make_tail_compare.py \
        --name 3_part01 --ids 2,5 \
        --ranges 1380:1420,1490:1510 \
        --out-dir outputs/3mouse/tail_compare
"""
from __future__ import annotations

import argparse
import glob
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np


def runs(flags):
    out, i = [], 0
    while i < len(flags):
        if not flags[i]:
            i += 1
            continue
        j = i
        while j < len(flags) and flags[j]:
            j += 1
        out.append((i, j))
        i = j
    return out


def filter_min_run(flags, k):
    out = [False] * len(flags)
    for a, b in runs(flags):
        if b - a >= k:
            for i in range(a, b):
                out[i] = True
    return out


def mask_path(mdir: Path, fr: int, i: int):
    for n in (f"id_{i}.png", f"id_{i:02d}.png"):
        p = mdir / f"frame_{fr:06d}_{n}"
        if p.is_file():
            return p
    return None


def thickness_flags(root: Path, mdir: Path, i: int, tau: float, min_run: int):
    """Return {frame: (bad_tail, [per-point flags], [thickness])}."""
    fs = sorted(glob.glob(str(root / f"id_{i:02d}" / "frameB_*_pred.txt")),
                key=lambda p: int(re.search(r"frameB_(\d+)", p).group(1)))
    recs = {}
    for p in fs:
        fr = int(re.search(r"frameB_(\d+)", p).group(1))
        mp = mask_path(mdir, fr, i)
        if mp is None:
            continue
        m = cv2.imread(str(mp), 0)
        if m is None:
            continue
        dt = cv2.distanceTransform((m > 0).astype(np.uint8), cv2.DIST_L2, 5)
        fg = dt[dt > 0]
        body = float(np.percentile(fg, 90)) if fg.size else 1.0
        P = np.loadtxt(p)
        if P.ndim != 2 or P.shape[0] < 12:
            continue
        h, w = m.shape
        xi = np.clip(P[:, 0].round().astype(int), 0, w - 1)
        yi = np.clip(P[:, 1].round().astype(int), 0, h - 1)
        t = dt[yi, xi].astype(np.float64) / max(body, 1e-3)
        recs[fr] = t
    frames = sorted(recs)
    per_k = {}
    for k in (9, 10, 11):
        fl = [bool(np.isfinite(recs[f][k]) and recs[f][k] > tau) for f in frames]
        per_k[k] = dict(zip(frames, filter_min_run(fl, min_run)))
    bad = {f: any(per_k[k][f] for k in (9, 10, 11)) for f in frames}
    return recs, bad


def draw_panel(img, P, i, masks, bad, hide, label, labels=True):
    out = img.copy()
    # Mask contour of the target ID
    mp = masks.get(i)
    if mp is not None:
        cs, _ = cv2.findContours((mp > 0).astype(np.uint8), cv2.RETR_EXTERNAL,
                                 cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, cs, -1, (255, 0, 0), 3)
    # Other IDs' points, small yellow dots
    for j, Pj in masks["_pts"].items():
        if j == i:
            continue
        for k in range(len(Pj)):
            cv2.circle(out, (int(Pj[k, 0]), int(Pj[k, 1])), 4, (0, 220, 255), -1)
    # Points of the target ID
    for k in range(len(P)):
        x, y = int(round(P[k, 0])), int(round(P[k, 1]))
        is_tail = k in (9, 10, 11)
        if hide and is_tail:
            # Gray hollow circle: marks this point as hidden
            cv2.circle(out, (x, y), 12, (160, 160, 160), 2)
            cv2.line(out, (x - 7, y - 7), (x + 7, y + 7), (160, 160, 160), 2)
            cv2.line(out, (x - 7, y + 7), (x + 7, y - 7), (160, 160, 160), 2)
            continue
        col = (0, 0, 255) if is_tail else (0, 255, 0)
        cv2.circle(out, (x, y), 10 if is_tail else 7, col, -1)
        if labels:
            cv2.putText(out, str(k + 1), (x + 8, y - 8), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (0, 255, 255), 2)
    cv2.rectangle(out, (0, 0), (out.shape[1], 38), (0, 0, 0), -1)
    cv2.putText(out, label, (8, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    if hide:
        cv2.putText(out, "gray x = hidden tail 10-12", (8, out.shape[0] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--ids", default="2,5")
    ap.add_argument("--ranges", required=True, help="e.g. 1380:1420,1490:1510")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--tau-thick", type=float, default=0.45)
    ap.add_argument("--min-run", type=int, default=2)
    ap.add_argument("--zoom-margin", type=int, default=80, help="Pixels the crop box extends beyond the mask")
    ap.add_argument("--height", type=int, default=720, help="Unified height of comparison images/videos")
    ap.add_argument("--fps", type=float, default=10.0)
    ap.add_argument("--repeat", type=int, default=2, help="How many times each frame is repeated, for easier viewing")
    a = ap.parse_args()

    repo = Path(__file__).resolve().parents[1]
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    root = repo / "outputs/3mouse/match_eloftr_full_sparse" / f"{a.name}_smooth"
    mdir = repo / "outputs/3mouse/segmentation" / a.name / "masks_swapfix"
    fdir = repo / "workspace/3mouse/data" / a.name / "frames"

    ids = [int(x) for x in a.ids.split(",") if x.strip()]
    ranges = []
    for part in a.ranges.split(","):
        s, e = part.split(":")
        ranges.append((int(s), int(e)))

    for i in ids:
        recs, bad = thickness_flags(root, mdir, i, a.tau_thick, a.min_run)
        all_ids = sorted(int(Path(p).name[3:]) for p in root.glob("id_*"))
        for rng_i, (s, e) in enumerate(ranges):
            frames = [f for f in sorted(recs) if s <= f <= e]
            if not frames:
                continue
            # Use a fixed crop box for the whole segment, so the view does not jitter as the mouse moves
            xs, ys = [], []
            for fr in frames:
                mp = mask_path(mdir, fr, i)
                if mp is None:
                    continue
                m = cv2.imread(str(mp), 0)
                if m is None:
                    continue
                yy, xx = np.nonzero(m > 0)
                if len(xx):
                    xs += [int(xx.min()), int(xx.max())]
                    ys += [int(yy.min()), int(yy.max())]
            if not xs:
                continue
            ref_img = cv2.imread(str(fdir / f"{frames[0] + 1:05d}.png"))
            if ref_img is None:
                continue
            H, W = ref_img.shape[:2]
            x0 = max(0, min(xs) - a.zoom_margin)
            x1 = min(W, max(xs) + a.zoom_margin)
            y0 = max(0, min(ys) - a.zoom_margin)
            y1 = min(H, max(ys) + a.zoom_margin)

            def load_crop(fr):
                img = cv2.imread(str(fdir / f"{fr + 1:05d}.png"))
                mp = mask_path(mdir, fr, i)
                m = cv2.imread(str(mp), 0) if mp else None
                if img is None or m is None:
                    return None
                pts = {}
                for j in all_ids:
                    p = root / f"id_{j:02d}" / f"frameB_{fr:06d}_id_{j:02d}_pred.txt"
                    if p.is_file():
                        Pj = np.loadtxt(p)
                        if Pj.ndim == 2 and Pj.shape[0] >= 12:
                            pts[j] = Pj - np.array([x0, y0])
                if i not in pts:
                    return None
                return img[y0:y1, x0:x1], m[y0:y1, x0:x1], pts

            tmp = Path(tempfile.mkdtemp(prefix="tailcmp_"))
            idx = 0
            for fr in frames:
                got = load_crop(fr)
                if got is None:
                    continue
                crop, mc, pts = got
                masks = {i: mc, "_pts": pts}
                P = pts[i]
                b = bad.get(fr, False)
                left = draw_panel(crop, P, i, masks, b, False, f"f{fr}  original")
                right = draw_panel(crop, P, i, masks, b, b,
                                   f"f{fr}  filtered" + ("" if b else "  (no change)"))
                both = np.hstack([left, np.full((left.shape[0], 4, 3), 255, np.uint8), right])
                sc = a.height / both.shape[0]
                both = cv2.resize(both, None, fx=sc, fy=sc,
                                  interpolation=cv2.INTER_AREA if sc < 1 else cv2.INTER_CUBIC)
                # libx264 + yuv420p requires even width and height
                if both.shape[1] % 2:
                    both = both[:, :-1]
                if both.shape[0] % 2:
                    both = both[:-1, :]
                for _ in range(a.repeat):
                    cv2.imwrite(str(tmp / f"f{idx:05d}.png"), both)
                    idx += 1
            out_mp4 = out_dir / f"{a.name}_id{i}_{s}-{e}_zoom_compare.mp4"
            cmd = ["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(a.fps),
                   "-i", str(tmp / "f%05d.png"), "-c:v", "libx264", "-pix_fmt", "yuv420p",
                   "-crf", "20", str(out_mp4)]
            subprocess.run(cmd, check=True)
            shutil.rmtree(tmp, ignore_errors=True)
            print(f"[compare] {out_mp4}")

            # Keyframe comparison images
            for fr in frames:
                if not bad.get(fr, False):
                    continue
                got = load_crop(fr)
                if got is None:
                    continue
                crop, mc, pts = got
                masks = {i: mc, "_pts": pts}
                P = pts[i]
                left = draw_panel(crop, P, i, masks, True, False, f"f{fr}  original")
                right = draw_panel(crop, P, i, masks, True, True, f"f{fr}  filtered")
                both = np.hstack([left, np.full((left.shape[0], 4, 3), 255, np.uint8), right])
                sc = a.height / both.shape[0]
                png = out_dir / f"{a.name}_id{i}_f{fr}_zoom_compare.png"
                cv2.imwrite(str(png), cv2.resize(both, None, fx=sc, fy=sc,
                                                 interpolation=cv2.INTER_AREA if sc < 1 else cv2.INTER_CUBIC))
                print(f"[compare] {png}")


if __name__ == "__main__":
    main()
