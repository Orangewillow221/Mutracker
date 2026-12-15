#!/usr/bin/env python3
"""Pick the best seeding frame for "mid-frame seeding".

Scoring (based on an existing full-video mask set, e.g. fused or frame0fix output):
  - the smaller the max IoU across all ID pairs the better (primary: 6 worms fully separated);
  - all IDs are present and their areas are healthy (no tiny/collapsed ones);
  - the larger the pairwise centroid distances the better (secondary sort, tie-break).

Output:
  1. ranking JSON / CSV;
  2. a montage JPG of the top-K frames (6 colored contours + ID centroids + frame/maxIoU labels).

Usage:
  python midseed_pick_frame.py \
    --frames-dir /path/to/seq1/frames \
    --masks-dir  /path/to/seq1/sam3_masks \
    --out-prefix /path/to/seedpick/seq1 \
    [--ids 1,2,3,4,5,6] [--stride 5] [--top-k 12] \
    [--fmin 0] [--fmax 619] [--mask-tag fused]
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

ID_COLORS_BGR = {
    1: (0, 0, 255),     # red
    2: (0, 200, 0),     # green
    3: (255, 0, 0),     # blue
    4: (0, 255, 255),   # yellow
    5: (255, 0, 255),   # magenta
    6: (255, 160, 0),   # cyan/orange
}


def centroid(m: np.ndarray):
    ys, xs = np.nonzero(m)
    if len(xs) == 0:
        return None
    return float(xs.mean()), float(ys.mean())


def iou(a: np.ndarray | None, b: np.ndarray | None) -> float:
    if a is None or b is None:
        return 1.0  # treat missing as worst, so collapsed frames are not picked
    inter = float(np.logical_and(a, b).sum())
    if inter == 0.0:
        return 0.0
    return inter / float(np.logical_or(a, b).sum())


def load_mask(masks_dir: Path, f: int, oid: int):
    p = masks_dir / f"frame_{f:06d}_id_{oid}.png"
    if not p.exists():
        return None
    m = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
    return (m > 127)


def render(frames_dir: Path, f: int, masks: dict, info: dict) -> np.ndarray:
    fp = frames_dir / f"{f:06d}.png"
    img = cv2.imread(str(fp))
    if img is None:
        raise RuntimeError(f"cannot read {fp}")
    for oid, m in masks.items():
        if m is None:
            continue
        cnts, _ = cv2.findContours(m.astype(np.uint8),
                                   cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(img, cnts, -1, ID_COLORS_BGR.get(oid, (255, 255, 255)), 2)
        c = centroid(m)
        if c is not None:
            x, y = int(c[0]), int(c[1])
            cv2.putText(img, str(oid), (x + 6, y - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        ID_COLORS_BGR.get(oid, (255, 255, 255)), 2)
    cv2.rectangle(img, (0, 0), (img.shape[1], 30), (0, 0, 0), -1)
    cv2.putText(
        img,
        f"frame {f}  maxIoU={info['max_iou']:.3f}  minGap={info['min_gap']:.0f}px"
        f"  areas={info['min_area']}-{info['max_area']}",
        (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames-dir", required=True)
    ap.add_argument("--masks-dir", required=True)
    ap.add_argument("--out-prefix", required=True,
                    help="Output prefix: <prefix>_rank.json/.csv and <prefix>_topK.jpg")
    ap.add_argument("--ids", default="1,2,3,4,5,6")
    ap.add_argument("--stride", type=int, default=5, help="Scan step (frames)")
    ap.add_argument("--top-k", type=int, default=12)
    ap.add_argument("--fmin", type=int, default=0)
    ap.add_argument("--fmax", type=int, required=True)
    ap.add_argument("--min-area", type=int, default=200,
                    help="IDs smaller than this area are treated as unhealthy and ranked lower")
    args = ap.parse_args()

    frames_dir = Path(args.frames_dir)
    masks_dir = Path(args.masks_dir)
    ids = [int(x) for x in args.ids.split(",")]
    out_prefix = Path(args.out_prefix)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    for f in range(args.fmin, args.fmax + 1, args.stride):
        masks = {oid: load_mask(masks_dir, f, oid) for oid in ids}
        if any(m is None for m in masks.values()):
            continue
        areas = {oid: int(m.sum()) for oid, m in masks.items()}
        if any(a < args.min_area for a in areas.values()):
            healthy = False
        else:
            healthy = True
        max_iou = 0.0
        worst_pair = None
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                v = iou(masks[ids[i]], masks[ids[j]])
                if v > max_iou:
                    max_iou, worst_pair = v, (ids[i], ids[j])
        cs = {oid: centroid(m) for oid, m in masks.items()}
        gaps = []
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                a, b = cs[ids[i]], cs[ids[j]]
                if a and b:
                    gaps.append(float(np.hypot(a[0] - b[0], a[1] - b[1])))
        min_gap = min(gaps) if gaps else 0.0
        rows.append({
            "frame": f,
            "max_iou": round(max_iou, 4),
            "worst_pair": worst_pair,
            "min_gap": round(min_gap, 1),
            "min_area": min(areas.values()),
            "max_area": max(areas.values()),
            "healthy": healthy,
        })

    if not rows:
        raise SystemExit("no frames scanned (check masks-dir / fmin / fmax)")

    # Sort: healthy first -> ascending maxIoU -> descending centroid spacing
    rows.sort(key=lambda r: (not r["healthy"], r["max_iou"], -r["min_gap"]))
    top = rows[: args.top_k]

    with open(str(out_prefix) + "_rank.json", "w") as fp:
        json.dump({"frames_dir": str(frames_dir),
                   "masks_dir": str(masks_dir),
                   "stride": args.stride,
                   "n_scanned": len(rows),
                   "top": top}, fp, indent=2)
    with open(str(out_prefix) + "_rank.csv", "w", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=[
            "frame", "max_iou", "worst_pair", "min_gap",
            "min_area", "max_area", "healthy"])
        w.writeheader()
        for r in rows:
            w.writerow({**r, "worst_pair":
                        None if r["worst_pair"] is None else list(r["worst_pair"])})

    tiles = [render(frames_dir, r["frame"],
                    {oid: load_mask(masks_dir, r["frame"], oid) for oid in ids}, r)
             for r in top]
    # Pad to a uniform height, then lay out 3 tiles per row
    h = max(t.shape[0] for t in tiles)
    wmax = max(t.shape[1] for t in tiles)
    tiles = [cv2.copyMakeBorder(t, 0, h - t.shape[0], 0, wmax - t.shape[1],
                                cv2.BORDER_CONSTANT, value=(0, 0, 0)) for t in tiles]
    while len(tiles) % 3:
        tiles.append(np.zeros_like(tiles[0]))
    bands = [np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles), 3)]
    montage = np.vstack(bands)
    out_jpg = str(out_prefix) + f"_top{len(top)}.jpg"
    cv2.imwrite(out_jpg, montage)

    print(f"scanned {len(rows)} frames ({args.fmin}..{args.fmax}, stride {args.stride})")
    print("top frames (frame, maxIoU, minGap, healthy):")
    for r in top:
        print(f"  {r['frame']:4d}  IoU={r['max_iou']:.3f}  "
              f"gap={r['min_gap']:6.1f}  area={r['min_area']}-{r['max_area']}  "
              f"healthy={r['healthy']} pair={r['worst_pair']}")
    print(f"wrote {out_prefix}_rank.{{json,csv}}")
    print(f"wrote {out_jpg}")


if __name__ == "__main__":
    main()
