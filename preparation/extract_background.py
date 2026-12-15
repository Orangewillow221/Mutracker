#!/usr/bin/env python3
"""Extract one clean background image from a set of training videos sharing the same background.

Rules (no extra image processing is done):
1. Dilate the union mask by mask_dilate pixels (default 20) to exclude the targets and their edges.
2. Scan in video/frame order; each pixel takes its original value the first time it is "not covered by any target mask".
3. Pixels still unobserved after all frames are inpainted from neighboring filled pixels (cv2.INPAINT_TELEA).

Usage (repeat --source to pool several videos with the same background):
  python extract_background.py \
    --source seq1_frames seq1_masks \
    --source seq2_frames seq2_masks \
    --output material/background/background.jpg
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare_multimouse_from_sam3 import (  # noqa: E402
    _extract_number,
    build_mask_index,
    list_frames,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument(
        "--source",
        nargs=2,
        action="append",
        metavar=("FRAMES_DIR", "MASKS_DIR"),
        required=True,
        help="Frame directory and mask directory of one same-background video; repeat to pool several videos.",
    )
    p.add_argument("--output", type=str, required=True, help="Output background image path (jpg/png).")
    p.add_argument("--mask_regex", type=str,
                   default=r"(?P<frame>\d+).*?(?:id|obj)[_\-]?(?P<id>\d+)")
    p.add_argument("--mask_dilate", type=int, default=20,
                   help="Dilation in pixels applied to the union mask (default 20).")
    p.add_argument("--max_frames", type=int, default=300,
                   help="Upper bound on frames sampled evenly per video; 0 means use all frames.")
    p.add_argument("--seed", type=int, default=12345)
    p.add_argument("--inpaint_radius", type=int, default=8,
                   help="Inpaint neighborhood radius (pixels) for never-exposed pixels.")
    p.add_argument("--mask_threshold", type=int, default=127)
    return p.parse_args()


def align_frames(frames_dir: Path, masks_dir: Path, mask_regex: str
                 ) -> Tuple[List[Path], Dict[int, Dict[int, Path]], int]:
    """Return (frame path list, {mask_frame_idx: {id: path}}, mask_idx -> frame offset)."""
    frames = list_frames(frames_dir)
    if not frames:
        raise RuntimeError(f"frames directory is empty: {frames_dir}")
    mask_index = build_mask_index(masks_dir, mask_regex)
    if not mask_index:
        raise RuntimeError(f"no masks parsed from mask directory: {masks_dir}")
    frame_numbers = [_extract_number(p.stem) for p in frames]
    min_frame_num = min(n for n in frame_numbers if n >= 0)
    min_mask_idx = min(mask_index.keys())
    offset = min_frame_num if min_mask_idx == 0 and min_frame_num != 0 else 0
    return frames, mask_index, offset


def uniform_sample(items: List, max_n: int, seed: int) -> List:
    if max_n and len(items) > max_n:
        idx = np.unique(np.linspace(0, len(items) - 1, max_n).round().astype(int))
        return [items[i] for i in idx]
    return items


def main() -> None:
    args = parse_args()
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # 1) Build the scan jobs in video order (frame_path, {id: mask_path}), preserving temporal order
    jobs: List[Tuple[Path, Dict[int, Path]]] = []
    frame_h = frame_w = None
    for vi, (fdir, mdir) in enumerate(args.source):
        frames, mask_index, offset = align_frames(Path(fdir), Path(mdir), args.mask_regex)
        frames = uniform_sample(frames, args.max_frames, args.seed + vi)
        n_used = 0
        for fp in frames:
            n = _extract_number(fp.stem)
            if n < 0:
                continue
            id_masks = mask_index.get(n - offset)
            if id_masks:
                jobs.append((fp, id_masks))
                n_used += 1
        probe = cv2.imread(str(frames[0]))
        frame_h, frame_w = probe.shape[:2]
        print(f"[bg] video{vi}: {fdir} using {n_used} frames", flush=True)
    print(f"[bg] total frames to scan = {len(jobs)}, size {frame_h}x{frame_w}", flush=True)
    if not jobs:
        raise RuntimeError("no usable aligned frames/masks.")

    # 2) Dilation kernel (20px -> 41x41 ellipse)
    kernel = None
    if args.mask_dilate > 0:
        k = args.mask_dilate * 2 + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))

    # 3) Frame-by-frame scan: each pixel takes its original value the first time it is visible
    bg = np.zeros((frame_h, frame_w, 3), dtype=np.float32)
    filled = np.zeros((frame_h, frame_w), dtype=bool)

    for fi, (frame_path, id_masks) in enumerate(jobs):
        union = None
        for mp in id_masks.values():
            m = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE)
            if m is None or m.shape[:2] != (frame_h, frame_w):
                continue
            m = (m > args.mask_threshold).astype(np.uint8)
            union = m if union is None else np.maximum(union, m)
        if union is None:
            continue
        if kernel is not None:
            union = cv2.dilate(union, kernel)

        visible = (union == 0) & (~filled)
        if visible.any():
            img = cv2.imread(str(frame_path), cv2.IMREAD_COLOR)
            if img is None or img.shape[:2] != (frame_h, frame_w):
                continue
            bg[visible] = img[visible].astype(np.float32)
            filled |= visible

        if (fi + 1) % 100 == 0 or filled.all():
            print(f"[bg] scanned {fi+1}/{len(jobs)} frames, filled "
                  f"{100.0*filled.mean():.2f}%", flush=True)
        if filled.all():
            print(f"[bg] all pixels filled after frame {fi+1}; stopping early", flush=True)
            break

    # 4) Pixels always occluded -> inpaint from neighboring filled pixels (TELEA, interpolating inward from the hole boundary)
    bad = (~filled).astype(np.uint8) * 255
    n_bad = int((bad > 0).sum())
    if n_bad:
        pct = 100.0 * n_bad / (frame_h * frame_w)
        print(f"[bg] never-exposed pixels {n_bad} ({pct:.3f}%), "
              f"filling by inpainting from neighbors (radius={args.inpaint_radius})", flush=True)
        bg_u8 = bg.astype(np.uint8)
        bg_u8 = cv2.inpaint(bg_u8, bad, inpaintRadius=args.inpaint_radius,
                            flags=cv2.INPAINT_TELEA)
        bg = bg_u8
    else:
        bg = bg.astype(np.uint8)
        print("[bg] every pixel was exposed in some frame; no filling needed", flush=True)

    cv2.imwrite(str(out_path), bg, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    print(f"[bg] wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
