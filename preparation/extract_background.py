#!/usr/bin/env python3
"""从一组同背景训练视频中提取一张纯净背景图。

规则（不做任何额外图像处理）：
1. union mask 膨胀 mask_dilate 像素（默认 20），排除目标及其边缘。
2. 按视频/帧顺序扫描，每个像素取它第一次"未被任何目标 mask 覆盖"时的原始像素值。
3. 全部帧扫完仍未被观测到的像素，用邻近已填充像素做 inpaint（cv2.INPAINT_TELEA）。

用法（可重复 --source 以池化多个同背景视频）：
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
        help="一组同背景视频的帧目录与 mask 目录，可重复指定以池化多个视频。",
    )
    p.add_argument("--output", type=str, required=True, help="输出背景图路径（jpg/png）。")
    p.add_argument("--mask_regex", type=str,
                   default=r"(?P<frame>\d+).*?(?:id|obj)[_\-]?(?P<id>\d+)")
    p.add_argument("--mask_dilate", type=int, default=20,
                   help="union mask 外扩像素数（默认 20）。")
    p.add_argument("--max_frames", type=int, default=300,
                   help="每个视频均匀抽帧上限；0 表示使用全部帧。")
    p.add_argument("--seed", type=int, default=12345)
    p.add_argument("--inpaint_radius", type=int, default=8,
                   help="从未暴露像素的 inpaint 邻域半径（像素）。")
    p.add_argument("--mask_threshold", type=int, default=127)
    return p.parse_args()


def align_frames(frames_dir: Path, masks_dir: Path, mask_regex: str
                 ) -> Tuple[List[Path], Dict[int, Dict[int, Path]], int]:
    """返回 (帧路径列表, {mask_frame_idx: {id: path}}, mask_idx->帧偏移)。"""
    frames = list_frames(frames_dir)
    if not frames:
        raise RuntimeError(f"帧目录为空: {frames_dir}")
    mask_index = build_mask_index(masks_dir, mask_regex)
    if not mask_index:
        raise RuntimeError(f"mask 目录未解析到 mask: {masks_dir}")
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

    # 1) 按视频顺序构建扫描任务 (frame_path, {id: mask_path})，保留时间顺序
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
        print(f"[bg] video{vi}: {fdir} 选用 {n_used} 帧", flush=True)
    print(f"[bg] 扫描总帧数 = {len(jobs)}，尺寸 {frame_h}x{frame_w}", flush=True)
    if not jobs:
        raise RuntimeError("没有可用的对齐帧/mask。")

    # 2) 膨胀核（20px -> 41x41 椭圆）
    kernel = None
    if args.mask_dilate > 0:
        k = args.mask_dilate * 2 + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))

    # 3) 逐帧扫描：每个像素取第一次可见时的原始值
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
            print(f"[bg] 扫描 {fi+1}/{len(jobs)} 帧，已填充 "
                  f"{100.0*filled.mean():.2f}%", flush=True)
        if filled.all():
            print(f"[bg] 第 {fi+1} 帧后全部像素已填充，提前结束", flush=True)
            break

    # 4) 始终被遮挡的像素 -> 用邻近已填充像素 inpaint（TELEA，从空洞边界向内插值）
    bad = (~filled).astype(np.uint8) * 255
    n_bad = int((bad > 0).sum())
    if n_bad:
        pct = 100.0 * n_bad / (frame_h * frame_w)
        print(f"[bg] 从未暴露像素 {n_bad} ({pct:.3f}%)，"
              f"用邻近像素 inpaint 填充 (radius={args.inpaint_radius})", flush=True)
        bg_u8 = bg.astype(np.uint8)
        bg_u8 = cv2.inpaint(bg_u8, bad, inpaintRadius=args.inpaint_radius,
                            flags=cv2.INPAINT_TELEA)
        bg = bg_u8
    else:
        bg = bg.astype(np.uint8)
        print("[bg] 全部像素均在某帧暴露，无需填充", flush=True)

    cv2.imwrite(str(out_path), bg, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    print(f"[bg] 已写出 {out_path}", flush=True)


if __name__ == "__main__":
    main()
