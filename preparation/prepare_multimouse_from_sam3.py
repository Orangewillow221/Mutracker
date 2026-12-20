#!/usr/bin/env python3
"""
Prepare multi-mouse SAM3 masks into per-ID ROI sequences for LoFTR pipelines.

Crop geometry is aligned with sam3/advanced_cropnew.py when using defaults:
  - square ROI: max(bbox_w, bbox_h) + 2 * pad, with pad default 50 (same role as expand_pixels=50)
  - no fixed output resize (resize=0): variable side length like 1mouse material crops; training
    (AugmentedObjectDataset) pastes native-resolution crops onto the background then resizes to 832.
    Pre-resizing exports to 832 here makes the mouse dominate the canvas vs 1mouse-style data.

Supported mask layouts under --masks_dir:
1) Flat files:   {frame}_id_{id}.png   or   frame_{frame}_obj_{id}.png
2) Nested dirs:  id_{id}/{frame}.png   or   obj_{id}/{frame}.png
"""

import argparse
import json
import math
import multiprocessing as mp
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

try:
    from src.utils.centroid_dot import draw_centroid_dot, _DEFAULT_RADIUS_PX as _DOT_RADIUS
except Exception:
    def draw_centroid_dot(img, mask, radius_px=3, is_rgb=False):
        if mask is None or img is None:
            return False
        if img.ndim == 2 or img.shape[2] == 1:
            raise ValueError("draw_centroid_dot requires a 3-channel color image")
        ys, xs = np.nonzero(mask > 0)
        if len(xs) == 0:
            return False
        cx, cy = int(round(xs.mean())), int(round(ys.mean()))
        if not (0 <= cy < img.shape[0] and 0 <= cx < img.shape[1]):
            return False
        # crop_img comes from cv2.imread(IMREAD_COLOR) -> BGR: (0,0,255) is true red.
        color = (255, 0, 0) if is_rgb else (0, 0, 255)
        cv2.circle(img, (cx, cy), max(1, int(radius_px)), color, -1, lineType=cv2.LINE_AA)
        return True
    _DOT_RADIUS = 3


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# Run parameters and per-id sequence numbers inside worker processes (only used by the --material_style=false single-process path)
_WORKER_OPTS: Dict = {}
_SEQ: Dict[int, int] = {}


@dataclass
class CropMeta:
    frame_idx: int
    src_image: str
    src_mask: str
    bbox_xyxy: List[int]
    mask_area: int
    valid: bool


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert SAM3 multi-mouse masks to per-ID ROI sequences."
    )
    parser.add_argument("--frames_dir", type=str, required=True, help="Directory of raw video frames.")
    parser.add_argument("--masks_dir", type=str, required=True, help="Directory of SAM3 masks.")
    parser.add_argument("--output_dir", type=str, required=True, help="Output directory.")
    parser.add_argument(
        "--frame_index_offset",
        type=int,
        default=None,
        help=(
            "Optional offset to align mask frame_idx with frame filenames. "
            "If your frames are named like 00007.jpg..01000.jpg but masks are frame_000000.., "
            "set this to 7 so mask frame 0 maps to image 7. "
            "If not set, the script will try to infer it automatically."
        ),
    )
    parser.add_argument(
        "--mask_regex",
        type=str,
        default=r"(?P<frame>\d+).*?(?:id|obj)[_\-]?(?P<id>\d+)",
        help="Regex for flat mask filenames. Must include named groups: frame, id.",
    )
    parser.add_argument(
        "--pad",
        type=int,
        default=50,
        help="Half-margin added to max(bbox side) for square crop (default 50 matches sam3/advanced_cropnew expand_pixels).",
    )
    parser.add_argument("--min_area", type=int, default=200, help="Minimum mask area to keep.")
    parser.add_argument("--min_frames_per_id", type=int, default=30, help="Minimum valid frames to export this id.")
    parser.add_argument(
        "--resize",
        type=int,
        default=0,
        help=(
            "Optional square target size for ROI outputs (e.g. 832). "
            "<=0 means no resize (same idea as 1mouse/advanced_cropnew variable crops). "
            "Training still uses target_size 832 via AugmentedObjectDataset."
        ),
    )
    parser.add_argument(
        "--keep_masked_only",
        action="store_true",
        help="If set, pixels outside mask are set to 0 in cropped image.",
    )
    parser.add_argument(
        "--material_style",
        action="store_true",
        help="Export as flat material style: 000001.jpg + 000001_mask.png in output_dir.",
    )
    parser.add_argument(
        "--square_crop",
        action="store_true",
        help="Use square crop (max(w,h)+2*pad) with white padding for image and black padding for mask.",
    )
    parser.add_argument(
        "--start_index",
        type=int,
        default=1,
        help="Start index for --material_style naming.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help=(
            "Number of frame-level parallel processes (default 1 = serial). Each frame decodes the full image only once, reused by several ids."
            "When >1, --material_style is required; output numbering is pre-assigned in frame order, so results are deterministic."
        ),
    )
    parser.add_argument(
        "--background_image",
        type=str,
        default=None,
        help="Optional background image copied to output_dir/background/background.jpg.",
    )
    parser.add_argument(
        "--only_ids",
        type=int,
        nargs="*",
        default=None,
        help="If set, only export these object IDs (e.g. --only_ids 2). Omit to export all IDs found in masks.",
    )
    parser.add_argument(
        "--suppress_other_ids",
        action="store_true",
        help=(
            "On the full-resolution frame, fill pixels covered by other instance masks (e.g. id1 when exporting id2) "
            "with a background color. Overlap with the current id is kept (other ∧ ¬current). Requires masks for "
            "those ids in --masks_dir."
        ),
    )
    parser.add_argument(
        "--suppress_fill",
        type=str,
        default="white",
        choices=["mean_union", "white", "black"],
        help=(
            "Fill for --suppress_other_ids: solid white/black, or mean BGR over pixels outside the union of all "
            "masks (mean_union). Default white matches training/val preference for covering the other mouse."
        ),
    )
    parser.add_argument(
        "--draw_centroid_dot",
        action="store_true",
        help="Draw a fixed solid red centroid dot on every exported ROI image (at the crop_mask centroid, default 3px radius)."
             "Must stay consistent with the training (ELOFTR_DRAW_CENTROID_DOT=1) and inference (--draw_centroid_dot) switches.",
    )
    parser.add_argument(
        "--centroid_dot_radius_px",
        type=int,
        default=_DOT_RADIUS,
        help="Centroid dot radius in px (default 3); train / val / inference must use the same value.",
    )
    parser.add_argument(
        "--centroid_dot_marker",
        default="circle",
        help="Centroid dot marker style (circle); only recorded into the summary.",
    )
    return parser.parse_args()


def _extract_number(text: str) -> int:
    nums = re.findall(r"\d+", text)
    if not nums:
        return -1
    return int(nums[-1])


def list_frames(frames_dir: Path) -> List[Path]:
    frames = [p for p in frames_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES]
    frames.sort(key=lambda p: _extract_number(p.stem))
    return frames


def _parse_mask_from_flat_name(mask_file: Path, regex: re.Pattern) -> Optional[Tuple[int, int]]:
    match = regex.search(mask_file.stem)
    if not match:
        return None
    frame_idx = int(match.group("frame"))
    obj_id = int(match.group("id"))
    return frame_idx, obj_id


def _parse_mask_from_nested_path(mask_file: Path, rel_path: Path) -> Optional[Tuple[int, int]]:
    # Expected nested example: id_2/000123.png or obj_2/frame_000123.png
    parent_name = rel_path.parent.name.lower()
    m = re.search(r"(?:id|obj)[_\-]?(\d+)", parent_name)
    if not m:
        return None
    obj_id = int(m.group(1))
    frame_idx = _extract_number(mask_file.stem)
    if frame_idx < 0:
        return None
    return frame_idx, obj_id


def build_mask_index(masks_dir: Path, mask_regex: str) -> Dict[int, Dict[int, Path]]:
    index: Dict[int, Dict[int, Path]] = {}
    pattern = re.compile(mask_regex)
    all_masks = sorted(masks_dir.rglob("*.png"))
    for mask_file in all_masks:
        rel = mask_file.relative_to(masks_dir)
        parsed = _parse_mask_from_flat_name(mask_file, pattern)
        if parsed is None:
            parsed = _parse_mask_from_nested_path(mask_file, rel)
        if parsed is None:
            continue
        frame_idx, obj_id = parsed
        index.setdefault(frame_idx, {})[obj_id] = mask_file
    return index


def find_bbox_from_mask(mask: np.ndarray, pad: int) -> Optional[List[int]]:
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return None
    x0 = max(int(xs.min()) - pad, 0)
    y0 = max(int(ys.min()) - pad, 0)
    x1 = min(int(xs.max()) + pad + 1, mask.shape[1])
    y1 = min(int(ys.max()) + pad + 1, mask.shape[0])
    return [x0, y0, x1, y1]


def crop_square_with_padding(
    img: np.ndarray,
    mask_bin: np.ndarray,
    bbox_xyxy: List[int],
    pad: int,
) -> Tuple[np.ndarray, np.ndarray]:
    x0, y0, x1, y1 = bbox_xyxy
    h, w = img.shape[:2]
    box_w = x1 - x0
    box_h = y1 - y0
    square_size = max(box_w, box_h) + 2 * pad
    if square_size <= 0:
        square_size = 2
    if square_size % 2 != 0:
        square_size += 1

    cx = (x0 + x1) // 2
    cy = (y0 + y1) // 2
    half = square_size // 2
    sx1, sy1 = cx - half, cy - half
    sx2, sy2 = sx1 + square_size, sy1 + square_size

    crop_img = np.full((square_size, square_size, 3), 255, dtype=img.dtype)
    crop_mask = np.zeros((square_size, square_size), dtype=np.uint8)

    src_x1, src_y1 = max(0, sx1), max(0, sy1)
    src_x2, src_y2 = min(w, sx2), min(h, sy2)
    if src_x1 < src_x2 and src_y1 < src_y2:
        dst_x1, dst_y1 = src_x1 - sx1, src_y1 - sy1
        dst_x2, dst_y2 = dst_x1 + (src_x2 - src_x1), dst_y1 + (src_y2 - src_y1)
        crop_img[dst_y1:dst_y2, dst_x1:dst_x2] = img[src_y1:src_y2, src_x1:src_x2]
        crop_mask[dst_y1:dst_y2, dst_x1:dst_x2] = mask_bin[src_y1:src_y2, src_x1:src_x2]

    return crop_img, crop_mask


def resize_square(image: np.ndarray, size: int, interpolation: int) -> np.ndarray:
    if size <= 0:
        return image
    h, w = image.shape[:2]
    if h == size and w == size:
        return image
    scale = min(size / max(h, 1), size / max(w, 1))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    resized = cv2.resize(image, (new_w, new_h), interpolation=interpolation)
    canvas_shape = (size, size) if image.ndim == 2 else (size, size, image.shape[2])
    canvas = np.zeros(canvas_shape, dtype=image.dtype)
    y0 = (size - new_h) // 2
    x0 = (size - new_w) // 2
    canvas[y0:y0 + new_h, x0:x0 + new_w] = resized
    return canvas


def _read_mask_binary(path: Path, size_wh: Tuple[int, int]) -> Optional[np.ndarray]:
    """Load mask as bool HxW, resized to (w,h) if needed."""
    m = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if m is None:
        return None
    w, h = size_wh
    if m.shape[1] != w or m.shape[0] != h:
        m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
    return m > 127


def suppress_other_id_regions(
    img_bgr: np.ndarray,
    frame_id_to_mask_path: Dict[int, Path],
    current_obj_id: int,
    fill: str,
) -> np.ndarray:
    """
    Paint other instances' regions to a flat background. Pixels where another id is on but the
    current id is off are replaced (so overlapping parts of the current mouse stay visible).
    """
    out = img_bgr.copy()
    h, w = img_bgr.shape[:2]
    size_wh = (w, h)

    cur_path = frame_id_to_mask_path.get(current_obj_id)
    if cur_path is None:
        return out
    cur_fg = _read_mask_binary(cur_path, size_wh)
    if cur_fg is None:
        return out

    union = np.zeros((h, w), dtype=bool)
    for _oid, p in frame_id_to_mask_path.items():
        mb = _read_mask_binary(p, size_wh)
        if mb is None:
            continue
        union |= mb

    if fill == "mean_union":
        bg_mask = ~union
        if np.any(bg_mask):
            fill_bgr = np.mean(out[bg_mask], axis=0).astype(np.uint8)
        else:
            fill_bgr = np.array([128, 128, 128], dtype=np.uint8)
    elif fill == "white":
        fill_bgr = np.array([255, 255, 255], dtype=np.uint8)
    elif fill == "black":
        fill_bgr = np.array([0, 0, 0], dtype=np.uint8)
    else:
        raise ValueError(f"Unknown suppress_fill: {fill}")

    for oid, p in frame_id_to_mask_path.items():
        if oid == current_obj_id:
            continue
        other_fg = _read_mask_binary(p, size_wh)
        if other_fg is None:
            continue
        kill = other_fg & (~cur_fg)
        out[kill] = fill_bgr

    return out


def _init_worker(opts: Dict) -> None:
    """Process pool initializer: inject this run's fixed parameters to avoid pickling them per frame."""
    global _WORKER_OPTS, _SEQ
    _WORKER_OPTS = opts
    _SEQ = {}
    try:
        cv2.setNumThreads(1)
    except Exception:
        pass


def _process_frame(job: Tuple[int, Path, Dict[int, Path], int]) -> List[Dict]:
    """Process all ids of one frame: the full frame is decoded only once, exported in ascending id order."""
    frame_idx, frame_path, frame_masks, block_start = job
    opts = _WORKER_OPTS
    output_dir = Path(opts["output_dir"])
    records: List[Dict] = []
    img = None

    for pos, (obj_id, mask_path) in enumerate(sorted(frame_masks.items())):
        if img is None:
            img = cv2.imread(str(frame_path), cv2.IMREAD_COLOR)
            if img is None:
                return records
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            continue

        img_used = img
        if opts["suppress_other_ids"]:
            img_used = suppress_other_id_regions(img, frame_masks, obj_id, opts["suppress_fill"])

        mask_bin = (mask > 127).astype(np.uint8) * 255
        area = int((mask_bin > 0).sum())
        bbox_raw = find_bbox_from_mask(mask_bin, 0)
        if bbox_raw is None or area < opts["min_area"]:
            records.append({
                "obj_id": obj_id, "frame_idx": frame_idx, "valid": False,
                "src_image": str(frame_path), "src_mask": str(mask_path),
                "bbox": [0, 0, 0, 0], "area": area, "out_name": None,
            })
            continue

        x0, y0, x1, y1 = bbox_raw
        if opts["square_crop"]:
            crop_img, crop_mask = crop_square_with_padding(
                img_used, mask_bin, bbox_raw, opts["pad"])
        else:
            x0p = max(0, x0 - opts["pad"])
            y0p = max(0, y0 - opts["pad"])
            x1p = min(x1 + opts["pad"], img_used.shape[1])
            y1p = min(y1 + opts["pad"], img_used.shape[0])
            crop_img = img_used[y0p:y1p, x0p:x1p].copy()
            crop_mask = mask_bin[y0p:y1p, x0p:x1p].copy()

        # Same as the previous version: meta records the mask bbox without padding
        bbox = bbox_raw

        if opts["keep_masked_only"]:
            crop_img[~(crop_mask > 0)] = 0

        if opts["resize"] > 0:
            crop_img = resize_square(crop_img, opts["resize"], interpolation=cv2.INTER_LINEAR)
            crop_mask = resize_square(crop_mask, opts["resize"], interpolation=cv2.INTER_NEAREST)

        if opts["draw_centroid_dot"]:
            draw_centroid_dot(crop_img, crop_mask, radius_px=opts["centroid_dot_radius_px"])

        if opts["material_style"]:
            # Reserve len(frame_masks) slots per frame; invalid masks keep their slot empty so numbering never collides
            out_name = f"{block_start + pos:06d}"
            out_img = output_dir / f"{out_name}.jpg"
            out_mask = output_dir / f"{out_name}_mask.png"
        else:
            idx = _SEQ.get(obj_id, 0)
            out_name = f"{idx:06d}"
            out_img = output_dir / f"id_{obj_id:02d}" / "images" / f"{out_name}.jpg"
            out_mask = output_dir / f"id_{obj_id:02d}" / "masks" / f"{out_name}_mask.png"
            _SEQ[obj_id] = idx + 1

        img_ok = cv2.imwrite(str(out_img), crop_img)
        mask_ok = cv2.imwrite(str(out_mask), crop_mask)
        if not (img_ok and mask_ok):
            continue

        records.append({
            "obj_id": obj_id, "frame_idx": frame_idx, "valid": True,
            "src_image": str(frame_path), "src_mask": str(mask_path),
            "bbox": bbox, "area": area, "out_name": out_name,
        })

    return records


def _process_chunk(chunk: List[Tuple[int, Path, Dict[int, Path], int]]) -> List[Dict]:
    out: List[Dict] = []
    for job in chunk:
        out.extend(_process_frame(job))
    return out


def _run_jobs(jobs: List[Tuple[int, Path, Dict[int, Path], int]], opts: Dict, n_workers: int):
    """Yield results in frame order; with multiple processes, work in chunks in parallel and collect chunks in order so output is deterministic."""
    if n_workers <= 1:
        _init_worker(opts)
        for job in jobs:
            yield _process_frame(job)
        return

    n_chunks = min(len(jobs), n_workers * 8)
    chunk_size = math.ceil(len(jobs) / n_chunks)
    chunks = [jobs[i:i + chunk_size] for i in range(0, len(jobs), chunk_size)]
    ctx = mp.get_context("fork")
    with ctx.Pool(n_workers, initializer=_init_worker, initargs=(opts,)) as pool:
        for records in pool.imap(_process_chunk, chunks, chunksize=1):
            yield records


def main() -> None:
    args = parse_args()
    frames_dir = Path(args.frames_dir)
    masks_dir = Path(args.masks_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not frames_dir.exists():
        raise FileNotFoundError(f"frames_dir not found: {frames_dir}")
    if not masks_dir.exists():
        raise FileNotFoundError(f"masks_dir not found: {masks_dir}")

    print(
        f"[centroid_dot] draw={args.draw_centroid_dot} radius_px={args.centroid_dot_radius_px} marker={args.centroid_dot_marker}",
        flush=True,
    )

    frames = list_frames(frames_dir)
    if not frames:
        raise RuntimeError(f"No frame images found in: {frames_dir}")

    mask_index = build_mask_index(masks_dir, args.mask_regex)
    all_ids = sorted({obj_id for id_map in mask_index.values() for obj_id in id_map.keys()})
    if not all_ids:
        raise RuntimeError("No valid masks parsed. Check --mask_regex or mask directory layout.")
    if args.only_ids is not None and len(args.only_ids) > 0:
        want = set(int(x) for x in args.only_ids)
        present = set(all_ids)
        missing = sorted(want - present)
        if missing:
            raise RuntimeError(f"--only_ids requested IDs not found in masks: {missing}. Present: {sorted(present)}")
        all_ids = sorted(want)

    # Align mask frame_idx with frame filenames.
    # SAM3 often exports masks with 0-based sequential indices (frame_000000...) while
    # frame files might start at a non-zero number (e.g. 00007.jpg). In that case, an offset
    # is needed so that mask frame 0 maps to image 7.
    frame_numbers = [_extract_number(p.stem) for p in frames]
    frame_numbers_valid = [n for n in frame_numbers if n >= 0]
    if not frame_numbers_valid:
        raise RuntimeError(f"Failed to parse numeric indices from frames in: {frames_dir}")
    min_frame_num = min(frame_numbers_valid)
    min_mask_idx = min(mask_index.keys()) if mask_index else 0
    max_mask_idx = max(mask_index.keys()) if mask_index else 0

    if args.frame_index_offset is None:
        # Heuristic: if masks start at 0 and frames don't, assume offset is the smallest frame number.
        inferred_offset = min_frame_num if min_mask_idx == 0 and min_frame_num != 0 else 0
    else:
        inferred_offset = int(args.frame_index_offset)

    # Build lookup from mask_frame_idx -> image_path
    frame_map: Dict[int, Path] = {}
    for p in frames:
        n = _extract_number(p.stem)
        if n < 0:
            continue
        mask_idx = n - inferred_offset
        frame_map[mask_idx] = p

    if not frame_map:
        raise RuntimeError("No valid frame mapping could be built.")

    summary = {
        "frames_dir": str(frames_dir),
        "masks_dir": str(masks_dir),
        "output_dir": str(output_dir),
        "num_input_frames": len(frames),
        "detected_ids": all_ids,
        "frame_index_offset": inferred_offset,
        "min_frame_number": min_frame_num,
        "min_mask_index": min_mask_idx,
        "max_mask_index": max_mask_idx,
        "suppress_other_ids": bool(args.suppress_other_ids),
        "suppress_fill": args.suppress_fill if args.suppress_other_ids else None,
        "ids": {},
    }
    # ---- 2) Per-frame export: the full frame is decoded once and reused by several ids; frame-level parallelism when --workers > 1 ----
    if not args.material_style:
        for obj_id in all_ids:
            (output_dir / f"id_{obj_id:02d}" / "images").mkdir(parents=True, exist_ok=True)
            (output_dir / f"id_{obj_id:02d}" / "masks").mkdir(parents=True, exist_ok=True)

    jobs: List[Tuple[int, Path, Dict[int, Path], int]] = []
    keep_ids = set(all_ids)
    next_material_idx = args.start_index
    for frame_idx in sorted(mask_index.keys()):
        frame_path = frame_map.get(frame_idx)
        if frame_path is None:
            continue
        frame_masks = {i: p for i, p in mask_index.get(frame_idx, {}).items() if i in keep_ids}
        if not frame_masks:
            continue
        # material_style: reserve len(frame_masks) slots per frame; invalid masks only leave an empty slot, so numbering never collides
        jobs.append((frame_idx, frame_path, frame_masks, next_material_idx))
        next_material_idx += len(frame_masks)

    opts = {
        "output_dir": str(output_dir),
        "material_style": bool(args.material_style),
        "square_crop": bool(args.square_crop),
        "pad": int(args.pad),
        "min_area": int(args.min_area),
        "keep_masked_only": bool(args.keep_masked_only),
        "resize": int(args.resize),
        "draw_centroid_dot": bool(args.draw_centroid_dot),
        "centroid_dot_radius_px": int(args.centroid_dot_radius_px),
        "suppress_other_ids": bool(args.suppress_other_ids),
        "suppress_fill": str(args.suppress_fill),
    }

    n_workers = max(1, int(args.workers))
    if n_workers > 1 and not args.material_style:
        print("[warn] --workers > 1 only supports --material_style; falling back to a single process", flush=True)
        n_workers = 1
    if n_workers > 1:
        print(f"[parallel] frame-level workers={n_workers}, frames={len(jobs)}", flush=True)

    valid_counts: Dict[int, int] = {obj_id: 0 for obj_id in all_ids}
    metas: Dict[int, List[CropMeta]] = {obj_id: [] for obj_id in all_ids}
    manifest_path = output_dir / "material_manifest.jsonl"
    manifest_file = manifest_path.open("w", encoding="utf-8") if args.material_style else None
    try:
        for frame_records in _run_jobs(jobs, opts, n_workers):
            for rec in frame_records:
                obj_id = rec["obj_id"]
                meta = CropMeta(
                    frame_idx=rec["frame_idx"],
                    src_image=rec["src_image"],
                    src_mask=rec["src_mask"],
                    bbox_xyxy=list(rec["bbox"]),
                    mask_area=rec["area"],
                    valid=rec["valid"],
                )
                if not rec["valid"]:
                    metas[obj_id].append(meta)
                    continue
                valid_counts[obj_id] += 1
                if manifest_file is not None:
                    manifest_file.write(json.dumps({
                        "name": rec["out_name"],
                        "obj_id": obj_id,
                        "frame_idx": rec["frame_idx"],
                        "src_image": rec["src_image"],
                        "src_mask": rec["src_mask"],
                    }, ensure_ascii=True) + "\n")
                else:
                    metas[obj_id].append(meta)
    finally:
        if manifest_file is not None:
            manifest_file.close()

    # ---- 3) Summary: drop too-short tracks, write meta/pairs ----
    for obj_id in all_ids:
        id_root = output_dir / f"id_{obj_id:02d}"
        id_img_dir = id_root / "images"
        id_mask_dir = id_root / "masks"
        valid_counter = valid_counts[obj_id]

        if valid_counter < args.min_frames_per_id:
            # Remove tiny tracks to avoid polluting training/inference data.
            if not args.material_style:
                for p in id_img_dir.glob("*.jpg"):
                    p.unlink()
                for p in id_mask_dir.glob("*.png"):
                    p.unlink()
            summary["ids"][str(obj_id)] = {
                "status": "skipped",
                "valid_frames": valid_counter,
                "reason": f"valid_frames < min_frames_per_id({args.min_frames_per_id})",
            }
            continue

        if args.material_style:
            summary["ids"][str(obj_id)] = {
                "status": "ok",
                "valid_frames": valid_counter,
                "export_layout": "material_style_flat",
            }
        else:
            meta_jsonl = id_root / "meta.jsonl"
            with meta_jsonl.open("w", encoding="utf-8") as f:
                for m in metas[obj_id]:
                    f.write(json.dumps(m.__dict__, ensure_ascii=True) + "\n")

            # Generate 0->all matching list for downstream scripts.
            pair_txt = id_root / "pairs_0_to_all.txt"
            with pair_txt.open("w", encoding="utf-8") as f:
                for i in range(valid_counter):
                    f.write(f"000000 {i:06d}\n")

            summary["ids"][str(obj_id)] = {
                "status": "ok",
                "valid_frames": valid_counter,
                "images_dir": str(id_img_dir),
                "masks_dir": str(id_mask_dir),
                "meta_jsonl": str(meta_jsonl),
                "pairs_file": str(pair_txt),
            }

    if args.material_style:
        summary["material_manifest"] = str(manifest_path)
        summary["material_count"] = int(sum(valid_counts.values()))

    if args.background_image:
        bg_src = Path(args.background_image)
        if not bg_src.exists():
            raise FileNotFoundError(f"background_image not found: {bg_src}")
        bg_dst_dir = output_dir / "background"
        bg_dst_dir.mkdir(parents=True, exist_ok=True)
        bg_dst = bg_dst_dir / "background.jpg"
        shutil.copy2(bg_src, bg_dst)
        summary["background_image"] = str(bg_dst)

    summary["centroid_dot"] = {
        "draw": bool(args.draw_centroid_dot),
        "radius_px": int(args.centroid_dot_radius_px),
        "marker": args.centroid_dot_marker,
    }

    with (output_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=True, indent=2)

    print(json.dumps(summary, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
