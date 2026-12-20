#!/usr/bin/env python3
"""
Match an anchor frame A to all subsequent frames B, per mouse id.

Use case (your request):
  - Anchor A = 000007, with explicit 12 keypoints for id1 and id2 on A
  - For each subsequent frame B (000008..01000):
      id1(A) matches id1(B)
      id2(A) matches id2(B)

This script loads the model once, then loops over frames and ids.
By default it draws mask outlines on grayscale inputs (same findContours path as training);
pass --no_draw_edge_input for raw gray.
Optional: masked-only inputs via --masked_only.

Outputs:
  <output_dir>/id_XX/
    frameA_<A>_id_XX_kpts0.txt
    frameB_<B>_id_XX_pred.txt
    (optional) match_<A>_<B>_id_XX.png
  <output_dir>/
    match_<A>_<B>_combined.png   (optional, if save_vis_combined)
"""

from __future__ import annotations

import argparse
import os
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch

# Ensure repo root on path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tap.util import gui_notice
from src.config.default import get_cfg_defaults
from src.datasets.background import draw_object_outline_gray
from src.lightning.lightning_loftr_rmse import PL_LoFTR
from src.loftr.utils.coarse_matching_constrained import CoarseMatchingWithConstraint
from src.utils.plotting import make_matching_figure

try:
    from src.utils.centroid_dot import (
        draw_centroid_dot,
        draw_centroid_dot_from_xy,
        mask_centroid_xy,
        _DEFAULT_RADIUS_PX as _DOT_RADIUS,
    )
except Exception:
    def mask_centroid_xy(mask):
        if mask is None:
            return None
        ys, xs = np.nonzero(mask > 0)
        if len(xs) == 0:
            return None
        return float(xs.mean()), float(ys.mean())

    def _draw_impl(img, cx, cy, radius_px, is_rgb=False):
        if img.ndim == 2 or img.shape[2] == 1:
            raise ValueError("draw_centroid_dot requires a 3-channel color image")
        icx, icy = int(round(cx)), int(round(cy))
        if not (0 <= icy < img.shape[0] and 0 <= icx < img.shape[1]):
            return
        # Solid black: (0,0,0) in both RGB and BGR. Grayscale conversion happens downstream.
        color = (0, 0, 0)
        cv2.circle(img, (icx, icy), max(1, int(radius_px)), color, -1, lineType=cv2.LINE_AA)

    def draw_centroid_dot(img, mask, radius_px=4, is_rgb=False):
        cc = mask_centroid_xy(mask)
        if cc is None:
            return False
        _draw_impl(img, cc[0], cc[1], radius_px, is_rgb=is_rgb)
        return True

    def draw_centroid_dot_from_xy(img, cx, cy, radius_px=4, is_rgb=False):
        _draw_impl(img, cx, cy, radius_px, is_rgb=is_rgb)

    _DOT_RADIUS = 4


def draw_centroid_dot_on_gray(gray_img: np.ndarray, mask: np.ndarray, radius_px: int = 4, marker_type: str = "circle") -> bool:
    """Draw the black centroid dot on a grayscale frame while keeping the SAME
    color->gray conversion path as training: gray -> BGR -> black dot -> BGR2GRAY.
    Black maps to gray 0, identical to RGB black -> RGB2GRAY in background.py, so
    train / val / inference see the same dot signature.
    Modifies ``gray_img`` in place. Returns True if the dot was drawn."""
    bgr = cv2.cvtColor(gray_img, cv2.COLOR_GRAY2BGR)
    ok = draw_centroid_dot(bgr, mask, radius_px=radius_px, is_rgb=False, marker_type=marker_type)
    if ok:
        gray_img[:] = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    return ok


def parse_id_points(spec: str) -> Dict[int, np.ndarray]:
    out: Dict[int, np.ndarray] = {}
    if not spec:
        return out
    parts = [p.strip() for p in spec.split(";") if p.strip()]
    for part in parts:
        if ":" not in part:
            continue
        id_str, pts_str = part.split(":", 1)
        obj_id = int(id_str.strip())
        pairs = re.findall(r"\(\s*([0-9]+(?:\.[0-9]+)?)\s*,\s*([0-9]+(?:\.[0-9]+)?)\s*\)", pts_str)
        if not pairs:
            continue
        pts = np.array([[float(x), float(y)] for x, y in pairs], dtype=np.float32)
        out[obj_id] = pts
    return out


def _extract_number(stem: str) -> int:
    m = re.findall(r"\d+", stem)
    return int(m[-1]) if m else -1


def list_frame_numbers(frames_dir: Path) -> List[int]:
    nums: List[int] = []
    for p in frames_dir.iterdir():
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}:
            n = _extract_number(p.stem)
            if n >= 0:
                nums.append(n)
    return sorted(set(nums))


def read_gray(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Failed to read image: {path}")
    return img


def read_mask_bin(path: Path) -> np.ndarray:
    m = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if m is None:
        raise ValueError(f"Failed to read mask: {path}")
    return (m > 127).astype(np.uint8)


def union_masks_for_ids(masks_dir: Path, frame_mask_idx: int, ids: List[int]) -> Optional[np.ndarray]:
    union: Optional[np.ndarray] = None
    for oid in ids:
        p = masks_dir / f"frame_{frame_mask_idx:06d}_id_{oid}.png"
        if not p.exists():
            continue
        m = read_mask_bin(p)
        union = m if union is None else np.maximum(union, m)
    return union


def mask_iou_bin(a: np.ndarray, b: np.ndarray) -> float:
    """IoU on two uint8 binary masks (0/255 or 0/1)."""
    if a.shape != b.shape:
        return 0.0
    ab = ((a > 0) & (b > 0)).sum()
    if ab == 0:
        return 0.0
    un = ((a > 0) | (b > 0)).sum()
    if un == 0:
        return 0.0
    return float(ab) / float(un)


def should_skip_centroid_dot(
    cur_mask: np.ndarray,
    other_masks: List[np.ndarray],
    iou_thr: float = 0.85,
    min_area: float = 200,
) -> bool:
    """Return True when current mask is likely collapsed / disappeared → do NOT draw the anchor dot."""
    if cur_mask is None:
        return True
    area = float((cur_mask > 0).sum())
    if area < float(min_area):
        return True
    for m_other in other_masks:
        if mask_iou_bin(cur_mask, m_other) >= float(iou_thr):
            return True
    return False


def bg_mean_outside_union(img: np.ndarray, union: Optional[np.ndarray]) -> float:
    if union is None:
        return float(np.clip(np.mean(img), 0, 255))
    bg = img[union == 0]
    if len(bg) == 0:
        return float(np.clip(np.mean(img), 0, 255))
    return float(np.clip(np.mean(bg), 0, 255))


def apply_masked_only(img: np.ndarray, mask_bin: np.ndarray) -> np.ndarray:
    out = img.copy()
    out[mask_bin == 0] = 0
    return out


def blackout_other_except_current(
    img: np.ndarray,
    other_mask: np.ndarray,
    current_mask: np.ndarray,
    fill_value: float = 0.0,
    fill_img: Optional[np.ndarray] = None,
    dilate_px: int = 0,
) -> None:
    """Fill pixels where other_mask is on but current_mask is off (overlap keeps img).

    When fill_img is given, fill per pixel (clean background), otherwise fall back to a scalar gray value.
    When dilate_px > 0, other_mask is dilated first to swallow the 1-2px anti-aliasing residue on the
    mask boundary, otherwise a thin dark edge still shows after filling; the current target mask is not
    dilated, so overlapping regions always keep the original image.
    """
    if other_mask.shape[:2] != img.shape[:2] or current_mask.shape[:2] != img.shape[:2]:
        return
    if dilate_px > 0:
        k = np.ones((int(dilate_px) * 2 + 1, int(dilate_px) * 2 + 1), dtype=np.uint8)
        other_mask = cv2.dilate((other_mask > 0).astype(np.uint8), k, iterations=1)
    kill = (other_mask > 0) & (current_mask == 0)
    if fill_img is not None and fill_img.shape[:2] == img.shape[:2]:
        img[kill] = fill_img[kill]
        return
    v = int(np.round(np.clip(fill_value, 0, 255)))
    img[kill] = np.uint8(v)


_BG_FILL_CACHE: Dict[Tuple[str, int, int], np.ndarray] = {}


def background_fill_for(img: np.ndarray, path: Optional[str]) -> Optional[np.ndarray]:
    """Align the clean background (background.jpg extracted in the prepare stage) to the current frame size.

    Training pastes the target onto the real background, so filling other IDs back with the same
    background at inference time is closer to the training distribution than a flat mean. Returns
    None on read failure and the caller falls back to the mean.
    """
    if not path:
        return None
    h, w = img.shape[:2]
    key = (str(path), h, w)
    if key in _BG_FILL_CACHE:
        return _BG_FILL_CACHE[key]
    bg = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if bg is None:
        return None
    if bg.shape[:2] != (h, w):
        bg = cv2.resize(bg, (w, h), interpolation=cv2.INTER_LINEAR)
    _BG_FILL_CACHE[key] = bg
    return bg


def mask_boundary(mask_bin: np.ndarray, edge_width: int = 1) -> np.ndarray:
    m = (mask_bin > 0).astype(np.uint8)
    eroded = np.zeros_like(m, dtype=np.uint8)
    if m.shape[0] > 2 and m.shape[1] > 2:
        center = m[1:-1, 1:-1]
        up = m[:-2, 1:-1]
        down = m[2:, 1:-1]
        left = m[1:-1, :-2]
        right = m[1:-1, 2:]
        eroded[1:-1, 1:-1] = (center & up & down & left & right).astype(np.uint8)
    boundary = (m & (1 - eroded)).astype(np.uint8)
    # Match `line_infer_black_1mouse60_130s.py` thickness exactly:
    # draw.rectangle uses an inclusive box with half-width = edge_width//2,
    # so the effective square size is 2*(edge_width//2)+1.
    ew = int(edge_width) if edge_width is not None else 1
    k = max(1, 2 * (ew // 2) + 1)
    if k > 1:
        kernel = np.ones((k, k), dtype=np.uint8)
        boundary = cv2.dilate(boundary, kernel, iterations=1)
        boundary = (boundary > 0).astype(np.uint8)
    return boundary


def draw_edge_on_gray(img_gray: np.ndarray, mask_bin: np.ndarray, edge_value: int, edge_width: int) -> np.ndarray:
    """Training-consistent outline: same findContours path as AugmentedObjectDataset."""
    del edge_value  # training always uses black outline
    return draw_object_outline_gray(
        img_gray, mask_bin, outline_color=(0, 0, 0), outline_thickness=int(edge_width)
    )


def dilate_mask(mask_bin: np.ndarray, k: int) -> np.ndarray:
    kk = int(k) if k is not None else 0
    if kk <= 0:
        return (mask_bin > 0).astype(np.uint8)
    kernel = np.ones((kk, kk), dtype=np.uint8)
    m = (mask_bin > 0).astype(np.uint8)
    return (cv2.dilate(m, kernel, iterations=1) > 0).astype(np.uint8)


def mask_centroid_max_radius_xy(mask_bin: np.ndarray) -> Tuple[np.ndarray, float]:
    """Foreground mask (HxW, 0/1). Returns centroid [x, y] and scale = max distance to any fg pixel."""
    ys, xs = np.where(mask_bin > 0)
    if len(xs) == 0:
        return np.zeros(2, dtype=np.float64), 1.0
    c = np.array([float(xs.mean()), float(ys.mean())], dtype=np.float64)
    dist = np.hypot(xs.astype(np.float64) - c[0], ys.astype(np.float64) - c[1])
    scale = max(float(dist.max()), 1e-3)
    return c, scale


def normalized_offsets_xy(mask_bin: np.ndarray, pts_xy: np.ndarray) -> np.ndarray:
    """Offsets of points relative to mask centroid, divided by max centroid-to-boundary radius (same space as mask)."""
    c, s = mask_centroid_max_radius_xy(mask_bin)
    if pts_xy.size == 0:
        return np.zeros((0, 2), dtype=np.float64)
    return (pts_xy.astype(np.float64) - c) / s


def resize_points(points_xy: np.ndarray, original_size: Tuple[int, int], target_size: Tuple[int, int]) -> np.ndarray:
    sx = target_size[0] / original_size[0]
    sy = target_size[1] / original_size[1]
    out = points_xy.copy()
    out[:, 0] *= sx
    out[:, 1] *= sy
    return out


def save_xy_txt(path: Path, pts_xy: np.ndarray) -> None:
    """Write Nx2 points; rows may be nan to mark invalid matches."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in pts_xy:
            x, y = float(row[0]), float(row[1])
            if np.isnan(x) or np.isnan(y):
                f.write("nan nan\n")
            else:
                f.write(f"{x:.4f} {y:.4f}\n")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Anchor-to-all-frames multi-mouse matching per id.")
    p.add_argument("--frames_dir", type=str, required=True)
    p.add_argument("--masks_dir", type=str, required=True)
    p.add_argument("--frame_index_offset", type=int, default=0)
    p.add_argument(
        "--output_frame_offset",
        type=int,
        default=0,
        help=(
            "Offset from physical frame number to logical frame number; only affects frameA_/frameB_ "
            "output naming. Set to 1 when the frame directory starts at 00001.png (1-based) but SAM3 "
            "masks/GT start at 0, so predicted filenames stay aligned with mask/GT frame numbers."
        ),
    )
    p.add_argument(
        "--mask_index_scale",
        type=int,
        default=1,
        help=(
            "If >1: mask file index = (frame_number // mask_index_scale) - frame_index_offset. "
            "Use when frames_dir uses full-res indices 10x old DLC names (e.g. 00070.jpg ↔ old 00007.jpg "
            "with scale=10). Default 1: index = frame_number - frame_index_offset."
        ),
    )
    p.add_argument("--anchor_frame", type=int, required=True)
    p.add_argument("--start_frame", type=int, default=None, help="Default: anchor_frame+1")
    p.add_argument("--end_frame", type=int, default=None, help="Default: max available frame")
    p.add_argument("--step", type=int, default=1)
    p.add_argument("--ids", type=str, default="1,2")
    p.add_argument("--id_points", type=str, required=True, help="Explicit keypoints on anchor frame per id.")
    p.add_argument(
        "--auto_align_ids", type=int, default=1,
        help="1 (default): auto-align anchor point IDs to the anchor frame mask IDs; 0: disable.",
    )

    p.add_argument("--ckpt_path", type=str, required=True)
    p.add_argument("--config_path", type=str, required=True)
    p.add_argument("--output_dir", type=str, required=True)
    p.add_argument("--target_size", type=int, nargs=2, default=[832, 832])  # W H
    p.add_argument("--gpu_id", type=int, default=0)
    p.add_argument("--thr", type=float, default=None)
    p.add_argument("--mp", action="store_true")
    p.add_argument(
        "--always_return",
        action="store_true",
        help=(
            "Always return: every input keypoint gets a match, with no post-filtering (mconf threshold, "
            "inside/outside maskB, geom consistency, and maskB_post_clip original-coordinate clipping "
            "are all skipped). The model guarantees the number of fine output rows == the number of "
            "input keypoints; here we guarantee pred never contains NaN. Note: the confidence file "
            "still writes the raw mconf for debugging and is unaffected by this flag."
        ),
    )
    p.add_argument(
        "--search_radius_px",
        type=float,
        default=None,
        help=(
            "Spatial constraint (in 832-space pixels): the match of each keypoint in frameB must fall "
            "inside a square window of this radius around the same-ID result in the previously processed "
            "frame (chained; the first frame uses the anchor keypoints as centers). Unset or <=0 means no "
            "constraint, identical to the original behavior. With --step>1 the radius must cover the "
            "motion over the step interval."
        ),
    )

    p.add_argument(
        "--match_mask",
        action="store_true",
        help=(
            "Restrict matching at the confidence-matrix level to the current ID's mask "
            "(dilated by --maskB_dilate, 832 space): coarse candidates outside the mask are excluded "
            "before argmax, and fine candidates outside the mask are set to -inf before softmax. "
            "Input images are NOT modified. Implemented for the sparse-query matcher."
        ),
    )
    p.add_argument("--masked_only", action="store_true")
    p.add_argument(
        "--shared_template",
        action="store_true",
        help="Single-template mode: --id_points supplies points for only 1 animal and matches them "
             "against every instance in each frame; outputs are still named by instance mask ID. "
             "Useful when animals of the same class look alike and per-animal annotation is unnecessary.",
    )
    p.add_argument(
        "--blackout_other_ids",
        action="store_true",
        help="Hide other ids except where they overlap current id's mask (overlap keeps original).",
    )
    p.add_argument(
        "--other_id_fill",
        type=str,
        choices=["black", "bg_mean", "bg_image"],
        default="black",
        help="Fill for suppressed other-id pixels: black (0), mean gray outside union of --ids masks, "
             "or per-pixel clean background (bg_image, matching training's 'paste target onto real background').",
    )
    p.add_argument(
        "--background_path",
        type=str,
        default=None,
        help="Clean background image (the prepare stage's background.jpg). Used when other_id_fill=bg_image;"
             " if missing or unreadable it automatically falls back to bg_mean.",
    )
    p.add_argument(
        "--blackout_dilate_px",
        type=int,
        default=2,
        help="How many pixels to dilate the erased masks before filling (default 2, swallows anti-aliased boundary residue; the current target mask is not dilated)",
    )
    p.add_argument(
        "--draw_edge_input",
        action="store_true",
        help="Opt-in marker: mask edges are ON by default; passing this is optional.",
    )
    p.add_argument(
        "--no_draw_edge_input",
        action="store_true",
        help="Disable mask boundary edges on grayscale input (default: edges drawn, like line_infer / training).",
    )
    p.add_argument(
        "--edge_value",
        type=int,
        default=0,
        help="Ignored when using training-style outline (always black). Kept for CLI compatibility.",
    )
    p.add_argument(
        "--edge_width",
        type=int,
        default=2,
        help="Outline thickness; matches AugmentedObjectDataset draw_object_outline (default 2).",
    )

    p.add_argument("--save_vis", action="store_true")
    p.add_argument("--save_vis_combined", action="store_true")
    p.add_argument("--vis_dpi", type=int, default=120)
    p.add_argument("--vis_every", type=int, default=0, help="If >0, save vis every N frames.")
    p.add_argument(
        "--filter_by_maskB",
        dest="filter_by_maskB",
        action="store_true",
        help=(
            "After matching, keep only matches whose B-side points fall inside current id's mask "
            "(832 space, optional --maskB_dilate). On by default; use --no_filter_by_maskB to disable."
        ),
    )
    p.add_argument(
        "--no_filter_by_maskB",
        dest="filter_by_maskB",
        action="store_false",
        help="Disable B-side mask filtering (keep matches even if points fall outside current id's mask).",
    )
    p.set_defaults(filter_by_maskB=True)
    p.add_argument(
        "--maskB_dilate",
        type=int,
        default=9,
        help=(
            "Dilate maskB (832 space) before B-side filtering. Values >0 allow matches slightly OUTSIDE the "
            "tight SAM silhouette (common when overlaying undilated masks). Use 0 for strict on-mask gating, "
            "or keep dilate>0 and add --maskB_post_clip_original to drop those after resize to full-res."
        ),
    )
    p.add_argument(
        "--maskB_post_clip_original",
        action="store_true",
        help=(
            "If --filter_by_maskB: after mapping matches to full-res coordinates, set points to nan when "
            "they fall outside the UNDILATED instance mask (same PNG as read from disk). Use this when "
            "--maskB_dilate>0 caused visible points outside the body outline."
        ),
    )
    p.add_argument(
        "--mconf_min",
        type=float,
        default=None,
        help=(
            "If set, coarse mconf below this value can be marked invalid (see --mconf_gate); "
            "pred txt keeps one row per anchor keypoint, invalid rows are 'nan nan'."
        ),
    )
    p.add_argument(
        "--mconf_gate",
        type=str,
        choices=["global", "overlap_only"],
        default="overlap_only",
        help=(
            "How to apply --mconf_min: 'global' rejects all low-mconf points. "
            "'overlap_only' (default) rejects low-mconf only when the B-side point is in dilated OTHER ids' "
            "union AND not on current id's instance mask (unless --mconf_overlap_old), so boundary pixels "
            "owned by the current mouse are preserved when dilated other bleeds onto them."
        ),
    )
    p.add_argument(
        "--mconf_overlap_dilate",
        type=int,
        default=25,
        help="Kernel size for dilating each id mask before overlap test (832 space), when --mconf_gate overlap_only.",
    )
    p.add_argument(
        "--mconf_overlap_old",
        action="store_true",
        help=(
            "Legacy overlap_only rule: occluded_like = (dilated other > 0) only. "
            "Default (off) is boundary-friendly: occluded_like only if that AND match point "
            "is NOT on current id's instance mask, so dilated other bleeding onto self "
            "does not drop low-mconf points on the owning mouse."
        ),
    )
    p.add_argument(
        "--mask_geom_consistency",
        action="store_true",
        help=(
            "If set, reject matches where the B-side point is not in the same relative place inside the id mask "
            "as on the anchor (832 space); see --mask_geom_mode. Non-rigid poses (curling, large rotation) can "
            "cause false rejects with euclidean mode—prefer 'radial' or raise --mask_geom_tau, or turn this off."
        ),
    )
    p.add_argument(
        "--mask_geom_mode",
        type=str,
        choices=["euclidean", "radial"],
        default="euclidean",
        help=(
            "How to compare centroid-normalized offsets: 'euclidean' uses full 2D offset distance (stricter; "
            "sensitive to rotation/curl). 'radial' only compares normalized radius ||u|| (more robust to rigid "
            "rotation and many curled poses; weaker when tail/body lie on similar radii)."
        ),
    )
    p.add_argument(
        "--mask_geom_tau",
        type=float,
        default=1.0,
        help=(
            "Threshold for --mask_geom_consistency: for euclidean, max L2 between u_anchor and u_B; "
            "for radial, max abs(||u_anchor||-||u_B||). Typical radial try 0.35–0.6 if euclidean is too harsh."
        ),
    )
    p.add_argument(
        "--draw_centroid_dot",
        action="store_true",
        help="Draw a fixed-size solid red dot on the current id mask centroid of the inference input images "
             "(anchor + frameB) (default 3px, 255 on gray images). Must be enabled in sync with training "
             "ELOFTR_DRAW_CENTROID_DOT=1 and val --draw_centroid_dot. If the current id mask has collapsed "
             "(IoU>0.85 with another id or area below the collapse-frame threshold), the dot is skipped to "
             "avoid introducing a wrong anchor.",
    )
    p.add_argument(
        "--centroid_dot_radius_px",
        type=int,
        default=_DOT_RADIUS,
        help=f"Centroid dot radius in pixels (default {_DOT_RADIUS}). Must match training / val.",
    )
    p.add_argument(
        "--centroid_dot_marker",
        type=str,
        default="circle",
        choices=["circle", "cross", "star", "diamond", "square", "tilted_cross"],
        help="Centroid marker shape (default: circle). Must match training ELOFTR_CENTROID_DOT_MARKER / "
             "val --centroid_dot_marker.",
    )
    p.add_argument(
        "--centroid_dot_skip_collapse_iou",
        type=float,
        default=0.85,
        help="If the current id mask has IoU >= this value with any other id mask, the frame is treated as "
             "collapsed and the dot is skipped (default 0.85).",
    )
    p.add_argument(
        "--centroid_dot_skip_min_area",
        type=float,
        default=200,
        help="If the current id mask area (input resolution) is < this value, the frame is treated as "
             "disappeared and the dot is skipped (default 200).",
    )
    args = p.parse_args()
    if bool(args.draw_edge_input) and bool(args.no_draw_edge_input):
        p.error("Use only one of --draw_edge_input and --no_draw_edge_input")
    # Default: draw edges (match training-style silhouette); opt out with --no_draw_edge_input
    args.draw_edge_input = not bool(args.no_draw_edge_input)
    return args


def mask_file_index(frame_num: int, offset: int, scale: int) -> int:
    """Index into sam3 masks: frame_{idx:06d}_id_*.png."""
    if int(scale) <= 1:
        return int(frame_num) - int(offset)
    return int(frame_num) // int(scale) - int(offset)


def output_frame_tag(frame_num: int, scale: int, offset: int = 0) -> int:
    """Logical DLC frame index for frameA_/frameB_ output names (matches GT csv when scale>1).

    offset: physical frame number -> logical frame number offset (offset=1 when frame files start at 00001).
    """
    if int(scale) <= 1:
        return int(frame_num) - int(offset)
    return int(frame_num) // int(scale) - int(offset)


def mask_ids_in_frame(masks_dir: Path, mask_idx: int) -> List[int]:
    """Mask IDs actually present in the anchor frame (enumerated from file names, not relying on dataset.ids)."""
    out: List[int] = []
    for p in Path(masks_dir).glob(f"frame_{mask_idx:06d}_id_*.png"):
        m = re.fullmatch(r"frame_\d+_id_(\d+)\.png", p.name)
        if m:
            out.append(int(m.group(1)))
    return sorted(out)


def align_ids_to_mask_ids(
    kpts_by_id: Dict[int, np.ndarray],
    masks_dir: Path,
    mask_idx: int,
) -> tuple[Dict[int, np.ndarray], Dict[int, int]]:
    """Align the IDs of the anchor points to the IDs of the anchor-frame masks.

    The segmentation masks and the inference anchor points are two independent annotations, so
    their ID numbering may not match (e.g. 2 and 4 were drawn swapped, or with a single animal
    the annotation ID differs from the mask ID). Masks win: whichever mask an ID's points fall
    into most often is taken as that ID's mask, then a one-to-one (greedy) match is built. If the
    decision is unreliable, everything is returned unchanged.

    Note: candidate masks must be enumerated from the files actually present in the anchor frame,
    not just from the IDs the caller passed in; otherwise "annotation ID not in the mask set"
    (most common in single-ID projects) would abandon alignment outright and then fail when
    reading masks later.

    Returns (remapped kpts, remap). remap keys are annotation IDs and values are anchor-frame mask
    IDs; empty means no adjustment. The caller must apply remap to the rest of the ID lists
    (anchor image / mask / output directory) as well.
    """
    src_ids = [u for u in kpts_by_id if len(kpts_by_id[u])]   # annotation IDs that have coordinates
    tgt_ids = mask_ids_in_frame(masks_dir, mask_idx)           # masks really present in the anchor frame
    if not src_ids or not tgt_ids:
        print("[id-align] no annotated points or no masks in the anchor frame; skipping auto-align")
        return kpts_by_id, {}

    masks: Dict[int, np.ndarray] = {
        oid: read_mask_bin(masks_dir / f"frame_{mask_idx:06d}_id_{oid}.png") > 0
        for oid in tgt_ids
    }

    hits: Dict[int, Dict[int, int]] = {}
    for uid in src_ids:
        pts = kpts_by_id[uid]
        row = {oid: 0 for oid in tgt_ids}
        for oid, m in masks.items():
            h, w = m.shape[:2]
            n = 0
            for x, y in pts:
                xi, yi = int(round(float(x))), int(round(float(y)))
                if 0 <= yi < h and 0 <= xi < w and m[yi, xi]:
                    n += 1
            row[oid] = n
        hits[uid] = row

    print("[id-align] anchor point hits per mask (rows = anchor ID, columns = mask ID):")
    print("           " + "  ".join(f"m{o}" for o in tgt_ids))
    for uid in src_ids:
        print(f"    id{uid}:   " + "   ".join(f"{hits[uid][o]:2d}" for o in tgt_ids))

    pairs = sorted(
        ((hits[u][o], u, o) for u in src_ids for o in tgt_ids),
        key=lambda t: (-t[0], t[1], t[2]),
    )
    mapping: Dict[int, int] = {}
    used_u: set = set()
    used_o: set = set()
    for n, u, o in pairs:
        if n <= 0 or u in used_u or o in used_o:
            continue
        mapping[u] = o
        used_u.add(u)
        used_o.add(o)

    # Only a one-to-one mapping counts as reliable; otherwise keep everything unchanged
    remap: Dict[int, int] = {}
    taken: set = set()
    for u in src_ids:
        t = mapping.get(u, u)
        if t in taken:
            print(f"[id-align] cannot find a unique mask for id{u}; abandoning auto-align")
            return kpts_by_id, {}
        taken.add(t)
        remap[u] = t

    changed = {u: t for u, t in remap.items() if u != t}
    if not changed:
        print("[id-align] anchor IDs already match mask IDs; no adjustment needed")
        return kpts_by_id, remap

    print("[id-align] anchor IDs differ from mask IDs; remapped automatically: "
          + ", ".join(f"{u} -> {t}" for u, t in sorted(changed.items())))
    return {remap.get(u, u): pts for u, pts in kpts_by_id.items()}, remap


def align_shared_template_id(
    kpts_by_id: Dict[int, np.ndarray],
    ids: List[int],
    masks_dir: Path,
    mask_idx: int,
) -> Dict[int, np.ndarray]:
    """ID alignment for single-template mode: there is only one set of points, so the mask ID in
    the anchor frame that contains the most of these points is taken as the template.

    align_ids_to_mask_ids cannot be reused here: there, unannotated IDs default to mapping to
    themselves, which collides with already-aligned IDs and abandons alignment altogether (this
    once made the template mask and the template points belong to different animals).
    """
    if len(kpts_by_id) != 1:
        return kpts_by_id
    uid = next(iter(kpts_by_id))
    pts = kpts_by_id[uid]
    best, best_n, n_pts = None, 0, len(pts)
    # Candidates are enumerated from the masks actually present in the anchor frame: with a
    # single animal the annotation ID may not be in --ids
    for oid in sorted(set(ids) | set(mask_ids_in_frame(masks_dir, mask_idx))):
        p = masks_dir / f"frame_{mask_idx:06d}_id_{oid}.png"
        if not p.is_file():
            continue
        m = read_mask_bin(p) > 0
        h, w = m.shape[:2]
        n = 0
        for x, y in pts:
            xi, yi = int(round(float(x))), int(round(float(y)))
            if 0 <= yi < h and 0 <= xi < w and m[yi, xi]:
                n += 1
        if n > best_n:
            best, best_n = oid, n
    if best is None:
        print("[id-align] single template: no mask in the anchor frame contains the template points; "
              "keeping original ID")
        return kpts_by_id
    if best != uid:
        print(f"[id-align] single template: annotation ID {uid} -> mask ID {best}"
              f" ({best_n}/{n_pts} points inside that mask)")
    else:
        print(f"[id-align] single template: annotation ID {uid} matches mask ID ({best_n}/{n_pts} points)")
    return {best: pts}


def main() -> None:
    args = parse_args()

    frames_dir = Path(args.frames_dir)
    masks_dir = Path(args.masks_dir)
    out_root = Path(args.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu_id)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    target_size = (int(args.target_size[0]), int(args.target_size[1]))  # W,H

    ids: List[int] = [int(x.strip()) for x in args.ids.split(",") if x.strip()]
    kpts_by_id = parse_id_points(args.id_points)
    if not args.shared_template:
        # Single-template mode only needs points for 1 animal; the other instances share them,
        # so no per-ID validation is done
        for obj_id in ids:
            if obj_id not in kpts_by_id:
                raise ValueError(f"Missing explicit points for id={obj_id} in --id_points")

    if int(args.auto_align_ids):
        _anchor_mask_idx = mask_file_index(
            int(args.anchor_frame), int(args.frame_index_offset), int(args.mask_index_scale)
        )
        if args.shared_template:
            # A single template has only one set of points; the template ID is decided by
            # "which mask contains the most points"
            _template_src_id = next(iter(kpts_by_id)) if len(kpts_by_id) == 1 else None
            kpts_by_id = align_shared_template_id(kpts_by_id, ids, masks_dir, _anchor_mask_idx)
            _tpl_id = next(iter(kpts_by_id))
            if _template_src_id is not None and _tpl_id != _template_src_id:
                mapping = f"{_template_src_id} -> {_tpl_id}"
                gui_notice("id_auto_align", f"{out_root.name}:single:{mapping}",
                           video=out_root.name, mode="single", mapping=mapping)
            if _tpl_id not in ids:
                # The mask ID containing the template points is not in --ids (with a single ID the
                # annotation ID and the mask ID differ). Without adding it, the per-frame loop would
                # skip it and n_done would stay 0 with empty output.
                ids = sorted(set(ids) | {_tpl_id})
        else:
            kpts_by_id, _id_map = align_ids_to_mask_ids(kpts_by_id, masks_dir, _anchor_mask_idx)
            if _id_map:
                # Annotation IDs may be aligned to other mask IDs: anchor/mask/output directories
                # must then use the aligned IDs, otherwise another instance's mask is read
                # (in single-ID projects this shows up as a hard failure or tracking the wrong animal)
                ids = [_id_map.get(i, i) for i in ids]
                changed = {u: t for u, t in _id_map.items() if u != t}
                if changed:
                    mapping = ", ".join(f"{u} -> {t}" for u, t in sorted(changed.items()))
                    gui_notice("id_auto_align", f"{out_root.name}:multi:{mapping}",
                               video=out_root.name, mode="multi", mapping=mapping)

    # Config + model
    config = get_cfg_defaults()
    config.merge_from_file(args.config_path)
    if config.LOFTR.COARSE.NPE is None:
        config.LOFTR.COARSE.NPE = [832, 832, 832, 832]
    if args.thr is not None:
        config.LOFTR.MATCH_COARSE.THR = float(args.thr)
    if args.mp:
        config.LOFTR.MP = True

    model = PL_LoFTR.load_from_checkpoint(args.ckpt_path, config=config, strict=False)
    model.eval().to(device)

    # Match-matrix constraints: distance window and/or mask; a parameter-free module that replaces
    # coarse/fine matching at inference time, leaving weights and the training path untouched. The
    # mask constraint acts on the candidate dimension of the conf matrix and does not modify the input image.
    use_constraint = args.search_radius_px is not None and float(args.search_radius_px) > 0
    use_mask_constraint = bool(args.match_mask)
    if use_mask_constraint and not getattr(model.matcher, 'sparse_query', False):
        raise SystemExit(
            "[match_mask] this constraint is implemented for the sparse-query matcher only; "
            "use a sparse config (e.g. configs/loftr/eloftr_full_sparse.py) or disable --match_mask")
    if use_constraint or use_mask_constraint:
        from src.loftr.utils.fine_matching_constrained import FineMatchingWithConstraint
        if getattr(model.matcher, 'sparse_query', False):
            # Accelerated version: use the constrained implementation that pairs with sparse coarse matching
            from src.loftr.utils.coarse_matching_constrained_sparse import (
                CoarseMatchingWithConstraint as CoarseMatchingConstraintImpl)
            from src.loftr.utils.fine_matching_constrained_sparse import (
                FineMatchingWithConstraint as FineMatchingConstraintImpl)
        else:
            CoarseMatchingConstraintImpl = CoarseMatchingWithConstraint
            FineMatchingConstraintImpl = FineMatchingWithConstraint
        model.matcher.coarse_matching = CoarseMatchingConstraintImpl(
            model.matcher.config["match_coarse"]
        ).eval()
        model.matcher.fine_matching = FineMatchingConstraintImpl(
            model.matcher.config
        ).eval()
        print(f"[constraint] coarse+fine matching swapped: search_radius_px={args.search_radius_px} "
              f"match_mask={use_mask_constraint} "
              f"(sparse_query={getattr(model.matcher, 'sparse_query', False)})")

    # Determine frame range
    available = list_frame_numbers(frames_dir)
    if not available:
        raise RuntimeError(f"No frames found in {frames_dir}")
    max_frame = max(available)
    start_frame = args.start_frame if args.start_frame is not None else (int(args.anchor_frame) + 1)
    end_frame = args.end_frame if args.end_frame is not None else max_frame

    anchor_frame = int(args.anchor_frame)
    # Try 6-digit and 5-digit zero padding (000000.png / 00000.png), then fall back to any extension
    anchor_path = None
    for fmt in (f"{anchor_frame:06d}", f"{anchor_frame:05d}", str(anchor_frame)):
        for ext in (".jpg", ".png", ".jpeg"):
            cand = frames_dir / f"{fmt}{ext}"
            if cand.exists():
                anchor_path = cand
                break
        if anchor_path:
            break
    if anchor_path is None:
        cand = [p for p in frames_dir.glob(f"{anchor_frame:06d}.*")]
        cand += [p for p in frames_dir.glob(f"{anchor_frame:05d}.*")]
        cand += [p for p in frames_dir.glob(f"{anchor_frame}.*")]
        if not cand:
            raise FileNotFoundError(f"Anchor image not found for frame {anchor_frame} in {frames_dir}")
        anchor_path = cand[0]

    imgA_orig = read_gray(anchor_path)
    original_size = (imgA_orig.shape[1], imgA_orig.shape[0])  # W,H

    # Pre-save anchor kpts per id
    # In single-template mode kpts_by_id has only the template animal's key; other instances reuse the same template points
    mask_scale = int(args.mask_index_scale)
    out_anchor_tag = output_frame_tag(anchor_frame, mask_scale, int(args.output_frame_offset))
    _any_kpts = kpts_by_id[next(iter(kpts_by_id))]
    for obj_id in ids:
        save_xy_txt(
            out_root / f"id_{obj_id:02d}" / f"frameA_{out_anchor_tag:06d}_id_{obj_id:02d}_kpts0.txt",
            kpts_by_id.get(obj_id, _any_kpts),
        )

    # Precompute anchor masks per id and anchor input images per id
    if mask_scale < 1:
        raise ValueError("--mask_index_scale must be >= 1")
    anchor_mask_idx = mask_file_index(anchor_frame, int(args.frame_index_offset), mask_scale)
    fill_anchor = 0.0
    bg_anchor: Optional[np.ndarray] = None
    if args.blackout_other_ids and args.other_id_fill in ("bg_mean", "bg_image"):
        u_a = union_masks_for_ids(masks_dir, anchor_mask_idx, ids)
        fill_anchor = bg_mean_outside_union(imgA_orig, u_a)
        if args.other_id_fill == "bg_image":
            bg_anchor = background_fill_for(imgA_orig, args.background_path)
            if bg_anchor is None:
                print(f"[blackout] clean background unavailable ({args.background_path}); "
                      "fallback to bg_mean for anchor")
                gui_notice("background_fallback", f"{out_root.name}:background_fallback",
                           video=out_root.name)

    # ---- Centroid-dot bookkeeping (per frame mask set at orig resolution) ----
    cdot_enabled = bool(args.draw_centroid_dot)
    cdot_radius = int(args.centroid_dot_radius_px)
    if cdot_enabled:
        print(
            f"[centroid_dot] inference enabled: radius_px={cdot_radius} "
            f"collapse_iou={args.centroid_dot_skip_collapse_iou} "
            f"min_area={args.centroid_dot_skip_min_area}"
        )

    # ---- Single-template mode (--shared_template) ----
    # Animals of the same morphology do not need per-animal points: use just one animal's anchor
    # as the template, match it against every instance of every frame, and still name outputs by
    # the instance's mask ID.
    shared_template = bool(args.shared_template)
    if shared_template:
        if len(kpts_by_id) != 1:
            raise SystemExit(
                f"--shared_template requires exactly 1 ID in --id_points, got {len(kpts_by_id)}"
            )
        anchor_ids: List[int] = [next(iter(kpts_by_id))]
        print(f"[shared_template] template ID = {anchor_ids[0]}, "
              f"will match against all frame instances {ids}", flush=True)
    else:
        anchor_ids = list(ids)
    # Which template's anchor/reference geometry each instance uses
    tmpl_of: Dict[int, int] = {i: (anchor_ids[0] if shared_template else i) for i in ids}

    anchor_masks: Dict[int, np.ndarray] = {}
    anchor_inputs: Dict[int, np.ndarray] = {}
    anchor_vis_unmasked: Dict[int, np.ndarray] = {}
    for obj_id in anchor_ids:
        mp = masks_dir / f"frame_{anchor_mask_idx:06d}_id_{obj_id}.png"
        if not mp.is_file():
            raise SystemExit(
                f"[infer] anchor frame {anchor_mask_idx} has no mask for id={obj_id}; "
                f"available mask IDs: {mask_ids_in_frame(masks_dir, anchor_mask_idx)}. "
                f"Check that the anchor annotation ID matches a segmented mask ID "
                f"(auto-align re-checks this, but it needs a mask to align to).")
        maskA = read_mask_bin(mp)
        if maskA.shape[:2] != imgA_orig.shape[:2]:
            raise RuntimeError(f"Anchor mask size mismatch for id={obj_id}")
        anchor_masks[obj_id] = maskA

    # Anchor: precompute "other masks" list per id for the collapse skip check above.
    anchor_other_masks_per_id: Dict[int, List[np.ndarray]] = {}
    for obj_id in anchor_ids:
        other_masks: List[np.ndarray] = []
        for oid in ids:
            if oid == obj_id:
                continue
            mp_o = masks_dir / f"frame_{anchor_mask_idx:06d}_id_{oid}.png"
            if mp_o.exists():
                other_masks.append(read_mask_bin(mp_o))
        anchor_other_masks_per_id[obj_id] = other_masks

    for obj_id in anchor_ids:
        maskA = anchor_masks[obj_id]
        imgA_used = imgA_orig.copy()
        if args.blackout_other_ids:
            fa = fill_anchor if args.other_id_fill != "black" else 0.0
            for oid in ids:
                if oid == obj_id:
                    continue
                p_o = masks_dir / f"frame_{anchor_mask_idx:06d}_id_{oid}.png"
                if p_o.exists():
                    blackout_other_except_current(imgA_used, read_mask_bin(p_o), maskA,
                                                  fill_value=fa, fill_img=bg_anchor,
                                                  dilate_px=int(args.blackout_dilate_px))
        # In sync with training: edges are drawn on the 832 canvas after resizing, with width controlled by the same edge_width
        imgA_edge = None

        # ---- Centroid dot on ANCHOR input ----
        # Exactly like training's background.py: the dark dot is drawn on the resized 832 canvas
        # before grayscale conversion, the centroid comes from the INTER_NEAREST-resized mask, and
        # the radius = the training ELOFTR_CENTROID_DOT_RADIUS.
        # Collapsed frames (anchor-time IoU with another id >= threshold or area too small) skip the
        # dot; the decision is still made on original-resolution masks (min_area/IoU thresholds are
        # defined in original-resolution pixels).
        anchor_skip_dot = (
            not cdot_enabled
            or should_skip_centroid_dot(
                maskA,
                anchor_other_masks_per_id[obj_id],
                iou_thr=args.centroid_dot_skip_collapse_iou,
                min_area=args.centroid_dot_skip_min_area,
            )
        )

        imgA_r = cv2.resize(imgA_used, target_size)
        maskA_r0 = None
        if args.draw_edge_input or args.masked_only:
            maskA_r0 = cv2.resize(
                (maskA > 0).astype(np.uint8), target_size, interpolation=cv2.INTER_NEAREST)
        if args.draw_edge_input:
            imgA_r = draw_edge_on_gray(imgA_r, maskA_r0, edge_value=int(args.edge_value),
                                       edge_width=int(args.edge_width))
            imgA_edge = imgA_r
        # store unmasked edge+dot drawn for visualization
        anchor_vis_unmasked[obj_id] = imgA_edge if imgA_edge is not None else imgA_r
        if args.masked_only:
            imgA_r = apply_masked_only(imgA_r, maskA_r0)
        if not anchor_skip_dot:
            maskA_r = cv2.resize(
                (maskA > 0).astype(np.uint8), target_size, interpolation=cv2.INTER_NEAREST
            )
            draw_centroid_dot_on_gray(imgA_r, maskA_r, radius_px=cdot_radius, marker_type=args.centroid_dot_marker)
            if not args.masked_only:
                anchor_vis_unmasked[obj_id] = imgA_r  # vis is isomorphic to the model input (including points in 832 space)
        anchor_inputs[obj_id] = imgA_r

    anchor_geom_u: Dict[int, np.ndarray] = {}
    for obj_id in anchor_ids:
        m_r = cv2.resize((anchor_masks[obj_id] > 0).astype(np.uint8), target_size, interpolation=cv2.INTER_NEAREST)
        kpr = resize_points(kpts_by_id[obj_id], original_size, target_size)
        anchor_geom_u[obj_id] = normalized_offsets_xy(m_r, kpr).astype(np.float32)

    mconf_min_warned = False
    mask_geom_warned = False

    # Chain-constraint state: each instance's per-keypoint result from the previous frame (832 space);
    # the first frame uses the template's anchor keypoints as centers
    # (in single-template mode all instances share the same template point set as the initial value)
    prev_kpts_832: Dict[int, np.ndarray] = {}
    if use_constraint:
        # The chain constraint's initial value must be "this instance's own position in the anchor
        # frame". It used to be unified to kpts_by_id[anchor_ids[0]], which made every ID in per-ID
        # mode and every instance in single-template mode search from the same animal's coordinates,
        # pulling points out of place (they looked scattered).
        if shared_template:
            t_pts = resize_points(kpts_by_id[anchor_ids[0]], original_size, target_size).astype(np.float32)
            m_t = cv2.resize((anchor_masks[anchor_ids[0]] > 0).astype(np.uint8), target_size,
                             interpolation=cv2.INTER_NEAREST)
            ys_t, xs_t = np.nonzero(m_t)
            c_t = np.array([xs_t.mean(), ys_t.mean()], np.float32) if len(xs_t) else np.zeros(2, np.float32)
            off = t_pts - c_t  # offset of the template keypoints relative to the template centroid
            for obj_id in ids:
                init = t_pts.copy()
                mp = masks_dir / f"frame_{anchor_mask_idx:06d}_id_{obj_id}.png"
                if mp.is_file():
                    m_i = cv2.resize((read_mask_bin(mp) > 0).astype(np.uint8), target_size,
                                     interpolation=cv2.INTER_NEAREST)
                    ys_i, xs_i = np.nonzero(m_i)
                    if len(xs_i):
                        init = np.array([xs_i.mean(), ys_i.mean()], np.float32) + off
                init[:, 0] = np.clip(init[:, 0], 0, target_size[0] - 1)
                init[:, 1] = np.clip(init[:, 1], 0, target_size[1] - 1)
                prev_kpts_832[obj_id] = init.astype(np.float32)
        else:
            # Per ID: each ID uses its own anchor as the constraint center
            for obj_id in ids:
                prev_kpts_832[obj_id] = resize_points(
                    kpts_by_id[obj_id], original_size, target_size
                ).astype(np.float32)

    # Background prefetch: read the next frame's original image + that frame's masks for all IDs,
    # overlapping with the current frame's matching computation.
    # Measured on mouse 2048x1536: 27 ms per frame read + 60 ms for 5 masks, which can hide entirely inside GPU time.
    def load_frame_bundle(frame_num: int):
        img_path = None
        for fmt in (f"{frame_num:06d}", f"{frame_num:05d}", str(frame_num)):
            for ext in (".jpg", ".png", ".jpeg"):
                cand = frames_dir / f"{fmt}{ext}"
                if cand.exists():
                    img_path = cand
                    break
            if img_path:
                break
        if img_path is None:
            cand = list(frames_dir.glob(f"{frame_num:06d}.*"))
            cand += list(frames_dir.glob(f"{frame_num:05d}.*"))
            cand += list(frames_dir.glob(f"{frame_num}.*"))
            if not cand:
                return None, {}, -1
            img_path = cand[0]
        img = read_gray(img_path)
        if img.shape[:2] != imgA_orig.shape[:2]:
            return None, {}, -1
        idx = mask_file_index(frame_num, int(args.frame_index_offset), mask_scale)
        masks: Dict[int, np.ndarray] = {}
        for oid in ids:
            mp = masks_dir / f"frame_{idx:06d}_id_{oid}.png"
            if not mp.exists():
                continue
            mm = read_mask_bin(mp)
            if mm.shape[:2] == img.shape[:2]:
                masks[oid] = mm
        return img, masks, idx

    # Edges on the anchor image are constant (the whole video reuses one anchor image), computed once outside the loop
    anchor_vis_base = imgA_orig
    if (args.save_vis or args.save_vis_combined) and args.draw_edge_input:
        anchor_vis_base = imgA_orig.copy()
        for obj_id in ids:
            maskA = anchor_masks.get(obj_id)
            if maskA is not None:
                anchor_vis_base = draw_edge_on_gray(
                    anchor_vis_base, maskA,
                    edge_value=int(args.edge_value), edge_width=int(args.edge_width))

    # Loop over frames B
    step = int(args.step)
    if step == 0:
        raise ValueError("--step must be non-zero")
    # Negative step = reverse traversal (backwards from the template frame); range's stop value must
    # be shifted by 1 accordingly so end_frame is included
    stop = end_frame + (1 if step > 0 else -1)
    frame_seq = [f for f in range(start_frame, stop, step) if f in available]
    prefetch = ThreadPoolExecutor(max_workers=1)
    pending = prefetch.submit(load_frame_bundle, frame_seq[0]) if frame_seq else None

    for k, frameB in enumerate(frame_seq):
        imgB_orig, masks_B_orig_by_id, frameB_mask_idx = pending.result()
        following = frame_seq[k + 1] if k + 1 < len(frame_seq) else None
        pending = prefetch.submit(load_frame_bundle, following) if following is not None else None
        if imgB_orig is None:
            continue

        out_b_tag = output_frame_tag(frameB, mask_scale, int(args.output_frame_offset))

        fill_b = 0.0
        bg_b: Optional[np.ndarray] = None
        if args.blackout_other_ids and args.other_id_fill in ("bg_mean", "bg_image"):
            ub = union_masks_for_ids(masks_dir, frameB_mask_idx, ids)
            fill_b = bg_mean_outside_union(imgB_orig, ub)
            if args.other_id_fill == "bg_image":
                bg_b = background_fill_for(imgB_orig, args.background_path)

        masks_B_r_by_id: Dict[int, np.ndarray] = {
            oid: cv2.resize((mm > 0).astype(np.uint8), target_size, interpolation=cv2.INTER_NEAREST)
            for oid, mm in masks_B_orig_by_id.items()
        }

        combined_mk0 = []
        combined_mk1 = []
        combined_color = []

        # visA/visB are only the drawing canvases for --save_vis / --save_vis_combined. Both switches
        # are off by default, and this block used to run unconditionally on every frame (2 full-image
        # copies + 10 edge draws + 5 mask re-reads, measured at 118 ms/frame on mouse 2048x1536); now
        # it is only built when images are actually saved.
        visA_base = anchor_vis_base if args.draw_edge_input else imgA_orig
        visB_base = imgB_orig
        if (args.save_vis or args.save_vis_combined) and args.draw_edge_input:
            visB_base = imgB_orig.copy()
            for obj_id in ids:
                maskB = masks_B_orig_by_id.get(obj_id)
                if maskB is None:
                    continue
                visB_base = draw_edge_on_gray(
                    visB_base, maskB,
                    edge_value=int(args.edge_value), edge_width=int(args.edge_width))

        for obj_id in ids:
            maskB = masks_B_orig_by_id.get(obj_id)
            if maskB is None:
                continue

            imgB_used = imgB_orig.copy()
            if args.blackout_other_ids:
                fb = fill_b if args.other_id_fill != "black" else 0.0
                for oid in ids:
                    if oid == obj_id:
                        continue
                    p_o = masks_dir / f"frame_{frameB_mask_idx:06d}_id_{oid}.png"
                    if p_o.exists():
                        other_mm = masks_B_orig_by_id.get(oid)
                        if other_mm is None:
                            other_mm = read_mask_bin(p_o)
                        blackout_other_except_current(imgB_used, other_mm, maskB,
                                                      fill_value=fb, fill_img=bg_b,
                                                      dilate_px=int(args.blackout_dilate_px))
            imgB_edge = None

            # ---- Centroid dot on frameB input ----
            # Same as training: the dark dot is drawn on the resized 832 canvas (imgB_r below),
            # before grayscale conversion; collapse/vanish decisions are still made on
            # original-resolution masks.
            frameB_skip_dot = False
            if cdot_enabled:
                other_masks_frameB: List[np.ndarray] = [
                    masks_B_orig_by_id[oid]
                    for oid in ids
                    if oid != obj_id and oid in masks_B_orig_by_id
                ]
                frameB_skip_dot = should_skip_centroid_dot(
                    maskB,
                    other_masks_frameB,
                    iou_thr=args.centroid_dot_skip_collapse_iou,
                    min_area=args.centroid_dot_skip_min_area,
                )

            imgB_r = cv2.resize(imgB_used, target_size)
            maskB_r = cv2.resize((maskB > 0).astype(np.uint8), target_size, interpolation=cv2.INTER_NEAREST)
            if args.draw_edge_input:
                imgB_r = draw_edge_on_gray(imgB_r, maskB_r, edge_value=int(args.edge_value),
                                           edge_width=int(args.edge_width))
                imgB_edge = imgB_r
            if args.masked_only:
                imgB_r = apply_masked_only(imgB_r, maskB_r)
            if cdot_enabled and not frameB_skip_dot:
                draw_centroid_dot_on_gray(imgB_r, maskB_r, radius_px=cdot_radius, marker_type=args.centroid_dot_marker)

            # In single-template mode all instances share the same template (anchor input, keypoints, reference geometry)
            _tmpl = tmpl_of[obj_id]
            kptsA = kpts_by_id[_tmpl]
            kptsA_r = resize_points(kptsA, original_size, target_size)

            img0_t = torch.from_numpy(anchor_inputs[_tmpl]).unsqueeze(0).unsqueeze(0).float().to(device) / 255.0
            img1_t = torch.from_numpy(imgB_r).unsqueeze(0).unsqueeze(0).float().to(device) / 255.0
            kpts0_t = torch.from_numpy(kptsA_r).float().to(device)
            batch = {"image0": img0_t, "image1": img1_t, "keypoints0": [kpts0_t], "keypoints1": [kpts0_t]}
            if use_constraint:
                batch["search_radius_pixel"] = float(args.search_radius_px)
                batch["constraint_keypoints0"] = [
                    torch.from_numpy(prev_kpts_832[obj_id]).float().to(device)
                ]
            if use_mask_constraint:
                # The current instance's mask (832 space, dilated by maskB_dilate) is handed to the
                # matcher to restrict the matching range on the candidate dimension of the
                # coarse/fine conf matrix.
                _mk = dilate_mask(maskB_r, int(args.maskB_dilate))
                batch["match_mask1"] = torch.from_numpy(_mk.astype(np.uint8)).to(device)

            with torch.no_grad():
                with torch.autocast(enabled=bool(config.LOFTR.MP), device_type="cuda"):
                    model.matcher(batch)

            mkpts0 = batch.get("mkpts0_f", None)
            mkpts1 = batch.get("mkpts1_f", None)
            m_bids = batch.get("m_bids", None)
            mconf = batch.get("mconf", None)

            if mkpts1 is None or m_bids is None:
                continue
            m_bids_np = m_bids.detach().cpu().numpy()
            b_mask = m_bids_np == 0
            mk0_np = mkpts0.detach().cpu().numpy()[b_mask].astype(np.float32)
            mk1_np = mkpts1.detach().cpu().numpy()[b_mask].astype(np.float32)

            if mconf is not None:
                mconf_all = mconf.detach().cpu().numpy()[b_mask].astype(np.float32)
            else:
                mconf_all = None

            # Chain update: use the raw fine result (before gating) as the next frame's constraint
            # center; rows correspond one-to-one with gt_kpt_ids; out-of-range/lost keypoints keep
            # the previous frame's center
            if use_constraint:
                gt_kpt_ids_t = batch.get("gt_kpt_ids", None)
                if gt_kpt_ids_t is not None and int(gt_kpt_ids_t.numel()) == int(mk1_np.shape[0]):
                    kpt_ids_np = gt_kpt_ids_t.detach().cpu().numpy().astype(int)
                    new_prev = prev_kpts_832[obj_id].copy()
                    for _r, _k in enumerate(kpt_ids_np):
                        if 0 <= int(_k) < new_prev.shape[0] and np.all(np.isfinite(mk1_np[_r])):
                            new_prev[int(_k)] = mk1_np[_r]
                    prev_kpts_832[obj_id] = new_prev

            n = int(mk0_np.shape[0])
            keep = np.ones(n, dtype=bool)

            if args.always_return:
                # The user requires every keypoint to be returned: skip all gating layers (mconf/maskB/geom/post_clip)
                pass
            else:
                if args.filter_by_maskB:
                    mb = dilate_mask(maskB_r, int(args.maskB_dilate))
                    xs = np.clip(np.round(mk1_np[:, 0]).astype(int), 0, target_size[0] - 1)
                    ys = np.clip(np.round(mk1_np[:, 1]).astype(int), 0, target_size[1] - 1)
                    keep &= mb[ys, xs] > 0

                if args.mconf_min is not None:
                    if mconf_all is None:
                        if not mconf_min_warned:
                            print("[warn] --mconf_min set but mconf not in batch; ignoring mconf threshold")
                            mconf_min_warned = True
                    else:
                        thr = float(args.mconf_min)
                    low = mconf_all < thr
                    if args.mconf_gate == "global":
                        keep &= ~low
                    else:
                        # Only reject low-mconf points that fall onto OTHER ids' mask neighborhood,
                        # which is a proxy for "this id got occluded here".
                        other = np.zeros((target_size[1], target_size[0]), dtype=np.uint8)
                        for oid in ids:
                            if oid == obj_id:
                                continue
                            m = masks_B_r_by_id.get(oid)
                            if m is None:
                                continue
                            other = np.maximum(other, (m > 0).astype(np.uint8))
                        if int(args.mconf_overlap_dilate) > 0:
                            other = dilate_mask(other, int(args.mconf_overlap_dilate))
                        xs_m = np.clip(np.round(mk1_np[:, 0]).astype(int), 0, target_size[0] - 1)
                        ys_m = np.clip(np.round(mk1_np[:, 1]).astype(int), 0, target_size[1] - 1)
                        in_other = other[ys_m, xs_m] > 0
                        if bool(args.mconf_overlap_old):
                            occluded_like = in_other
                        else:
                            # Prefer keeping boundary points on the current id: dilated "other"
                            # can overlap self's strip; only treat as occluded-like if the match
                            # is not on current instance foreground pixels.
                            on_self = maskB_r[ys_m, xs_m] > 0
                            occluded_like = in_other & (~on_self)
                        keep &= (~low) | (~occluded_like)

            if not args.always_return and args.mask_geom_consistency:
                u_ref = anchor_geom_u.get(_tmpl)
                m_self = masks_B_r_by_id.get(obj_id)
                if u_ref is None or u_ref.shape[0] != n:
                    if not mask_geom_warned:
                        print("[warn] --mask_geom_consistency: missing anchor geometry; skipping geom gate")
                        mask_geom_warned = True
                elif m_self is None or not np.any(m_self > 0):
                    keep &= False
                else:
                    m_bin = (m_self > 0).astype(np.uint8)
                    u_b = normalized_offsets_xy(m_bin, mk1_np).astype(np.float32)
                    tau = float(args.mask_geom_tau)
                    if args.mask_geom_mode == "euclidean":
                        geom_ok = np.linalg.norm(u_ref - u_b, axis=1) <= tau
                    else:
                        ra = np.linalg.norm(u_ref, axis=1)
                        rb = np.linalg.norm(u_b, axis=1)
                        geom_ok = np.abs(ra - rb) <= tau
                    keep &= geom_ok

            pred_832 = mk1_np.astype(np.float64)
            pred_832[~keep] = np.nan
            pred_orig = resize_points(pred_832, target_size, original_size)
            if (not args.always_return) and args.filter_by_maskB and bool(args.maskB_post_clip_original):
                mb0 = (maskB > 0).astype(np.uint8)
                h0, w0 = mb0.shape[0], mb0.shape[1]
                for i in range(int(pred_orig.shape[0])):
                    x, y = float(pred_orig[i, 0]), float(pred_orig[i, 1])
                    if np.isnan(x) or np.isnan(y):
                        continue
                    xi = int(np.clip(np.round(x), 0, w0 - 1))
                    yi = int(np.clip(np.round(y), 0, h0 - 1))
                    if mb0[yi, xi] == 0:
                        pred_orig[i, :] = np.nan
            save_xy_txt(out_root / f"id_{obj_id:02d}" / f"frameB_{out_b_tag:06d}_id_{obj_id:02d}_pred.txt", pred_orig)

            # Sidecar: per-anchor-keypoint matching confidence (LoFTR coarse mconf).
            # One float per line, same row order as pred.txt.  Values are kept even
            # for rows where pred is NaN (so callers can re-threshold post-hoc).
            if mconf_all is not None and int(mconf_all.shape[0]) == int(pred_orig.shape[0]):
                conf_path = out_root / f"id_{obj_id:02d}" / f"frameB_{out_b_tag:06d}_id_{obj_id:02d}_mconf.txt"
                conf_path.parent.mkdir(parents=True, exist_ok=True)
                with conf_path.open("w", encoding="utf-8") as _fc:
                    for _c in mconf_all.astype(np.float64).tolist():
                        if np.isfinite(_c):
                            _fc.write(f"{float(_c):.6f}\n")
                        else:
                            _fc.write("nan\n")

            mk0_vis = mk0_np[keep]
            mk1_vis = mk1_np[keep]

            # Visualization (only points passing mask + mconf gates)
            if args.save_vis and args.vis_every and (frameB - start_frame) % int(args.vis_every) == 0:
                visA = cv2.resize(anchor_vis_unmasked[obj_id], target_size)
                visB = cv2.resize(imgB_edge if imgB_edge is not None else imgB_orig, target_size)
                if mconf_all is not None and len(mk1_vis) > 0:
                    conf = mconf_all[keep]
                    alpha = 0.85
                    base = np.array([0.10, 0.60, 0.95], dtype=np.float32) if obj_id == 1 else np.array([0.95, 0.55, 0.15], dtype=np.float32)
                    rgb = base[None, :] * (0.35 + 0.65 * conf.reshape(-1, 1))
                    color = np.concatenate([rgb, np.full((len(conf), 1), alpha, dtype=np.float32)], axis=1)
                elif len(mk1_vis) > 0:
                    color = np.tile(np.array([[1.0, 1.0, 1.0, 0.85]], dtype=np.float32), (len(mk1_vis), 1))
                else:
                    color = np.zeros((0, 4), dtype=np.float32)

                out_dir = out_root / f"id_{obj_id:02d}"
                out_dir.mkdir(parents=True, exist_ok=True)
                vis_path = out_dir / f"match_{out_anchor_tag:06d}_{out_b_tag:06d}_id_{obj_id:02d}.png"
                make_matching_figure(
                    visA,
                    visB,
                    mk0_vis,
                    mk1_vis,
                    color,
                    text=[f"id {obj_id}", f"B {out_b_tag:06d}"],
                    dpi=int(args.vis_dpi),
                    path=vis_path,
                )

                if args.save_vis_combined and len(mk0_vis) > 0:
                    combined_mk0.append(mk0_vis)
                    combined_mk1.append(mk1_vis)
                    combined_color.append(color)

        if args.save_vis and args.save_vis_combined and args.vis_every and (frameB - start_frame) % int(args.vis_every) == 0:
            if combined_mk0:
                mk0_all = np.concatenate(combined_mk0, axis=0)
                mk1_all = np.concatenate(combined_mk1, axis=0)
                col_all = np.concatenate(combined_color, axis=0)
            else:
                mk0_all = np.zeros((0, 2), dtype=np.float32)
                mk1_all = np.zeros((0, 2), dtype=np.float32)
                col_all = np.zeros((0, 4), dtype=np.float32)
            visA = cv2.resize(visA_base, target_size)
            visB = cv2.resize(visB_base, target_size)
            comb_path = out_root / f"match_{out_anchor_tag:06d}_{out_b_tag:06d}_combined.png"
            make_matching_figure(
                visA,
                visB,
                mk0_all,
                mk1_all,
                col_all,
                text=[f"combined {args.ids}", f"B {out_b_tag:06d}"],
                dpi=int(args.vis_dpi),
                path=comb_path,
            )

        print(f"[ok] processed frameB={frameB:06d}")

    prefetch.shutdown(wait=False)


if __name__ == "__main__":
    main()

