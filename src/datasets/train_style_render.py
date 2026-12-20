"""Render test frames with SAM3 mask + training-style black outline (findContours)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np

from src.datasets.background import draw_object_outline_gray


def resolve_mask_path(mask_dir: Path, stem: int) -> Optional[Path]:
    """Resolve SAM3 mask for sparse stem, e.g. 000004_mask.png."""
    candidates = [
        mask_dir / f"{stem:06d}_mask.png",
        mask_dir / f"{stem}_mask.png",
        mask_dir / f"frame_{stem:06d}_mask.png",
    ]
    for p in candidates:
        if p.is_file():
            return p
    return None


def _resize_image_keypoints(img_gray, kpts, target_size):
    original_size = (img_gray.shape[1], img_gray.shape[0])
    scale_x = target_size[0] / original_size[0]
    scale_y = target_size[1] / original_size[1]
    if max(scale_x, scale_y) < 1.0:
        interp = cv2.INTER_AREA
    elif min(scale_x, scale_y) > 1.0:
        interp = cv2.INTER_CUBIC
    else:
        interp = cv2.INTER_LINEAR
    img_resized = cv2.resize(img_gray, target_size, interpolation=interp)
    kpts_resized = kpts.copy()
    kpts_resized[:, 0] *= scale_x
    kpts_resized[:, 1] *= scale_y
    return img_resized, kpts_resized, original_size


def render_train_style_frame(
    image_gray: np.ndarray,
    keypoints: np.ndarray,
    mask_dir: Path,
    sparse_stem: int,
    target_size: Tuple[int, int] = (832, 832),
    outline_thickness: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, Tuple[int, int]]:
    """SAM3 mask + findContours black outline on native image, then resize.

    Matches training ``draw_object_outline`` and multimouse inference style.
    Width defaults to ``ELOFTR_EDGE_WIDTH`` so training, inference and evaluation
    share a single parameter (project.yaml ``inference.edge_width``).
    RMSE is reported in resized train-style 832 space (GT transformed accordingly).
    """
    if outline_thickness is None:
        outline_thickness = int(os.environ.get("ELOFTR_EDGE_WIDTH", "2"))
    mask_path = resolve_mask_path(mask_dir, sparse_stem)
    if mask_path is None:
        raise FileNotFoundError(
            f"Missing SAM3 mask for stem={sparse_stem} under {mask_dir}"
        )

    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise RuntimeError(f"Failed to read mask: {mask_path}")
    if mask.shape[:2] != image_gray.shape[:2]:
        mask = cv2.resize(
            mask, (image_gray.shape[1], image_gray.shape[0]), interpolation=cv2.INTER_NEAREST
        )
        _, mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)

    outlined = draw_object_outline_gray(
        image_gray,
        mask,
        outline_color=(0, 0, 0),
        outline_thickness=outline_thickness,
    )
    kpts_native = keypoints.astype(np.float32).copy()
    img_resized, kpts_resized, original_size = _resize_image_keypoints(
        outlined, kpts_native, target_size
    )
    tw, th = target_size
    return img_resized, kpts_resized, (tw, th)
