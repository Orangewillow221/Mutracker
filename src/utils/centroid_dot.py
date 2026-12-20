"""Utilities for drawing a "centroid marker" on object crops / images.

The dot provides a stable visual anchor for keypoint matching across train / val / inference.
A single switch (DRAW_CENTROID_DOT) should be used consistently in all three stages to avoid
train / test distribution mismatch.

Channel-order contract (IMPORTANT):
    The dot is ALWAYS drawn as a solid BLACK pixel on a COLOR image.  The model input is
    grayscale, but grayscale conversion must happen AFTER drawing, as part of the normal
    image pipeline (the same cvtColor that converts the whole frame):
        train / val : draw black on RGB crop  -> cv2.COLOR_RGB2GRAY
        prepare     : draw black on BGR jpg   -> (material stays color; loader converts)
        inference   : gray frame -> BGR -> draw black -> cv2.COLOR_BGR2GRAY
    Black maps to gray value 0 under both RGB2GRAY and BGR2GRAY, so the final grayscale
    signature is identical across stages.  Never draw a white (255) dot directly on a
    grayscale image: that bypasses the color->gray conversion and creates a train/test
    distribution mismatch.  (Historical note: the dot used to be pure red, mapping to
    gray 76; switching to black improves visibility on light backgrounds.)
"""

from __future__ import annotations

from typing import Optional, Tuple

import cv2
import numpy as np

# Solid black in each channel ordering (identical value; kept separate for clarity).
_DOT_COLOR_BGR = (0, 0, 0)
_DOT_COLOR_RGB = (0, 0, 0)

# Size. Keep FIXED across train/val/inference so the dot has identical visual signature.
_DEFAULT_RADIUS_PX = 4
_DEFAULT_THICKNESS = -1  # filled circle
_DEFAULT_MARKER_TYPE = "circle"

# Mapping from string name -> cv2 marker constant.
# None means "use cv2.circle (filled)".
_MARKER_MAP = {
    "circle": None,
    "cross": cv2.MARKER_CROSS,
    "star": cv2.MARKER_STAR,
    "diamond": cv2.MARKER_DIAMOND,
    "square": cv2.MARKER_SQUARE,
    "tilted_cross": cv2.MARKER_TILTED_CROSS,
}


def _resolve_marker_type(marker_type: str):
    """Validate and resolve a marker type string to a cv2 constant (or None for circle)."""
    key = marker_type.lower().strip()
    if key not in _MARKER_MAP:
        raise ValueError(
            f"Unknown marker_type='{marker_type}'. "
            f"Valid: {list(_MARKER_MAP.keys())}"
        )
    return key, _MARKER_MAP[key]


def _draw_marker(
    img: np.ndarray,
    cx: int,
    cy: int,
    radius_px: int,
    color: Tuple[int, int, int],
    marker_type: str = _DEFAULT_MARKER_TYPE,
) -> None:
    """Draw a marker at (cx, cy). For circle: filled solid. For others: cv2.drawMarker."""
    _, cv_marker = _resolve_marker_type(marker_type)
    r = max(1, int(radius_px))
    if cv_marker is None:
        cv2.circle(img, (cx, cy), r, color, _DEFAULT_THICKNESS, lineType=cv2.LINE_AA)
    else:
        thickness = max(1, r // 2)
        cv2.drawMarker(
            img, (cx, cy), color, cv_marker,
            r * 2, thickness, cv2.LINE_AA,
        )


def _dot_color(img: np.ndarray, is_rgb: bool) -> Tuple[int, int, int]:
    if img.ndim == 2 or img.shape[2] == 1:
        raise ValueError(
            "draw_centroid_dot must be called on a 3-channel color image; "
            "convert grayscale frames to BGR/RGB before drawing so the black dot "
            "passes through the same color->gray conversion as training."
        )
    return _DOT_COLOR_RGB if is_rgb else _DOT_COLOR_BGR


def mask_centroid_xy(mask: np.ndarray) -> Optional[Tuple[float, float]]:
    """Return (cx, cy) in pixel coordinates, guaranteed ON the mask, or None if empty.

    Computes the medoid: the foreground pixel minimizing the sum of Euclidean
    distances to all other foreground pixels. Unlike the geometric centroid
    (mean of coordinates), the medoid always lies on the mask and tracks the
    body's spine midpoint, making it robust to concave (U/C-shaped) masks.
    """
    if mask is None:
        return None
    ys, xs = np.nonzero(mask > 0)
    if len(xs) == 0:
        return None
    pts = np.stack([xs, ys], axis=1).astype(np.float32)
    n = len(pts)
    chunk = 2048
    best_i = 0
    best_d = np.inf
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        d_block = np.sqrt(((pts[s:e, None, :] - pts[None, :, :]) ** 2).sum(-1))
        d_sum = d_block.sum(axis=1)
        j = int(d_sum.argmin())
        if d_sum[j] < best_d:
            best_d = float(d_sum[j])
            best_i = s + j
    return float(pts[best_i, 0]), float(pts[best_i, 1])


def draw_centroid_dot(
    img: np.ndarray,
    mask: Optional[np.ndarray],
    radius_px: int = _DEFAULT_RADIUS_PX,
    is_rgb: bool = False,
    marker_type: str = _DEFAULT_MARKER_TYPE,
) -> bool:
    """Draw a solid red circle at the centroid of ``mask`` on ``img`` (in-place).

    Args:
        img: HxWx3 uint8 image. BGR by default (OpenCV convention); pass is_rgb=True
            for RGB images (e.g. loaded with to_rgb=True). Grayscale input raises.
        mask: HxW uint8 mask (>0 = foreground). If empty, function is a no-op.
        radius_px: circle radius in pixels. Fixed default = 3.
        is_rgb: whether ``img`` uses RGB channel ordering (False = BGR).

    Returns:
        True if dot was actually drawn; False if mask was empty / too small.
    """
    if img is None or mask is None:
        return False
    cx_cy = mask_centroid_xy(mask)
    if cx_cy is None:
        return False
    cx, cy = cx_cy
    icx, icy = int(round(cx)), int(round(cy))
    if not (0 <= icy < img.shape[0] and 0 <= icx < img.shape[1]):
        return False
    color = _dot_color(img, is_rgb)
    _draw_marker(img, icx, icy, radius_px, color, marker_type)
    return True


def draw_centroid_dot_from_xy(
    img: np.ndarray,
    cx: float,
    cy: float,
    radius_px: int = _DEFAULT_RADIUS_PX,
    is_rgb: bool = False,
    marker_type: str = _DEFAULT_MARKER_TYPE,
) -> None:
    """Variant when centroid XY is already known (avoid recomputing mask mean)."""
    icx, icy = int(round(cx)), int(round(cy))
    if not (0 <= icy < img.shape[0] and 0 <= icx < img.shape[1]):
        return
    color = _dot_color(img, is_rgb)
    _draw_marker(img, icx, icy, radius_px, color, marker_type)
