"""Segmentation mask overlay rendering (in-process implementation).

cv2 is installed in the mutracker_web environment (aligned with cv2 4.12 in the
mutracker pipeline), so the web service renders directly in this process,
avoiding the ~0.3s fixed cost of spawning a subprocess and running
`import cv2` on every request.

Coordinate convention: output images default to the same resolution as the
original frame (max_width=0). The annotation/correction views map click
coordinates against `img.naturalWidth`, so they must **never** be given
max_width; thumbnails may only be used for read-only previews.
"""
from __future__ import annotations

import cv2
import numpy as np

# BGR palette, one-to-one with the frontend ID_COLORS (annotation points share the mask color)
PALETTE = [
    (68, 68, 239), (246, 130, 59), (94, 197, 34), (8, 179, 234),
    (247, 85, 168), (22, 115, 249), (166, 184, 20), (153, 72, 236),
    (241, 102, 99), (22, 204, 132),
]


def render_overlay(frame_path: str, mask_paths: list[str], ids: list[str],
                   alpha: float, max_width: int = 0,
                   video: str = "", filename: str = "") -> bytes:
    """Blend all ID masks of one frame onto the original image and return PNG bytes.

    When max_width > 0, the image and masks are first downscaled to that width
    (for read-only previews).
    """
    img = cv2.imread(frame_path)
    if img is None:
        raise RuntimeError(f"Failed to read frame: {frame_path}")

    # Downscale the image to the target width first so masks follow; contours and
    # text are drawn at the target resolution
    if max_width and img.shape[1] > max_width:
        nh = max(1, int(round(img.shape[0] * max_width / img.shape[1])))
        img = cv2.resize(img, (max_width, nh), interpolation=cv2.INTER_AREA)

    # Draw all masks onto one color layer first, then blend only the mask pixels:
    # the background stays untouched (no darkening); alpha only controls mask opacity.
    # (Blending each mask back into the same image with addWeighted multiplied the
    # background brightness by (1-alpha)^N-ids, making the whole frame black)
    colored = np.zeros_like(img)
    union = np.zeros(img.shape[:2], dtype=np.uint8)
    for i, mp in enumerate(mask_paths):
        # Pick the color by real ID (matching frontend idColor(id)=(id-1)%N) so
        # colors do not shift when some ID is missing
        try:
            cidx = (int(ids[i]) - 1) % len(PALETTE)
        except (ValueError, IndexError):
            cidx = i % len(PALETTE)
        m = cv2.imread(mp, cv2.IMREAD_GRAYSCALE)
        if m is None:
            continue
        if max_width and m.shape[1] != img.shape[1]:
            m = cv2.resize(m, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_AREA)
        if m.shape[:2] != img.shape[:2]:
            m = cv2.resize(m, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
        _, bm = cv2.threshold(m, 127, 255, cv2.THRESH_BINARY)
        if not bm.any():
            continue
        colored[bm > 0] = PALETTE[cidx]
        union = cv2.bitwise_or(union, bm)

    overlay = img.copy()
    if union.any():
        sel = union > 0
        overlay[sel] = cv2.addWeighted(img, 1 - alpha, colored, alpha, 0)[sel]

    cnts, _ = cv2.findContours(union, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, cnts, -1, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(overlay, f"{video}  {filename}  n={len(mask_paths)}",
                (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.putText(overlay, ' '.join(ids), (8, 42),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)

    # Thumbnails use a slightly higher PNG compression level (~40% less transfer);
    # the full-size path keeps default params so output is byte-identical to the
    # existing implementation.
    if max_width:
        ok, buf = cv2.imencode('.png', overlay, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    else:
        ok, buf = cv2.imencode('.png', overlay)
    if not ok:
        raise RuntimeError("PNG encoding failed")
    return buf.tobytes()
