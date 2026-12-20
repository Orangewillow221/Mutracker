"""Fused multi-ID recovery helpers for SAM3 tracking.

Combines (per RECOVERY_METHODS.md fusion plan):
  - scheme B: auto-calibrated annulus blob search, ring negatives, polarity
  - scheme A: velocity extrapolation, union-find ID clustering, k-means mask
    splitting, greedy joint assignment, dish-corner negatives, prompt cap

Pure numpy/OpenCV only — no torch / predictor calls here. The main script
(sam3_track_fused.py) owns calibration values and SAM3 interaction.
"""

from __future__ import annotations

import cv2
import numpy as np

from sam3_overlap_recovery import (
    find_lost_mouse_blobs,
    mask_centroid_xy,
    mask_pairwise_iou,
    sample_points_from_mask,
    sample_ring_negatives,
)


# ---------------------------------------------------------------------------
# Motion state (scheme A velocity extrapolation, made species-agnostic)
# ---------------------------------------------------------------------------
class MotionState:
    """Per-ID last-good centroid + frame + velocity for position prediction."""

    def __init__(self, max_dt: int = 45):
        self.centroids: dict = {}
        self.frames: dict = {}
        self.vel: dict = {}
        self.max_dt = int(max_dt)

    def seed(self, oid: int, xy, frame_idx: int) -> None:
        self.centroids[int(oid)] = (float(xy[0]), float(xy[1]))
        self.frames[int(oid)] = int(frame_idx)

    def update(self, oid: int, xy, frame_idx: int) -> None:
        oid = int(oid)
        if oid in self.centroids and oid in self.frames:
            dt = int(frame_idx) - self.frames[oid]
            if dt > 0:
                self.vel[oid] = (
                    (float(xy[0]) - self.centroids[oid][0]) / dt,
                    (float(xy[1]) - self.centroids[oid][1]) / dt,
                )
        self.centroids[oid] = (float(xy[0]), float(xy[1]))
        self.frames[oid] = int(frame_idx)

    def predict(self, oid: int, frame_idx: int, fallback=None):
        """last-good centroid + velocity * dt (dt clamped); fallback if unseen."""
        oid = int(oid)
        if oid not in self.centroids:
            return fallback
        x, y = self.centroids[oid]
        if oid in self.vel and oid in self.frames:
            dt = min(max(int(frame_idx) - self.frames[oid], 0), self.max_dt)
            vx, vy = self.vel[oid]
            return (x + vx * dt, y + vy * dt)
        return (x, y)


# ---------------------------------------------------------------------------
# Union-find clustering of collapsed / touching IDs (scheme A, parameterized)
# ---------------------------------------------------------------------------
def cluster_ids(
    obj_id_to_mask: dict,
    all_ids,
    tiny_area: int,
    cluster_iou: float,
    cluster_dist: float,
    link_iou: float,
):
    """Group IDs that are locked together (high IoU, or mild IoU + very close)."""
    ids = [
        int(o)
        for o in all_ids
        if obj_id_to_mask.get(int(o)) is not None
        and int((obj_id_to_mask[int(o)] > 127).sum()) >= int(tiny_area)
    ]
    parent = {i: i for i in ids}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    cents = {oid: mask_centroid_xy(obj_id_to_mask[oid]) for oid in ids}
    for i, a in enumerate(ids):
        for b in ids[i + 1 :]:
            iou = mask_pairwise_iou(obj_id_to_mask[a], obj_id_to_mask[b])
            ca, cb = cents[a], cents[b]
            dist = (
                float(np.hypot(ca[0] - cb[0], ca[1] - cb[1]))
                if (ca is not None and cb is not None)
                else 1e9
            )
            if iou >= float(cluster_iou) or (
                iou >= float(link_iou) and dist <= float(cluster_dist)
            ):
                union(a, b)
    groups = {}
    for oid in ids:
        groups.setdefault(find(oid), []).append(oid)
    return list(groups.values())


# ---------------------------------------------------------------------------
# K-means mask splitting (scheme A fallback when blob search cannot separate)
# ---------------------------------------------------------------------------
def split_mask_parts(mask_u8: np.ndarray, k: int, tiny_area: int):
    """Split an oversized fused mask into k spatial parts; returns cand dicts."""
    a = mask_u8 > 127
    ys, xs = np.where(a)
    if len(xs) < 40 or k < 2:
        return []
    pts = np.column_stack([xs.astype(np.float32), ys.astype(np.float32)])
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.5)
    _compact, labels, _centers = cv2.kmeans(
        pts, int(k), None, criteria, 6, cv2.KMEANS_PP_CENTERS
    )
    parts = []
    for i in range(int(k)):
        sel = labels.ravel() == i
        sub = np.zeros_like(mask_u8)
        sub[ys[sel], xs[sel]] = 255
        n, lab, st, _ = cv2.connectedComponentsWithStats(sub)
        if n <= 1:
            continue
        j = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
        mm = (lab == j).astype(np.uint8) * 255
        area = int((mm > 127).sum())
        if area < int(tiny_area):
            continue
        cxy = mask_centroid_xy(mm)
        if cxy is None:
            continue
        parts.append(
            {"mask": mm, "cx": cxy[0], "cy": cxy[1], "area": area, "kind": "split"}
        )
    parts.sort(key=lambda p: -p["area"])
    return parts


# ---------------------------------------------------------------------------
# Greedy joint assignment (scheme A): IDs -> candidate blobs/parts
# ---------------------------------------------------------------------------
def joint_assign(involved_ids, cands, pred_xy: dict, max_dist: float):
    """Greedy nearest-candidate matching; never assigns beyond max_dist."""
    pairs = []
    for oid in involved_ids:
        p = pred_xy.get(int(oid))
        if p is None:
            continue
        for ci, c in enumerate(cands):
            d = float(np.hypot(p[0] - c["cx"], p[1] - c["cy"]))
            pairs.append((d, int(oid), ci))
    pairs.sort()
    assigned = {}
    used_id, used_c = set(), set()
    for d, oid, ci in pairs:
        if oid in used_id or ci in used_c:
            continue
        if d > float(max_dist):
            continue
        assigned[oid] = cands[ci]
        used_id.add(oid)
        used_c.add(ci)
    return assigned


# ---------------------------------------------------------------------------
# Prompt cap (scheme A): SAM3 keeps a limited point budget; positives first
# ---------------------------------------------------------------------------
def cap_prompt_points(pts, labels, max_n: int = 16):
    pts = np.asarray(pts, dtype=np.float32)
    labels = np.asarray(labels, dtype=np.int32)
    if len(pts) <= max_n:
        return pts, labels
    pos = pts[labels == 1]
    neg = pts[labels == 0]
    keep_neg = max(0, max_n - len(pos))
    if len(neg) > keep_neg:
        idx = np.linspace(0, len(neg) - 1, keep_neg).round().astype(int)
        neg = neg[idx]
    if len(pos) + len(neg) > max_n:
        pos = pos[:max_n]
        neg = neg[: max(0, max_n - len(pos))]
    labs = np.concatenate(
        [np.ones(len(pos), dtype=np.int32), np.zeros(len(neg), dtype=np.int32)]
    )
    return (np.vstack([pos, neg]) if len(neg) else pos), labs


# ---------------------------------------------------------------------------
# Arena-aware dish-corner negatives (scheme A, auto-gated)
# ---------------------------------------------------------------------------
def arena_corner_negatives(
    rgb,
    width: int,
    height: int,
    obj_id_to_mask: dict,
    all_ids,
    tiny_area: int,
    gray_max: float,
    gray_min: float,
    dark_objects: bool,
    m: float = 18.0,
):
    """4 inset corner negatives, but only where corners look like background.

    Species-guard: corners must lie on the background side of the gray gate
    (bright outside a dark-object dish, or dark outside a light-object tank),
    and must not sit on any present mask. Returns None when no corner qualifies
    (e.g. rectangular tanks where edges are water like the animals).
    """
    if rgb is None:
        return None
    gray = cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY) if rgb.ndim == 3 else rgb
    corners = [
        (m, m),
        (width - 1 - m, m),
        (m, height - 1 - m),
        (width - 1 - m, height - 1 - m),
    ]
    out = []
    for cx, cy in corners:
        x0 = max(0, int(cx) - 8)
        y0 = max(0, int(cy) - 8)
        patch = gray[y0 : min(height, y0 + 17), x0 : min(width, x0 + 17)]
        if patch.size == 0:
            continue
        med = float(np.median(patch))
        is_bg = med > float(gray_max) if dark_objects else med < float(gray_min)
        if not is_bg:
            continue
        near_mask = False
        for oid in all_ids:
            mk = obj_id_to_mask.get(int(oid))
            if mk is None or int((mk > 127).sum()) < int(tiny_area):
                continue
            bx0 = max(0, int(cx) - 30)
            by0 = max(0, int(cy) - 30)
            if (mk[by0 : min(height, by0 + 61), bx0 : min(width, bx0 + 61)] > 127).any():
                near_mask = True
                break
        if near_mask:
            continue
        out.append([float(cx), float(cy)])
    return np.array(out, dtype=np.float32) if out else None


# ---------------------------------------------------------------------------
# Multi-layer annulus blob search (scheme B + full-frame fallback)
# ---------------------------------------------------------------------------
def _cand_is_duplicate(blob, cands, major: float) -> bool:
    """True if blob overlaps / nearly coincides with an existing candidate."""
    bm = blob["mask"]
    for c in cands:
        if (
            float(np.hypot(blob["cx"] - c["cx"], blob["cy"] - c["cy"]))
            < 0.5 * float(major)
        ):
            return True
        cm = c.get("mask")
        if cm is not None and cm.shape == bm.shape and mask_pairwise_iou(bm, cm) > 0.30:
            return True
    return False


def find_lost_blobs_multilayer(
    rgb,
    occupied_mask,
    existing_cands,
    search_center,
    *,
    min_area: int,
    max_area: int,
    min_compact: float,
    gray_max: float,
    gray_min: float,
    dark_objects: bool,
    assign_dist: float,
    major: float,
    diag: float,
    base_sep: float,
):
    """Annulus search around predicted center; widen ring, then full frame.

    Layer 1: max_sep = base_sep (scheme B calibrated BLOB_MAX_SEP)
    Layer 2: 1.7x that
    Layer 3: frame diagonal (full-frame fallback)
    Stops early once a blob within assign_dist of the predicted center exists.

    Note: min_sep / inner moat are forced to 0 here (unlike scheme B's collapse
    ring). The search center is this ID's velocity-predicted position, so an
    animal that stayed put must be accepted; collision protection comes from
    occupied_mask exclusion (dilated 9px inside find_lost_mouse_blobs), not
    from a ring around the prediction.
    """
    if rgb is None or occupied_mask is None or search_center is None:
        return []
    base = max(120.0, float(base_sep))
    layers = [base, min(float(diag), base * 1.7), float(diag)]
    out = []
    for max_sep in layers:
        blobs = find_lost_mouse_blobs(
            rgb,
            occupied_mask,
            min_area=int(min_area),
            max_area=int(max_area),
            min_compact=float(min_compact),
            min_sep_px=0.0,
            max_sep_px=float(max_sep),
            gray_max=float(gray_max),
            gray_min=float(gray_min),
            dark_objects=bool(dark_objects),
            exclude_mask=None,
            min_dist_from_occ=0.0,
            search_center=(float(search_center[0]), float(search_center[1])),
        )
        for b in blobs:
            if _cand_is_duplicate(b, list(existing_cands) + out, major):
                continue
            cand = dict(b)
            cand.setdefault("kind", "blob")
            out.append(cand)
        hit = any(
            float(np.hypot(b["cx"] - search_center[0], b["cy"] - search_center[1]))
            <= float(assign_dist)
            for b in out
        )
        if hit:
            break
    return out


# ---------------------------------------------------------------------------
# Fused recovery prompt assembly (ring neg + other-ID neg + dish corners)
# ---------------------------------------------------------------------------
def build_fused_recovery_prompt(
    pos_mask: np.ndarray,
    neg_masks,
    *,
    corner_pts=None,
    n_pos: int = 3,
    n_neg_each: int = 2,
    ring_dilate: int = 16,
    max_points: int = 16,
):
    """Positives on target candidate; ring + sibling/healthy masks + corners."""
    pos = sample_points_from_mask(pos_mask, n=n_pos, include_farthest=True)
    if pos is None:
        return None, None
    parts = [pos]
    labs = [np.ones(len(pos), dtype=np.int32)]

    ring = sample_ring_negatives(pos_mask, n=6, dilate_px=int(ring_dilate))
    if ring is not None:
        parts.append(ring)
        labs.append(np.zeros(len(ring), dtype=np.int32))

    for m in neg_masks:
        if m is None:
            continue
        if int((m > 127).sum()) < 30:
            continue
        s = sample_points_from_mask(m, n=n_neg_each)
        if s is not None and len(s) > 0:
            parts.append(s)
            labs.append(np.zeros(len(s), dtype=np.int32))

    if corner_pts is not None and len(corner_pts) > 0:
        corners = np.asarray(corner_pts, dtype=np.float32).reshape(-1, 2)
        parts.append(corners)
        labs.append(np.zeros(len(corners), dtype=np.int32))

    pts = np.vstack(parts)
    labels = np.concatenate(labs)
    return cap_prompt_points(pts, labels, max_n=max_points)
