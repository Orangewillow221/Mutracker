"""Overlap-aware recovery helpers for SAM3 multi-object fish tracking."""

import os

import cv2
import numpy as np


def mask_pairwise_iou(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    inter = np.logical_and(mask_a > 127, mask_b > 127).sum()
    if inter == 0:
        return 0.0
    union = np.logical_or(mask_a > 127, mask_b > 127).sum()
    return float(inter) / float(union)


def mask_centroid_xy(mask_u8: np.ndarray):
    ys, xs = np.where(mask_u8 > 127)
    if len(xs) == 0:
        return None
    return float(xs.mean()), float(ys.mean())


def sample_points_from_mask(mask_u8: np.ndarray, n: int = 3, include_farthest: bool = True):
    ys, xs = np.where(mask_u8 > 127)
    if len(xs) == 0:
        return None
    cx, cy = float(xs.mean()), float(ys.mean())
    pts = [(cx, cy)]
    dists = (xs - cx) ** 2 + (ys - cy) ** 2
    if include_farthest and n >= 2 and len(xs) > 1:
        far = int(np.argmax(dists))
        pts.append((float(xs[far]), float(ys[far])))
    if n > len(pts) and len(xs) > 2:
        near = int(np.argmin(dists))
        pts.append((float(xs[near]), float(ys[near])))
    return np.array(pts[:n], dtype=np.float32)


def sample_ring_negatives(blob_mask: np.ndarray, n: int = 6, dilate_px: int = 16):
    """Points just outside the blob — stops SAM3 flooding the dark floor."""
    blob = blob_mask > 127 if blob_mask.dtype != bool else blob_mask
    k = np.ones((dilate_px, dilate_px), np.uint8)
    ring = (cv2.dilate(blob.astype(np.uint8), k) > 0) & (~blob)
    ys, xs = np.where(ring)
    if len(xs) < max(3, n):
        return None
    cx, cy = float(xs.mean()), float(ys.mean())
    ang = np.arctan2(ys.astype(np.float32) - cy, xs.astype(np.float32) - cx)
    order = np.argsort(ang)
    step = max(1, len(order) // n)
    pick = order[::step][:n]
    return np.stack([xs[pick].astype(np.float32), ys[pick].astype(np.float32)], axis=1)


def find_mask_conflict_ids(
    outputs_per_frame: dict,
    frame_idx: int,
    target_id: int,
    all_ids,
    iou_thresh: float = 0.35,
):
    frame_masks = outputs_per_frame.get(frame_idx, {})
    conflicts = []
    ids = [int(oid) for oid in sorted(all_ids) if int(oid) in frame_masks]
    for i, a in enumerate(ids):
        for b in ids[i + 1 :]:
            if mask_pairwise_iou(frame_masks[a], frame_masks[b]) < iou_thresh:
                continue
            if a == int(target_id) and b not in conflicts:
                conflicts.append(b)
            elif b == int(target_id) and a not in conflicts:
                conflicts.append(a)
    return conflicts


def find_first_overlap_frame(
    outputs_per_frame: dict,
    id_a: int,
    id_b: int,
    start_frame: int = 0,
    iou_thresh: float = 0.45,
):
    """First frame where two IDs' masks overlap heavily."""
    frames = sorted(outputs_per_frame.keys())
    for f in frames:
        if f < start_frame:
            continue
        masks = outputs_per_frame[f]
        if id_a not in masks or id_b not in masks:
            continue
        if mask_pairwise_iou(masks[id_a], masks[id_b]) >= iou_thresh:
            return int(f)
    return None


def parse_force_partner_map(spec: str) -> dict:
    """Parse '2:4,4:2' -> {2:[4], 4:[2]}. Bare '2,4' => mutual partners."""
    spec = (spec or "").strip()
    if not spec:
        return {}
    out = {}
    if ":" not in spec and "," in spec:
        ids = [int(x) for x in spec.split(",") if x.strip()]
        for i in ids:
            out[i] = [j for j in ids if j != i]
        return out
    for part in spec.split(","):
        part = part.strip()
        if not part or ":" not in part:
            continue
        a, b = part.split(":", 1)
        out.setdefault(int(a), []).append(int(b))
    return out


def append_mask_negative_points(pts, labels, mask_u8):
    sampled = sample_points_from_mask(mask_u8, n=3)
    if sampled is None or len(sampled) == 0:
        return pts, labels
    return (
        np.vstack([pts, sampled]),
        np.concatenate([labels, np.zeros(len(sampled), dtype=np.int32)]),
    )


def append_partner_mask_negatives(
    pts,
    labels,
    outputs_per_frame: dict,
    ref_frame: int,
    recovery_frame: int,
    partner_ids,
    n_neg_per_partner: int = 5,
):
    """Force negatives from partner masks (even when centroids are close)."""
    for oid in partner_ids:
        m = outputs_per_frame.get(recovery_frame, {}).get(int(oid))
        if m is None:
            m = outputs_per_frame.get(ref_frame, {}).get(int(oid))
        if m is not None:
            sampled = sample_points_from_mask(m, n=n_neg_per_partner)
            if sampled is not None and len(sampled) > 0:
                pts = np.vstack([pts, sampled])
                labels = np.concatenate(
                    [labels, np.zeros(len(sampled), dtype=np.int32)]
                )
    return pts, labels


def append_conflict_negative_points(
    pts, labels, outputs_per_frame: dict, recovery_frame: int, conflict_ids
):
    frame_masks = outputs_per_frame.get(recovery_frame, {})
    for oid in conflict_ids:
        m = frame_masks.get(int(oid))
        if m is not None:
            pts, labels = append_mask_negative_points(pts, labels, m)
    return pts, labels


def enrich_recovery_points(
    pts,
    labels,
    outputs_per_frame: dict,
    recovery_frame: int,
    ref_frame: int,
    target_id: int,
    all_ids,
    partner_map: dict,
    iou_thresh: float,
):
    if pts is None or labels is None:
        return pts, labels
    partners = list(partner_map.get(int(target_id), []))
    if partners:
        pts, labels = append_partner_mask_negatives(
            pts, labels, outputs_per_frame, ref_frame, recovery_frame, partners
        )
    conflict_ids = find_mask_conflict_ids(
        outputs_per_frame, recovery_frame, target_id, all_ids, iou_thresh=iou_thresh
    )
    if conflict_ids:
        pts, labels = append_conflict_negative_points(
            pts, labels, outputs_per_frame, recovery_frame, conflict_ids
        )
    return pts, labels


def build_recovery_points_from_masks(
    outputs_per_frame: dict,
    target_id: int,
    all_ids,
    ref_frame: int,
    recovery_frame: int,
    min_neg_dist_px: float = 120.0,
    conflict_ids=None,
    positive_only: bool = False,
):
    ref = outputs_per_frame.get(ref_frame, {})
    if target_id not in ref:
        return None, None
    pos = sample_points_from_mask(ref[target_id], n=3)
    if pos is None:
        return None, None
    if positive_only:
        return pos, np.ones(len(pos), dtype=np.int32)

    tgt_c = mask_centroid_xy(ref[target_id])
    conflict_ids = set(int(x) for x in (conflict_ids or []))
    neg_list = []
    for oid in sorted(all_ids):
        if oid == target_id:
            continue
        m = ref.get(oid)
        if m is None and recovery_frame in outputs_per_frame:
            m = outputs_per_frame[recovery_frame].get(oid)
        if m is None:
            continue
        c = mask_centroid_xy(m)
        if c is None:
            continue
        if tgt_c is not None and int(oid) not in conflict_ids:
            dist = np.hypot(c[0] - tgt_c[0], c[1] - tgt_c[1])
            if dist < min_neg_dist_px:
                continue
        neg_list.append([c[0], c[1]])
    if not neg_list:
        return pos, np.ones(len(pos), dtype=np.int32)
    neg = np.array(neg_list, dtype=np.float32)
    pts = np.vstack([pos, neg])
    labels = np.concatenate(
        [np.ones(len(pos), dtype=np.int32), np.zeros(len(neg), dtype=np.int32)]
    )
    return pts, labels


def prune_outputs_from_frame(outputs_per_frame: dict, start_frame: int) -> None:
    for k in [f for f in outputs_per_frame.keys() if f >= start_frame]:
        del outputs_per_frame[k]


def parse_recovery_stages(spec: str):
    stages = []
    for part in spec.split(";"):
        part = part.strip()
        if not part:
            continue
        toks = part.split(":")
        if len(toks) < 3:
            continue
        frame_idx = int(toks[0])
        ref_idx = int(toks[1])
        ids = [int(x) for x in toks[2].split(",") if x.strip()]
        mode = toks[3].strip() if len(toks) > 3 else "mask"
        stages.append(
            {"frame": frame_idx, "ref": ref_idx, "ids": ids, "use_seed": mode == "seed"}
        )
    stages.sort(key=lambda s: s["frame"])
    return stages


def masks_are_collapsed(mask_a, mask_b, iou_thresh: float = 0.5) -> bool:
    """True when two ID masks cover essentially the same animal."""
    if mask_a is None or mask_b is None:
        return True
    return mask_pairwise_iou(mask_a, mask_b) >= iou_thresh


def _occupied_centroid(occupied: np.ndarray):
    ys, xs = np.where(occupied > 0)
    if len(xs) == 0:
        return None
    return float(xs.mean()), float(ys.mean())


def find_lost_mouse_blobs(
    frame_bgr: np.ndarray,
    occupied_mask: np.ndarray,
    min_area: int = 700,
    max_area: int = 8000,
    min_compact: float = 0.50,
    min_sep_px: float = 70.0,
    max_sep_px: float = 180.0,
    gray_max: float = 88.0,
    gray_min: float = 0.0,
    dark_objects: bool = True,
    exclude_mask=None,
    min_dist_from_occ: float = 35.0,
    search_center=None,
):
    """Find an animal-sized blob not covered by occupied / exclude masks.

    Used after ID collapse: SAM3 often parks both IDs on one animal while the
    other is still visible. No new user clicks — only the current RGB + masks.
    Restricts search to an annulus around the occupied blob (when available).

    exclude_mask: optional union of *other* healthy ID masks (multi-ID) so the
    search cannot steal an already-tracked animal.
    search_center: optional (x, y) override for the annulus center (vanish path).
    """
    if frame_bgr is None or occupied_mask is None:
        return []
    gray = (
        cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        if frame_bgr.ndim == 3
        else frame_bgr
    )
    occ_bin = occupied_mask > 127 if occupied_mask.dtype != bool else occupied_mask
    if search_center is not None:
        occ_c = (float(search_center[0]), float(search_center[1]))
    else:
        occ_c = _occupied_centroid(occ_bin)
    if occ_c is None:
        return []
    h, w = gray.shape
    if dark_objects:
        bed = cv2.morphologyEx(
            (gray > max(float(gray_max) + 10.0, 110.0)).astype(np.uint8),
            cv2.MORPH_CLOSE,
            np.ones((15, 15), np.uint8),
        )
        obj_cand = (gray.astype(np.float32) < float(gray_max)) & (
            gray.astype(np.float32) >= float(gray_min)
        )
    else:
        bed = cv2.morphologyEx(
            (gray < min(float(gray_min) - 10.0, 140.0)).astype(np.uint8),
            cv2.MORPH_CLOSE,
            np.ones((15, 15), np.uint8),
        )
        obj_cand = (gray.astype(np.float32) > float(gray_min)) & (
            gray.astype(np.float32) <= float(gray_max)
        )
    arena = cv2.dilate(bed, np.ones((35, 35), np.uint8)) > 0
    if int(arena.sum()) < int(0.05 * h * w):
        # Fish tanks / uniform bg: fall back to full frame.
        arena = np.ones((h, w), dtype=bool)
    occ = cv2.dilate(occ_bin.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    if exclude_mask is not None:
        ex = exclude_mask > 127 if exclude_mask.dtype != bool else exclude_mask
        occ = occ | (cv2.dilate(ex.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0)
    yy, xx = np.ogrid[:h, :w]
    dist = np.hypot(xx - occ_c[0], yy - occ_c[1])
    cand = obj_cand & arena & ~occ & (dist > float(min_dist_from_occ)) & (
        dist < float(max_sep_px)
    )
    cand = cv2.morphologyEx(
        cand.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)
    )
    n_cc, labels, stats, cents = cv2.connectedComponentsWithStats(cand, 8)
    blobs = []
    for i in range(1, n_cc):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < min_area or area > max_area:
            continue
        ww = int(stats[i, cv2.CC_STAT_WIDTH])
        hh = int(stats[i, cv2.CC_STAT_HEIGHT])
        compact = area / max(1, ww * hh)
        if compact < min_compact:
            continue
        cx, cy = float(cents[i, 0]), float(cents[i, 1])
        sep = float(np.hypot(cx - occ_c[0], cy - occ_c[1]))
        if sep < min_sep_px:
            continue
        blob_mask = (labels == i).astype(np.uint8) * 255
        blobs.append(
            {
                "mask": blob_mask,
                "area": area,
                "cx": cx,
                "cy": cy,
                "compact": compact,
                "sep": sep,
            }
        )
    blobs.sort(key=lambda b: (b["compact"], b["area"]), reverse=True)
    return blobs


def pick_lost_mouse_blob(
    blobs,
    occupied_mask=None,
    min_area_ratio=0.45,
    max_area_ratio=1.35,
    min_sep=0.0,
):
    """Prefer a compact blob whose area matches the occupied (one-animal) mask."""
    occ_area = None
    if occupied_mask is not None:
        occ_area = (
            int((occupied_mask > 127).sum())
            if occupied_mask.dtype != bool
            else int(occupied_mask.sum())
        )
        if occ_area <= 0:
            occ_area = None
    ranked = []
    for b in blobs:
        if float(min_sep) > 0 and float(b.get("sep", 0.0)) < float(min_sep):
            continue
        if occ_area is not None:
            ratio = b["area"] / float(occ_area)
            if ratio < min_area_ratio or ratio > max_area_ratio:
                continue
        ranked.append(b)
    if not ranked:
        return None
    ranked.sort(key=lambda b: (b["compact"], b["area"]), reverse=True)
    return ranked[0]


def assign_keep_and_lost_ids(last_good_centroids: dict, occupied_xy, id_a=1, id_b=2):
    """Keep the ID whose last-good centroid is closer to the occupied blob."""
    ca = last_good_centroids.get(int(id_a))
    cb = last_good_centroids.get(int(id_b))
    if occupied_xy is None or ca is None or cb is None:
        return int(id_a), int(id_b)
    da = float(np.hypot(ca[0] - occupied_xy[0], ca[1] - occupied_xy[1]))
    db = float(np.hypot(cb[0] - occupied_xy[0], cb[1] - occupied_xy[1]))
    if da <= db:
        return int(id_a), int(id_b)
    return int(id_b), int(id_a)


def union_masks(masks) -> np.ndarray:
    """OR-union a list of uint8/bool masks; empty list -> None."""
    out = None
    for m in masks:
        if m is None:
            continue
        b = m > 127 if m.dtype != bool else m
        out = b if out is None else (out | b)
    if out is None:
        return None
    return (out.astype(np.uint8) * 255)


def append_other_id_negatives(pts, labels, obj_id_to_mask: dict, skip_ids, n_per: int = 2):
    """Append negatives sampled from other IDs' masks (multi-ID disambiguation)."""
    if pts is None or labels is None:
        return pts, labels
    skip = {int(x) for x in skip_ids}
    neg_parts = []
    for oid, m in obj_id_to_mask.items():
        if int(oid) in skip or m is None:
            continue
        sampled = sample_points_from_mask(m, n=n_per)
        if sampled is not None and len(sampled) > 0:
            neg_parts.append(sampled)
    if not neg_parts:
        return pts, labels
    neg = np.vstack(neg_parts)
    return (
        np.vstack([pts, neg]),
        np.concatenate([labels, np.zeros(len(neg), dtype=np.int32)]),
    )


def find_worst_collapse_pair(obj_id_to_mask: dict, all_ids, iou_thresh: float):
    """Return (id_a, id_b, iou) for the highest-IoU pair above thresh, or None."""
    best = None
    ids = [int(i) for i in all_ids]
    for i, a in enumerate(ids):
        ma = obj_id_to_mask.get(a)
        if ma is None:
            continue
        for b in ids[i + 1 :]:
            mb = obj_id_to_mask.get(b)
            if mb is None:
                continue
            iou = mask_pairwise_iou(ma, mb)
            if iou < float(iou_thresh):
                continue
            if best is None or iou > best[2]:
                best = (a, b, float(iou))
    return best


def list_vanished_ids(obj_id_to_mask: dict, all_ids, tiny_area: int):
    """IDs whose mask is missing or below tiny_area."""
    out = []
    for oid in all_ids:
        m = obj_id_to_mask.get(int(oid))
        area = 0 if m is None else int((m > 127).sum())
        if area < int(tiny_area):
            out.append(int(oid))
    return out


def build_collapse_recovery_points(
    occupied_mask: np.ndarray,
    lost_blob_mask: np.ndarray,
    n_pos: int = 3,
    n_neg: int = 3,
    clip_ring: bool = False,
    include_farthest: bool = True,
):
    """Positive samples on target region; negatives on the other mouse.

    clip_ring: extra negatives around the positive blob so SAM3 cannot flood
    the dark cage floor (use this for the lost-ID prompt).
    """
    pos = sample_points_from_mask(
        lost_blob_mask, n=n_pos, include_farthest=include_farthest
    )
    if pos is None:
        return None, None
    neg_parts = []
    neg = sample_points_from_mask(occupied_mask, n=n_neg)
    if neg is not None:
        neg_parts.append(neg)
    if clip_ring:
        ring = sample_ring_negatives(lost_blob_mask, n=6, dilate_px=16)
        if ring is not None:
            neg_parts.append(ring)
    if not neg_parts:
        return pos, np.ones(len(pos), dtype=np.int32)
    neg_all = np.vstack(neg_parts)
    pts = np.vstack([pos, neg_all])
    labels = np.concatenate(
        [np.ones(len(pos), dtype=np.int32), np.zeros(len(neg_all), dtype=np.int32)]
    )
    return pts, labels


def auto_overlap_recovery_stages(
    outputs_per_frame: dict,
    pair,
    ref_offset: int = 1,
    iou_thresh: float = 0.45,
):
    """Insert recovery on last good frame before first overlap (e.g. 167 before 168)."""
    id_a, id_b = pair
    overlap_f = find_first_overlap_frame(
        outputs_per_frame, id_a, id_b, start_frame=0, iou_thresh=iou_thresh
    )
    if overlap_f is None or overlap_f <= 0:
        return []
    rec_frame = max(0, overlap_f - ref_offset)
    ref_frame = rec_frame
    return [
        {"frame": rec_frame, "ref": ref_frame, "ids": [id_b], "use_seed": False},
        {"frame": rec_frame, "ref": ref_frame, "ids": [id_a], "use_seed": True},
    ]
