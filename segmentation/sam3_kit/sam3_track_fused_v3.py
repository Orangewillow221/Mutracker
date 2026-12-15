#!/usr/bin/env python3
"""SAM3 fused multi-ID tracking: auto-calibration + early-warning recovery.

Recovery dispatch each frame:
  0) EARLY-WARNING: when max pairwise IoU > EARLY_IOU (0.35) but below
     COLLAPSE_IOU, use last_good_mask to re-prompt both IDs with full
     negatives (other-ID + dish-corner) — catches drift before collapse.
  1) _try_recover_joint — all involved IDs via velocity-centered search
     with last_good_mask protection + full negatives
  2) Pairwise collapse fallback (scheme A style with negatives)
  3) Single-ID vanish fallback (velocity-centered, with negatives)

Frame-0 seeding uses A's negatives (other-ID centroids + dish corners)
with up to 3 retry rounds on leakage.

Usage:
  python sam3_track_fused.py <frames_dir> [masks_dir] [points.json]
Env:
  SAM3_ASSIGN_DIST, SAM3_CLUSTER_IOU, SAM3_RING_DILATE, SAM3_VEL_MAX_DT,
  SAM3_EARLY_IOU (default 0.35), SAM3_COLLAPSE_IOU, SAM3_MAX_INIT_AREA
"""
from __future__ import annotations

import gc
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

import sam3_track_auto_recover as ar
import sam3_fused_recovery as fr
from sam3_overlap_recovery import (
    list_vanished_ids,
    mask_centroid_xy,
    mask_pairwise_iou,
    prune_outputs_from_frame,
    sample_points_from_mask,
    union_masks,
)

# ── Fused-layer thresholds ────────────────────────────────────────────
ASSIGN_DIST = None
CLUSTER_IOU = None
CLUSTER_DIST = None
LINK_IOU = None
OVERSIZE_AREA = None
RING_DILATE = 16
VEL_MAX_DT = 45
BLOB_MIN_COMPACT = None
DIAG = None
EARLY_IOU = 0.35
MAX_INIT_AREA = 3000
MAX_PROMPT_POINTS = 16
RECOVER_SETTLE = 5  # frames to skip detection after a recovery (let propagation stabilize)

# ── v3: relative-collapse recovery (isolated small mask → color-blob completion) ──
REL_COLLAPSE_RATIO = 0.4        # area < 40% of healthy baseline → candidate
REL_COLLAPSE_CONSEC = 3         # require N consecutive frames to fire
GOOD_AREA_RATIO_LOW = 0.5       # last_good area gate lower bound
GOOD_AREA_RATIO_HIGH = 1.5      # last_good area gate upper bound
GOOD_GRAY_MARGIN = 25.0         # last_good gray gate: |mask_gray_med - baseline| <= this
USE_GRAY_GATE = False           # v3.2 experiment: disable gray gate (area gate still on);
                                # gray history is still recorded for blob-search anchor
BLOB_GRAY_MARGIN = 20.0         # blob search threshold margin from animal gray anchor
_rel_collapse_counter = {}      # oid -> consecutive frame count

# ── Early-warning edge tracking: trigger only on rising edge (low→high crossing) ──
# Tracks which pairs are currently "in proximity" (IoU above EARLY_IOU).
# A pair fires early-warning only when it transitions from below to above threshold.
_early_active_pairs = set()  # set of frozenset({id_a, id_b}) currently above threshold


def _env_float(name):
    return float(os.environ[name]) if name in os.environ else None


def _env_int(name):
    return int(os.environ[name]) if name in os.environ else None


def apply_fused_calib(init_masks: dict, rgb) -> None:
    """Derive fused-layer thresholds from scheme B's frame-0 calib."""
    global ASSIGN_DIST, CLUSTER_IOU, CLUSTER_DIST, LINK_IOU
    global OVERSIZE_AREA, RING_DILATE, VEL_MAX_DT, BLOB_MIN_COMPACT, DIAG

    h, w = rgb.shape[:2]
    DIAG = float(np.hypot(w, h))

    major = float(ar.CALIB.major)
    ASSIGN_DIST = _env_float("SAM3_ASSIGN_DIST")
    if ASSIGN_DIST is None:
        ASSIGN_DIST = float(np.clip(1.4 * major, 55.0, min(0.5 * DIAG, ar.BLOB_MAX_SEP)))
    CLUSTER_IOU = _env_float("SAM3_CLUSTER_IOU")
    if CLUSTER_IOU is None:
        CLUSTER_IOU = 0.30
    CLUSTER_DIST = float(ar.MIN_GOOD_SEP)
    LINK_IOU = float(ar.MAX_GOOD_IOU)
    OVERSIZE_AREA = int(ar.MAX_OCC_AREA)
    RING_DILATE = _env_int("SAM3_RING_DILATE")
    if RING_DILATE is None:
        RING_DILATE = int(np.clip(0.15 * major, 10, 24))
    VEL_MAX_DT = _env_int("SAM3_VEL_MAX_DT") or 45
    global EARLY_IOU, MAX_INIT_AREA
    EARLY_IOU = _env_float("SAM3_EARLY_IOU") or 0.35
    MAX_INIT_AREA = _env_int("SAM3_MAX_INIT_AREA") or 3000

    comps = []
    for m in init_masks.values():
        ys, xs = np.where(m > 127)
        if len(xs) < 8:
            continue
        bw = float(xs.max() - xs.min() + 1)
        bh = float(ys.max() - ys.min() + 1)
        comps.append(len(xs) / max(bw * bh, 1.0))
    c0 = float(np.median(comps)) if comps else 0.55
    BLOB_MIN_COMPACT = float(np.clip(0.55 * c0, 0.15, 0.55))

    print(
        f"Calib(fused): assign_dist={ASSIGN_DIST:.0f} cluster_iou={CLUSTER_IOU:.3f} "
        f"cluster_dist={CLUSTER_DIST:.1f} oversize={OVERSIZE_AREA} "
        f"ring_dilate={RING_DILATE} vel_max_dt={VEL_MAX_DT} "
        f"blob_min_compact={BLOB_MIN_COMPACT:.2f} early_iou={EARLY_IOU:.2f}"
    )


# ── A-style helpers: negatives ─────────────────────────────────────────

def _dish_corner_negatives(width, height, m=18.0):
    return np.array(
        [[m, m], [width - 1 - m, m],
         [m, height - 1 - m], [width - 1 - m, height - 1 - m]],
        dtype=np.float32,
    )


def _sample_far_negatives(mask_u8, pos_pts, n=6, min_dist=36.0):
    ys, xs = np.where(mask_u8 > 127)
    if len(xs) == 0:
        return None
    # pos_pts may be an (N,2) point set, but very often it is a [full-frame mask]
    # (uint8/bool with values 0/255). Calling reshape(-1,2) on a full-frame mask would
    # mistake every pixel for a point (550x944 -> 259600 fake points) and blow the
    # (N,P,2) broadcast below up to ~6GB / tens of seconds. Therefore: float arrays are
    # treated as point sets, integer/bool arrays as masks -> use np.where to get real
    # pixel coordinates.
    pa = np.asarray(pos_pts)
    if pa.dtype.kind == "f":
        pos = pa.reshape(-1, 2).astype(np.float32)
    else:
        m = pa if pa.dtype == bool else (pa > 127)
        pys, pxs = np.where(m)
        pos = np.stack([pxs, pys], axis=1).astype(np.float32)
    if len(pos) == 0:
        return None
    cand = np.stack([xs.astype(np.float32), ys.astype(np.float32)], axis=1)
    dmin = np.sqrt(((cand[:, None, :] - pos[None, :, :]) ** 2).sum(-1)).min(axis=1)
    far = cand[dmin >= min_dist]
    if len(far) < n:
        far = cand[dmin >= min_dist * 0.4]
    if len(far) == 0:
        return None
    rng = np.random.default_rng(0)
    if len(far) > n * 40:
        far = far[rng.choice(len(far), n * 40, replace=False)]
    chosen = [far[int(np.argmax(((far - pos.mean(0)) ** 2).sum(1)))]]
    for _ in range(n - 1):
        d = np.sqrt(((far[:, None, :] - np.asarray(chosen)[None, :, :]) ** 2).sum(-1)).min(axis=1)
        chosen.append(far[int(np.argmax(d))])
    return np.asarray(chosen, dtype=np.float32)


def _cap_prompt_points(pts, labels, max_n=MAX_PROMPT_POINTS):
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


def _build_frame0_prompt(target_id, id_points, all_ids, width, height, extra_neg=None):
    """A-style: 3 pos + 1 centroid neg per other ID + 4 dish-corner negs."""
    pos = np.asarray(id_points[target_id], dtype=np.float32)
    parts = [pos]
    labs = [np.ones(len(pos), dtype=np.int32)]
    for oid in all_ids:
        if int(oid) == int(target_id):
            continue
        other = np.asarray(id_points[oid], dtype=np.float32)
        parts.append(other.mean(axis=0, keepdims=True))
        labs.append(np.zeros(1, dtype=np.int32))
    corners = _dish_corner_negatives(width, height)
    parts.append(corners)
    labs.append(np.zeros(len(corners), dtype=np.int32))
    if extra_neg is not None and len(extra_neg):
        extra = np.asarray(extra_neg, dtype=np.float32).reshape(-1, 2)
        parts.append(extra)
        labs.append(np.zeros(len(extra), dtype=np.int32))
    return _cap_prompt_points(np.vstack(parts), np.concatenate(labs))


def _frame0_near_neighbor_fix(
    predictor, inference_state, ar, init_masks, width, height,
):
    """Frame-0 near-neighbor mask fix (runs before frame-0 calibration).

    Initial seeding uses positive points only; if different IDs have masks that are too
    close on frame0 (IoU>=threshold), then for every affected ID: use its own prompt
    points as positives and all nearby IDs' prompt points as negatives to re-segment on
    frame0 (add_new_points clear_old_points=True, directly replacing that ID's
    conditioning points on frame0). Iterate at most N rounds until no near-neighbor pair
    remains.

    Acceptance gate (calibration has not run yet, so relative areas are used and
    TINY_AREA is not relied on):
      new mask area >= max(80, 0.4*old area), and the max IoU against each near neighbor
      is not more than 0.05 above the old value -- this prevents negatives from wiping
      the animal out or from making it more stuck together after the fix.

    Env vars:
      SAM3_FRAME0_FIX=0         disable (enabled by default)
      SAM3_FRAME0_NEAR_IOU      near-neighbor IoU threshold (default EARLY_IOU)
      SAM3_FRAME0_FIX_ROUNDS    max number of rounds (default 3)

    Returns (fixed masks dict, total number of accepted re-segmentations).
    """
    if os.environ.get("SAM3_FRAME0_FIX", "1") not in ("1", "true", "True"):
        print("[frame0-fix] disabled (SAM3_FRAME0_FIX=0)")
        return init_masks, 0
    thr = float(os.environ.get("SAM3_FRAME0_NEAR_IOU", str(EARLY_IOU)))
    max_rounds = max(1, int(os.environ.get("SAM3_FRAME0_FIX_ROUNDS", "3")))

    pts_by_id = {int(k): np.asarray(v, dtype=np.float32)
                 for k, v in ar.id_points.items()}
    masks = {int(k): v for k, v in init_masks.items()}
    ids = sorted(masks)
    n_fixed = 0

    for rnd in range(1, max_rounds + 1):
        pairs = []
        for ii in range(len(ids)):
            for jj in range(ii + 1, len(ids)):
                a, b = ids[ii], ids[jj]
                iou = mask_pairwise_iou(masks[a], masks[b])
                if iou >= thr:
                    pairs.append((a, b, float(iou)))
        if not pairs:
            if rnd == 1:
                print(f"[frame0-fix] all {len(ids)} masks separated "
                      f"(pairwise IoU < {thr:.2f}); no fix needed")
            else:
                print(f"[frame0-fix] converged after {rnd - 1} round(s), "
                      f"{n_fixed} re-prompt(s) accepted")
            break

        near_of = {oid: set() for oid in ids}
        for a, b, _ in pairs:
            near_of[a].add(b)
            near_of[b].add(a)
        print(f"[frame0-fix] round {rnd}: {len(pairs)} near pair(s) "
              f"{[(a, b, round(v, 3)) for a, b, v in pairs]}")

        accepted = 0
        for oid in ids:
            nbrs = near_of.get(oid) or set()
            if not nbrs:
                continue
            pos = pts_by_id[oid]
            neg = np.vstack([pts_by_id[n] for n in sorted(nbrs)])
            pts = np.vstack([pos, neg])
            labs = np.concatenate([
                np.ones(len(pos), dtype=np.int32),
                np.zeros(len(neg), dtype=np.int32),
            ])
            pts, labs = _cap_prompt_points(pts, labs)  # <=16 points, positives take priority

            old = masks[oid]
            old_area = int((old > 127).sum())
            old_max = max(mask_pairwise_iou(old, masks[n]) for n in nbrs)
            rec = ar._add_points(
                predictor, inference_state, ar.ann_frame_idx,
                oid, pts, labs, width, height)
            if rec is None:
                print(f"    [frame0-fix] ID{oid}: reject (empty re-segmentation)")
                continue
            new_area = int((rec > 127).sum())
            new_max = max(mask_pairwise_iou(rec, masks[n]) for n in nbrs)
            min_area = max(80, int(0.4 * old_area))
            if new_area < min_area:
                print(f"    [frame0-fix] ID{oid}: reject (area {old_area}->"
                      f"{new_area} < {min_area}); keep original")
                continue
            if new_max > old_max + 0.05:
                print(f"    [frame0-fix] ID{oid}: reject (near-IoU {old_max:.3f}"
                      f"->{new_max:.3f} worse); keep original")
                continue
            masks[oid] = rec
            ar._save_frame_masks(ar.ann_frame_idx, {oid: rec})
            accepted += 1
            n_fixed += 1
            print(f"    [frame0-fix] ID{oid}: accept (area {old_area}->{new_area}, "
                  f"near-IoU {old_max:.3f}->{new_max:.3f}, "
                  f"{len(neg)} neg pts from IDs {sorted(nbrs)})")

        if accepted == 0:
            print(f"[frame0-fix] no candidate accepted in round {rnd}; stop "
                  f"({n_fixed} re-prompt(s) accepted in total)")
            break

    return masks, n_fixed


def _build_recovery_prompt(
    pos_mask, neg_masks, width, height,
    n_pos=3, n_neg_each=2, add_corners=True, extra_neg=None,
):
    """A-style: pos from mask + neg from other masks + dish corners.
    extra_neg: additional far negatives (from leakage retry)."""
    pos = sample_points_from_mask(pos_mask, n=n_pos, include_farthest=True)
    if pos is None:
        return None, None
    parts = [pos]
    labs = [np.ones(len(pos), dtype=np.int32)]
    for m in neg_masks:
        if m is None or ar._mask_area(m) < 30:
            continue
        neg = sample_points_from_mask(m, n=n_neg_each, include_farthest=True)
        if neg is None:
            continue
        parts.append(neg)
        labs.append(np.zeros(len(neg), dtype=np.int32))
    if add_corners:
        corners = _dish_corner_negatives(width, height)
        parts.append(corners)
        labs.append(np.zeros(len(corners), dtype=np.int32))
    if extra_neg is not None and len(extra_neg):
        extra = np.asarray(extra_neg, dtype=np.float32).reshape(-1, 2)
        parts.append(extra)
        labs.append(np.zeros(len(extra), dtype=np.int32))
    return _cap_prompt_points(np.vstack(parts), np.concatenate(labs))


def _add_points_with_retry(
    predictor, inference_state, frame_idx, oid,
    pos_mask, neg_masks, width, height,
    init_area, max_ratio=3.0,
):
    """Prompt SAM3 with A-style negatives; if mask leaks (>max_ratio×init),
    sample far negatives from the leaked mask and retry (up to 2 rounds).
    Returns (mask, error_str). mask may be None on failure."""
    extra_neg = None
    for _attempt in range(2):
        pts, labs = _build_recovery_prompt(
            pos_mask, neg_masks, width, height,
            n_pos=3, n_neg_each=2, add_corners=True, extra_neg=extra_neg,
        )
        if pts is None:
            return None, "could not sample points"
        rec = ar._add_points(
            predictor, inference_state, frame_idx, oid, pts, labs, width, height
        )
        px = ar._mask_area(rec)
        leak_threshold = max_ratio * init_area
        if px <= leak_threshold:
            return rec, None
        extra = _sample_far_negatives(rec, pos_mask, n=6, min_dist=36.0)
        if extra is None:
            break
        extra_neg = extra if extra_neg is None else np.vstack([extra_neg, extra])
        print(f"    ID{oid}: leak {px}px > {leak_threshold:.0f}, retry with {len(extra_neg)} far negs")
    return rec, None


# ── Motion tracking ──────────────────────────────────────────────────

class MotionState:
    """Track per-ID centroid + velocity; also store last_good_mask + area + step history.

    v3: last_good update is gated by BOTH area and gray-consistency; the healthy
    history (area/gray baselines) only records samples that passed the gates,
    so collapsed or drifted-off-animal masks can never poison the baseline.
    """

    def __init__(self, max_dt=45):
        self.centroids = {}
        self.frames = {}
        self.vel = {}
        self.max_dt = max_dt
        self.last_good_mask = {}
        self.last_good_area = {}
        self.last_good_gray = {}    # oid -> gray median of last accepted mask
        self.area_history = {}      # oid -> recent ACCEPTED areas (healthy only)
        self.gray_history = {}      # oid -> recent ACCEPTED gray medians
        self.step_history = {}      # oid -> list of per-frame step lengths

    def seed(self, oid, cxy, frame_idx, mask=None, gray_med=None):
        self.centroids[int(oid)] = cxy
        self.frames[int(oid)] = int(frame_idx)
        if mask is not None:
            px = int((mask > 127).sum())
            self.last_good_mask[int(oid)] = mask
            self.last_good_area[int(oid)] = px
            self.area_history.setdefault(int(oid), []).append(px)
            if gray_med is not None:
                self.last_good_gray[int(oid)] = float(gray_med)
                self.gray_history.setdefault(int(oid), []).append(float(gray_med))
        self.step_history.setdefault(int(oid), [])

    def healthy_area_baseline(self, oid):
        """Median of recent accepted (healthy) areas; falls back to last_good_area."""
        hist = self.area_history.get(int(oid), [])
        if len(hist) >= 3:
            return float(np.median(hist))
        return self.last_good_area.get(int(oid))

    def healthy_gray_baseline(self, oid):
        """Median of recent accepted gray medians; None if unknown yet."""
        hist = self.gray_history.get(int(oid), [])
        if hist:
            return float(np.median(hist))
        return self.last_good_gray.get(int(oid))

    def update(self, oid, cxy, frame_idx, mask=None, gray_med=None):
        oid = int(oid)
        if mask is not None:
            px = int((mask > 127).sum())
            # v3 gates: reject collapsed / leaked masks (area) AND masks that
            # drifted off the animal onto background (gray-consistency).
            base_a = self.healthy_area_baseline(oid)
            base_g = self.healthy_gray_baseline(oid)
            ok_a = base_a is None or (
                GOOD_AREA_RATIO_LOW * base_a <= px <= GOOD_AREA_RATIO_HIGH * base_a
            )
            ok_g = (not USE_GRAY_GATE) or base_g is None or gray_med is None or (
                abs(float(gray_med) - base_g) <= GOOD_GRAY_MARGIN
            )
            if not (ok_a and ok_g):
                # do not touch last_good / baselines / motion state
                return
            self.last_good_mask[oid] = mask
            self.last_good_area[oid] = px
            if gray_med is not None:
                self.last_good_gray[oid] = float(gray_med)
                self.gray_history.setdefault(oid, []).append(float(gray_med))
                if len(self.gray_history[oid]) > 40:
                    self.gray_history[oid] = self.gray_history[oid][-40:]
            self.area_history.setdefault(oid, []).append(px)
            if len(self.area_history[oid]) > 40:
                self.area_history[oid] = self.area_history[oid][-40:]
        if oid in self.centroids and oid in self.frames:
            dt = max(int(frame_idx) - self.frames[oid], 1)
            self.vel[oid] = (
                (cxy[0] - self.centroids[oid][0]) / dt,
                (cxy[1] - self.centroids[oid][1]) / dt,
            )
            step = float(np.hypot(
                cxy[0] - self.centroids[oid][0],
                cxy[1] - self.centroids[oid][1],
            ))
            self.step_history.setdefault(oid, []).append(step)
            # keep last 30 steps for robust median
            if len(self.step_history[oid]) > 30:
                self.step_history[oid] = self.step_history[oid][-30:]
        self.centroids[oid] = cxy
        self.frames[oid] = int(frame_idx)

    def predict(self, oid, frame_idx, fallback=None):
        oid = int(oid)
        if oid not in self.centroids:
            return fallback
        x, y = self.centroids[oid]
        if oid in self.vel and oid in self.frames:
            dt = min(max(int(frame_idx) - self.frames[oid], 0), self.max_dt)
            return x + self.vel[oid][0] * dt, y + self.vel[oid][1] * dt
        return x, y

    def median_step(self, oid):
        """Return median per-frame step length, or None if <3 samples."""
        steps = self.step_history.get(int(oid), [])
        if len(steps) < 3:
            return None
        return float(np.median(steps))


def _update_motion(obj_id_to_mask: dict, frame_idx: int, motion: MotionState, gray=None) -> None:
    for oid in ar.ALL_IDS:
        m = obj_id_to_mask.get(int(oid))
        if ar._mask_area(m) < ar.TINY_AREA:
            continue
        c = mask_centroid_xy(m)
        if c is None:
            continue
        gray_med = None
        if gray is not None:
            sel = m > 127
            if sel.any():
                gray_med = float(np.median(gray[sel]))
        ok = True
        for o2 in ar.ALL_IDS:
            if int(o2) == int(oid):
                continue
            m2 = obj_id_to_mask.get(int(o2))
            if ar._mask_area(m2) < ar.TINY_AREA:
                continue
            if mask_pairwise_iou(m, m2) >= ar.MAX_GOOD_IOU:
                ok = False
                break
            c2 = mask_centroid_xy(m2)
            if c2 is not None and float(np.hypot(c[0] - c2[0], c[1] - c2[1])) < ar.MIN_GOOD_SEP:
                ok = False
                break
        if ok:
            motion.update(int(oid), c, int(frame_idx), mask=m, gray_med=gray_med)


# ── Anomaly detection (per-ID relative area + step) ──────────────────

AREA_ANOMALY_RATIO = 1.5   # area > 1.5× last_good_area → anomaly
STEP_ANOMALY_RATIO = 3.0   # step > 3.0× median_step → anomaly


def _detect_anomalies(obj_id_to_mask, frame_idx, motion):
    """Detect IDs with abnormal area growth or abnormal displacement.
    Returns (area_anomaly_ids, step_anomaly_ids) as lists of int."""
    area_anom = []
    step_anom = []
    for oid in ar.ALL_IDS:
        m = obj_id_to_mask.get(int(oid))
        px = ar._mask_area(m)
        if px < ar.TINY_AREA:
            continue
        # area anomaly: current area >> last_good_area
        lg_area = motion.last_good_area.get(int(oid))
        if lg_area is not None and lg_area > 0:
            if px > AREA_ANOMALY_RATIO * lg_area:
                area_anom.append(int(oid))
        # step anomaly: current centroid jumped far vs last_good centroid
        c = mask_centroid_xy(m)
        if c is not None:
            lg_c = motion.centroids.get(int(oid))
            if lg_c is not None:
                step = float(np.hypot(c[0] - lg_c[0], c[1] - lg_c[1]))
                med = motion.median_step(int(oid))
                if med is not None and med > 0:
                    if step > STEP_ANOMALY_RATIO * med:
                        step_anom.append(int(oid))
    return area_anom, step_anom


def _try_recover_anomaly(
    predictor, inference_state, frame_idx, obj_id_to_mask,
    anomalous_ids, rgb, width, height,
    motion: MotionState, init_areas: dict,
):
    """Re-prompt anomalous IDs using last_good_mask + A-style negatives + retry.
    Works for 1 or more anomalous IDs (single-ID jump or pairwise swap)."""
    if not anomalous_ids:
        return None, "no anomalous IDs"

    healthy = [
        int(o) for o in ar.ALL_IDS
        if int(o) not in anomalous_ids
        and ar._mask_area(obj_id_to_mask.get(int(o))) >= ar.TINY_AREA
    ]

    new_masks = dict(obj_id_to_mask)
    for oid in sorted(anomalous_ids):
        lg_mask = motion.last_good_mask.get(int(oid))
        if lg_mask is None:
            return None, f"ID{oid}: no last_good_mask"
        neg_masks = [obj_id_to_mask.get(int(o)) for o in healthy]
        ia = init_areas.get(int(oid), ar.CALIB.area_med)
        rec, err = _add_points_with_retry(
            predictor, inference_state, frame_idx, oid,
            lg_mask, neg_masks, width, height, ia,
        )
        if rec is None:
            return None, f"ID{oid}: {err}"
        px = ar._mask_area(rec)
        if px > ar.MAX_LOST_AREA or px < ar.TINY_AREA:
            return None, f"ID{oid} area {px} out of [{ar.TINY_AREA},{ar.MAX_LOST_AREA}]"
        new_masks[oid] = rec

    return new_masks, (
        f"anomaly IDs={sorted(anomalous_ids)} "
        f"last_good re-prompt"
    )


# ── v3: relative-collapse detection (isolated small mask) ────────────

def _detect_relative_collapse(obj_id_to_mask, motion):
    """Detect IDs whose area is much smaller than healthy baseline AND whose
    mask is isolated from all other masks (not adjacent).
    Requires REL_COLLAPSE_CONSEC consecutive frames to fire (anti-jitter).
    Returns list of int IDs that are ready for recovery."""
    global _rel_collapse_counter
    ready = []
    for oid in ar.ALL_IDS:
        oid = int(oid)
        m = obj_id_to_mask.get(oid)
        px = ar._mask_area(m)
        if px < ar.TINY_AREA:
            _rel_collapse_counter[oid] = 0
            continue
        baseline = motion.healthy_area_baseline(oid)
        if baseline is None or baseline <= 0:
            _rel_collapse_counter[oid] = 0
            continue
        if px >= REL_COLLAPSE_RATIO * baseline:
            _rel_collapse_counter[oid] = 0
            continue
        # Isolation check: dilate small mask by RING_DILATE, no intersection
        # with any other healthy mask.
        kernel = np.ones((RING_DILATE * 2 + 1, RING_DILATE * 2 + 1), np.uint8)
        dilated = cv2.dilate(m, kernel, iterations=1)
        isolated = True
        for o2 in ar.ALL_IDS:
            o2 = int(o2)
            if o2 == oid:
                continue
            m2 = obj_id_to_mask.get(o2)
            if ar._mask_area(m2) < ar.TINY_AREA:
                continue
            if np.logical_and(dilated > 127, m2 > 127).any():
                isolated = False
                break
        if not isolated:
            _rel_collapse_counter[oid] = 0
            continue
        cnt = _rel_collapse_counter.get(oid, 0) + 1
        _rel_collapse_counter[oid] = cnt
        if cnt >= REL_COLLAPSE_CONSEC:
            ready.append(oid)
    return ready


# ── v3: relative-collapse recovery via color-blob completion ─────────

def _try_recover_relative_collapse(
    predictor, inference_state, frame_idx, obj_id_to_mask,
    collapsed_id, rgb, width, height,
    motion: MotionState, init_areas: dict,
):
    """Recover an isolated collapsed mask by finding the animal-color blob
    that contains it and re-segmenting the union (small mask + lost part).

    v3.1 color search (2micenew lesson: global GRAY_MAX can sit ABOVE the dish-floor
    gray, merging floor+animals into one giant component; and the tail can be
    BRIGHTER than the body, so no single threshold covers the whole animal):
      1. anchor = gray median of last_good_mask (healthy on-animal reference)
      2. dark animals: threshold = anchor + BLOB_GRAY_MARGIN  → finds the dark BODY
         light animals: threshold = anchor - BLOB_GRAY_MARGIN
      3. subtract ALL other IDs' masks, restrict to dilate(small_mask, ASSIGN_DIST)
      4. connected components → pick component NEAR small_mask (within 0.25*major)
         with area closest to healthy baseline
      5. full_animal = blob ∪ small_mask ; sample positives → SAM3
    """
    oid = int(collapsed_id)
    small_mask = obj_id_to_mask.get(oid)
    if small_mask is None or ar._mask_area(small_mask) < ar.TINY_AREA:
        return None, "no small mask"
    baseline = motion.healthy_area_baseline(oid)
    if baseline is None:
        return None, "no healthy baseline"

    gray = cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY)
    small_bin = small_mask > 127

    # 1. animal gray anchor: the on-animal gray recorded when last_good was
    #    ACCEPTED (do NOT re-evaluate the last_good region on the current frame —
    #    the animal may have moved away, and the region would sample background)
    anchor_med = motion.healthy_gray_baseline(oid)
    if anchor_med is None:
        anchor_med = float(np.median(gray[small_bin]))

    # 2. animal-color mask (dark or light polarity)
    if ar.DARK_OBJECTS:
        thr = anchor_med + BLOB_GRAY_MARGIN
        color_mask = gray <= thr
    else:
        thr = anchor_med - BLOB_GRAY_MARGIN
        color_mask = gray >= thr

    # 3. restrict to search region, remove all other IDs' masks
    k = max(3, int(ASSIGN_DIST))
    search_region = cv2.dilate(small_mask, np.ones((k * 2 + 1, k * 2 + 1), np.uint8))
    color_mask = color_mask & (search_region > 127)
    for o2 in ar.ALL_IDS:
        if int(o2) == oid:
            continue
        m2 = obj_id_to_mask.get(int(o2))
        if m2 is not None:
            color_mask = color_mask & ~(m2 > 127)

    # 4. connected components near the small mask
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        color_mask.astype(np.uint8), connectivity=8
    )
    prox_r = max(3, int(0.25 * ar.CALIB.major))
    prox = cv2.dilate(small_mask, np.ones((prox_r * 2 + 1, prox_r * 2 + 1), np.uint8)) > 0
    area_lo = max(int(0.6 * ar.BLOB_MIN_AREA), ar.TINY_AREA)
    area_hi = ar.BLOB_MAX_AREA
    best_blob = None
    best_score = -1.0
    for i in range(1, n_labels):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < area_lo or area > area_hi:
            continue
        comp = (labels == i)
        # must be near the small mask (touching, or within prox window —
        # the connecting tail may be brighter/darker than the body)
        if not np.logical_and(comp, prox).any():
            continue
        # score: closeness to healthy baseline area
        score = 1.0 - abs(area - baseline) / max(baseline, 1.0)
        if score > best_score:
            best_score = score
            best_blob = comp

    if best_blob is None:
        return None, (
            f"no animal blob near small mask "
            f"(anchor={anchor_med:.0f} thr={thr:.0f} range=[{area_lo},{area_hi}])"
        )

    # 5. lost part = blob minus small mask; full animal = blob ∪ small mask
    lost_part = np.logical_and(best_blob, ~small_bin).astype(np.uint8) * 255
    lost_area = ar._mask_area(lost_part)
    if lost_area < ar.TINY_AREA:
        return None, f"lost part too small ({lost_area}px)"
    full_animal = np.logical_or(best_blob, small_bin).astype(np.uint8) * 255

    # prompt SAM3: positives on full_animal, negatives from other masks
    healthy = [
        int(o) for o in ar.ALL_IDS
        if int(o) != oid and ar._mask_area(obj_id_to_mask.get(int(o))) >= ar.TINY_AREA
    ]
    neg_masks = [obj_id_to_mask.get(int(o)) for o in healthy]
    ia = init_areas.get(oid, int(baseline))
    rec, err = _add_points_with_retry(
        predictor, inference_state, frame_idx, oid,
        full_animal, neg_masks, width, height, ia,
    )
    if rec is None:
        return None, f"sam3 fail: {err}"
    px = ar._mask_area(rec)
    if px > ar.MAX_LOST_AREA or px < ar.TINY_AREA:
        return None, f"area {px} out of [{ar.TINY_AREA},{ar.MAX_LOST_AREA}]"

    new_masks = dict(obj_id_to_mask)
    new_masks[oid] = rec
    return new_masks, (
        f"rel-collapse ID{oid} area {ar._mask_area(small_mask)}->{px} "
        f"(anchor={anchor_med:.0f} thr={thr:.0f} blob={int(best_blob.sum())} "
        f"lost={lost_area} baseline={int(baseline)})"
    )


# ── Layer 0: early-warning (IoU > EARLY_IOU but no collapse yet) ──────

def _try_early_warning(
    predictor, inference_state, frame_idx, obj_id_to_mask,
    pair_a, pair_b, pair_iou, rgb, width, height,
    motion: MotionState, init_areas: dict,
):
    """When IoU > EARLY_IOU but < COLLAPSE_IOU, re-prompt both IDs
    using last_good_mask with full A-style negatives + leakage retry."""
    lg_a = motion.last_good_mask.get(int(pair_a))
    lg_b = motion.last_good_mask.get(int(pair_b))
    if lg_a is None or lg_b is None:
        return None, "no last_good_mask for early-warning pair"

    new_masks = dict(obj_id_to_mask)
    for oid, lg_mask, other_lg in [
        (int(pair_a), lg_a, lg_b),
        (int(pair_b), lg_b, lg_a),
    ]:
        neg_masks = [other_lg]
        for iso in ar.ALL_IDS:
            if int(iso) == int(oid) or int(iso) in (int(pair_a), int(pair_b)):
                continue
            m = obj_id_to_mask.get(int(iso))
            if ar._mask_area(m) >= ar.TINY_AREA:
                neg_masks.append(m)
        ia = init_areas.get(int(oid), ar.CALIB.area_med)
        rec, err = _add_points_with_retry(
            predictor, inference_state, frame_idx, oid,
            lg_mask, neg_masks, width, height, ia,
        )
        if rec is None:
            return None, f"ID{oid}: {err}"
        px = ar._mask_area(rec)
        if px > ar.MAX_LOST_AREA or px < ar.TINY_AREA:
            return None, f"ID{oid} area {px} out of [{ar.TINY_AREA},{ar.MAX_LOST_AREA}]"
        new_masks[oid] = rec

    return new_masks, (
        f"early-warn IoU={pair_iou:.3f} pair=({pair_a},{pair_b}) "
        f"last_good re-prompt"
    )


# ── Layer 1: joint recovery (with last_good protection + negatives) ──

def _try_recover_joint(
    predictor, inference_state, frame_idx, obj_id_to_mask,
    rgb, width, height, motion: MotionState, init_areas: dict,
):
    clusters = fr.cluster_ids(
        obj_id_to_mask, ar.ALL_IDS, ar.TINY_AREA,
        CLUSTER_IOU, CLUSTER_DIST, LINK_IOU,
    )
    multi = [c for c in clusters if len(c) >= 2]
    vanished = list_vanished_ids(obj_id_to_mask, ar.ALL_IDS, ar.TINY_AREA)
    oversized = [
        int(o) for o in ar.ALL_IDS
        if ar._mask_area(obj_id_to_mask.get(int(o))) >= OVERSIZE_AREA
    ]
    involved = set(vanished) | set(oversized)
    for cl in multi:
        involved.update(int(x) for x in cl)
    if not involved:
        return None, "nothing to recover"
    involved = sorted(involved)

    healthy = [
        int(o) for o in ar.ALL_IDS
        if int(o) not in involved and ar._mask_area(obj_id_to_mask.get(int(o))) >= ar.TINY_AREA
    ]
    healthy_masks = [obj_id_to_mask[o] for o in healthy]
    occ_all = union_masks([obj_id_to_mask.get(int(o)) for o in ar.ALL_IDS])
    if occ_all is None:
        return None, "no occupied masks"

    pred = {}
    for oid in involved:
        m_cur = obj_id_to_mask.get(oid)
        cur = mask_centroid_xy(m_cur) if m_cur is not None else None
        pred[oid] = motion.predict(oid, frame_idx, fallback=cur)

    cands = []
    split_handled = set()
    for cl in multi:
        um = union_masks([obj_id_to_mask.get(int(o)) for o in cl])
        if um is None:
            continue
        if ar._mask_area(um) >= OVERSIZE_AREA:
            parts = fr.split_mask_parts(um, k=len(cl), tiny_area=ar.TINY_AREA)
            if len(parts) >= 2:
                cands.extend(parts)
                split_handled.update(int(x) for x in cl)
                continue
        cxy = mask_centroid_xy(um)
        if cxy is not None:
            cands.append(
                {"mask": um, "cx": cxy[0], "cy": cxy[1],
                 "area": ar._mask_area(um), "kind": "collapse"}
            )
    for oid in oversized:
        if oid in split_handled or any(oid in cl for cl in multi):
            continue
        m = obj_id_to_mask.get(oid)
        parts = fr.split_mask_parts(m, k=2, tiny_area=ar.TINY_AREA)
        if len(parts) >= 2:
            cands.extend(parts)
            split_handled.add(oid)
        else:
            cxy = mask_centroid_xy(m)
            if cxy is not None:
                cands.append(
                    {"mask": m, "cx": cxy[0], "cy": cxy[1],
                     "area": ar._mask_area(m), "kind": "oversize"}
                )

    for oid in involved:
        center = pred.get(oid)
        if center is None:
            continue
        blobs = fr.find_lost_blobs_multilayer(
            rgb, occ_all, cands, center,
            min_area=ar.BLOB_MIN_AREA, max_area=ar.BLOB_MAX_AREA,
            min_compact=BLOB_MIN_COMPACT,
            gray_max=ar.GRAY_MAX, gray_min=ar.GRAY_MIN,
            dark_objects=ar.DARK_OBJECTS,
            assign_dist=ASSIGN_DIST, major=ar.CALIB.major, diag=DIAG,
            base_sep=ar.BLOB_MAX_SEP,
        )
        cands.extend(blobs)

    if not cands:
        return None, "no candidates"

    assigned = fr.joint_assign(involved, cands, pred, max_dist=ASSIGN_DIST)
    missing = [i for i in involved if i not in assigned]
    if missing:
        return None, f"joint assign {len(assigned)}/{len(involved)}, missing {missing}"

    new_masks = dict(obj_id_to_mask)
    for oid in involved:
        cand = assigned[oid]
        # ── last_good_mask protection (scheme A) ──
        pos_mask = cand["mask"]
        if cand.get("kind") in ("collapse", "oversize"):
            lg = motion.last_good_mask.get(int(oid))
            if lg is not None and mask_pairwise_iou(lg, pos_mask) >= 0.08:
                pos_mask = lg
        # ── A-style negatives + leakage retry ──
        neg_masks = [assigned[o2]["mask"] for o2 in assigned if o2 != oid]
        for iso in healthy:
            neg_masks.append(obj_id_to_mask.get(int(iso)))
        ia = init_areas.get(int(oid), ar.CALIB.area_med)
        rec, err = _add_points_with_retry(
            predictor, inference_state, frame_idx, oid,
            pos_mask, neg_masks, width, height, ia,
        )
        if rec is None:
            return None, f"ID{oid}: {err}"
        px = ar._mask_area(rec)
        if px > ar.MAX_LOST_AREA or px < ar.TINY_AREA:
            return None, f"ID{oid} area {px} out of [{ar.TINY_AREA},{ar.MAX_LOST_AREA}]"
        new_masks[oid] = rec

    info = (
        f"joint involved={involved} "
        f"assign=" + str({k: (v["kind"], int(v["cx"]), int(v["cy"]))
                         for k, v in sorted(assigned.items())})
    )
    return new_masks, info


# ── Layer 2: pairwise collapse fallback (with negatives) ────────────

def _try_recover_collapse(
    predictor, inference_state, frame_idx, obj_id_to_mask,
    pair_a, pair_b, pair_iou, rgb, width, height,
    motion: MotionState, init_areas: dict,
):
    from sam3_overlap_recovery import pick_lost_mouse_blob, find_lost_mouse_blobs

    m1 = obj_id_to_mask.get(pair_a)
    m2 = obj_id_to_mask.get(pair_b)
    occupied = union_masks([m1, m2])
    if occupied is None:
        return None, "no occupied"
    occ_area = int((occupied > 127).sum())
    if occ_area < ar.MIN_OCC_AREA or occ_area > ar.MAX_OCC_AREA:
        return None, f"occ_area={occ_area} out of [{ar.MIN_OCC_AREA},{ar.MAX_OCC_AREA}]"
    others = union_masks(
        [obj_id_to_mask.get(oid) for oid in ar.ALL_IDS
         if int(oid) not in (int(pair_a), int(pair_b))]
    )
    blob = pick_lost_mouse_blob(
        find_lost_mouse_blobs(
            rgb, occupied,
            min_area=ar.BLOB_MIN_AREA, max_area=ar.BLOB_MAX_AREA,
            min_sep_px=ar.BLOB_MIN_SEP, max_sep_px=ar.BLOB_MAX_SEP,
            gray_max=ar.GRAY_MAX, gray_min=ar.GRAY_MIN,
            dark_objects=ar.DARK_OBJECTS, exclude_mask=others,
        ),
        occupied_mask=occupied, min_sep=ar.BLOB_MIN_SEP,
    )
    if blob is None:
        return None, "no lost blob"
    from sam3_overlap_recovery import assign_keep_and_lost_ids
    occ_xy = mask_centroid_xy(occupied)
    keep_id, lost_id = assign_keep_and_lost_ids(
        motion.centroids, occ_xy, pair_a, pair_b)
    # last_good protection
    pos_keep = blob["mask"]
    lg_keep = motion.last_good_mask.get(int(keep_id))
    if lg_keep is not None and mask_pairwise_iou(lg_keep, pos_keep) >= 0.08:
        pos_keep = lg_keep
    pos_lost = occupied
    lg_lost = motion.last_good_mask.get(int(lost_id))
    if lg_lost is not None and mask_pairwise_iou(lg_lost, pos_lost) >= 0.08:
        pos_lost = lg_lost
    neg_keep = [occupied, motion.last_good_mask.get(int(lost_id))]
    neg_lost = [blob["mask"]]
    for iso in ar.ALL_IDS:
        if int(iso) in (int(keep_id), int(lost_id)):
            continue
        m = obj_id_to_mask.get(int(iso))
        if ar._mask_area(m) >= ar.TINY_AREA:
            neg_keep.append(m)
            neg_lost.append(m)
    ia_keep = init_areas.get(int(keep_id), ar.CALIB.area_med)
    ia_lost = init_areas.get(int(lost_id), ar.CALIB.area_med)
    rec_keep, err_k = _add_points_with_retry(
        predictor, inference_state, frame_idx, keep_id,
        pos_keep, neg_keep, width, height, ia_keep)
    rec_lost, err_l = _add_points_with_retry(
        predictor, inference_state, frame_idx, lost_id,
        pos_lost, neg_lost, width, height, ia_lost)
    if rec_keep is None or rec_lost is None:
        return None, f"sample fail keep={err_k} lost={err_l}"
    keep_px = ar._mask_area(rec_keep)
    lost_px = ar._mask_area(rec_lost)
    if keep_px < ar.TINY_AREA or lost_px < ar.TINY_AREA or lost_px > ar.MAX_LOST_AREA:
        return None, f"area keep={keep_px} lost={lost_px} out of range"
    new_masks = dict(obj_id_to_mask)
    if rec_keep is not None and rec_keep.sum() > 0:
        new_masks[keep_id] = rec_keep
    if rec_lost is not None and rec_lost.sum() > 0:
        new_masks[lost_id] = rec_lost
    return new_masks, f"collapse IoU={pair_iou:.3f} keep=ID{keep_id} lost=ID{lost_id}"


# ── Layer 3: single-ID vanish fallback (with negatives) ──────────────

def _try_recover_vanish(
    predictor, inference_state, frame_idx, obj_id_to_mask,
    lost_id, rgb, width, height,
    motion: MotionState, init_areas: dict,
):
    from sam3_overlap_recovery import pick_lost_mouse_blob, find_lost_mouse_blobs

    present = [
        obj_id_to_mask.get(oid) for oid in ar.ALL_IDS
        if int(oid) != int(lost_id) and ar._mask_area(obj_id_to_mask.get(oid)) >= ar.TINY_AREA
    ]
    occupied = union_masks(present)
    if occupied is None:
        return None, "no present masks"
    search_xy = motion.centroids.get(int(lost_id))
    if search_xy is None:
        search_xy = mask_centroid_xy(occupied)
    blob = pick_lost_mouse_blob(
        find_lost_mouse_blobs(
            rgb, occupied,
            min_area=ar.BLOB_MIN_AREA, max_area=ar.BLOB_MAX_AREA,
            min_sep_px=max(5.0, ar.BLOB_MIN_SEP * 0.5), max_sep_px=ar.BLOB_MAX_SEP,
            gray_max=ar.GRAY_MAX, gray_min=ar.GRAY_MIN,
            dark_objects=ar.DARK_OBJECTS, exclude_mask=None,
            min_dist_from_occ=10.0, search_center=search_xy,
        ),
        occupied_mask=occupied, min_area_ratio=0.35, max_area_ratio=1.60, min_sep=0.0,
    )
    if blob is None:
        return None, "no lost blob"
    pos = blob["mask"]
    lg = motion.last_good_mask.get(int(lost_id))
    if lg is not None and mask_pairwise_iou(lg, pos) >= 0.08:
        pos = lg
    neg_masks = [m for m in present if m is not None]
    ia = init_areas.get(int(lost_id), ar.CALIB.area_med)
    rec, err = _add_points_with_retry(
        predictor, inference_state, frame_idx, lost_id,
        pos, neg_masks, width, height, ia)
    if rec is None:
        return None, f"sample fail: {err}"
    lost_px = ar._mask_area(rec)
    if lost_px > ar.MAX_LOST_AREA or lost_px < ar.TINY_AREA:
        return None, f"area={lost_px} out of [{ar.TINY_AREA},{ar.MAX_LOST_AREA}]"
    new_masks = dict(obj_id_to_mask)
    if rec is not None and rec.sum() > 0:
        new_masks[lost_id] = rec
    return new_masks, f"vanish lost=ID{lost_id} blob={blob['area']} cent=({int(blob['cx'])},{int(blob['cy'])})"


# ── Main ─────────────────────────────────────────────────────────────

def main() -> None:
    print("=" * 60)
    print("SAM3 fused multi-ID (auto-calib + early-warning + A-negatives)")
    print("=" * 60)
    if len(sys.argv) < 2:
        print("Usage: python sam3_track_fused.py <frames_dir> [masks_dir] [points.json]")
        sys.exit(1)

    input_source_path = sys.argv[1]
    if len(sys.argv) > 2:
        ar.per_frame_id_masks_dir = os.path.abspath(sys.argv[2])
        os.makedirs(ar.per_frame_id_masks_dir, exist_ok=True)
        print(f"Mask output: {ar.per_frame_id_masks_dir}")

    points_json = os.environ.get("SAM3_POINTS_JSON", "").strip()
    if len(sys.argv) > 3:
        points_json = sys.argv[3]
    if points_json:
        ar._load_points_json(points_json)
    else:
        print(f"Using built-in default points for IDs {ar.ALL_IDS}")
    print(f"Tracking {len(ar.ALL_IDS)} IDs: {ar.ALL_IDS}")

    frame_files = None
    temp_input_video_path = None
    if os.path.isdir(input_source_path):
        print(f"Input: frame directory {input_source_path}")
        frame_files = ar.collect_frame_files(Path(input_source_path))
        temp_input_video_path = ar.build_temp_video_from_frames(
            Path(input_source_path), ar.fps
        )
        input_video_path = temp_input_video_path
    else:
        input_video_path = input_source_path

    gpu_env = os.environ.get("SAM3_GPU_ID", "0").strip()
    try:
        gpus_to_use = [int(gpu_env)]
    except ValueError:
        gpus_to_use = [0]
    if gpus_to_use[0] >= torch.cuda.device_count():
        gpus_to_use = [0]
    print(f"GPU: {gpus_to_use}")

    cap = cv2.VideoCapture(input_video_path)
    ret, first_frame = cap.read()
    if not ret:
        print("Failed to read first frame")
        sys.exit(1)
    cap.release()
    height, width = first_frame.shape[:2]
    print(f"Size: {width}x{height}")

    predictor = ar.create_predictor_with_cpu_offload(
        checkpoint_path=ar.checkpoint_path, gpus_to_use=gpus_to_use
    )
    inference_state = predictor.init_state(
        video_path=input_video_path,
        offload_video_to_cpu=True,
        offload_state_to_cpu=True,
        async_loading_frames=True,
    )
    print("Inference state ready")
    predictor.clear_all_points_in_video(inference_state)

    # ── Frame-0 seeding: positives only (no negatives, no retry) ──
    print(f"\nSeeding {len(ar.id_points)} IDs on frame {ar.ann_frame_idx} (positives only)...")
    init_masks = {}
    init_areas = {}
    for obj_id, points in sorted(ar.id_points.items(), key=lambda kv: int(kv[0])):
        pts = np.asarray(points, dtype=np.float32)
        labs = np.ones(len(pts), dtype=np.int32)
        rec = ar._add_points(
            predictor, inference_state, ar.ann_frame_idx, obj_id, pts, labs, width, height
        )
        if rec is not None:
            init_masks[int(obj_id)] = rec
            init_areas[int(obj_id)] = ar._mask_area(rec)
            ar._save_frame_masks(ar.ann_frame_idx, {obj_id: rec})
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ── Frame-0 near-neighbor fix: close initial masks → reprompt with
    #    neighbor prompt points as negatives (must run BEFORE calibration) ──
    print("\n[frame0-fix] checking initial mask separation ...")
    init_masks, n_frame0_fixed = _frame0_near_neighbor_fix(
        predictor, inference_state, ar, init_masks, width, height
    )
    init_areas = {int(oid): ar._mask_area(m) for oid, m in init_masks.items()}
    print(f"[frame0-fix] done: {n_frame0_fixed} ID(s) re-segmented on frame 0")

    # Calibration
    ar.apply_calib_from_masks(init_masks, first_frame, ar.ALL_IDS)
    apply_fused_calib(init_masks, first_frame)

    max_track = int(os.environ.get("SAM3_MAX_FRAMES", "0") or "0")
    n_frames = int(inference_state["num_frames"])
    if max_track > 0:
        n_frames = min(n_frames, max_track)
    ar.finalize_temporal_calib(n_frames)
    print(f"\nPropagating {n_frames} frames; fused recovery on {ar.ALL_IDS}")
    print(
        f"Thresh: COLLAPSE_IOU={ar.COLLAPSE_IOU:.3f} EARLY_IOU={EARLY_IOU:.2f} "
        f"MAX_GOOD_IOU={ar.MAX_GOOD_IOU:.3f} TINY={ar.TINY_AREA} "
        f"OCC={ar.MIN_OCC_AREA}-{ar.MAX_OCC_AREA} "
        f"cooldown={ar.RECOVER_COOLDOWN} max_rec={ar.MAX_RECOVERIES} "
        f"dark={ar.DARK_OBJECTS} assign={ASSIGN_DIST:.0f}\n"
        f"v3: rel_collapse_ratio={REL_COLLAPSE_RATIO} consec={REL_COLLAPSE_CONSEC} "
        f"area_gate=[{GOOD_AREA_RATIO_LOW},{GOOD_AREA_RATIO_HIGH}] "
        f"gray_gate={'on ±' + str(int(GOOD_GRAY_MARGIN)) if USE_GRAY_GATE else 'OFF'} "
        f"blob_gray_margin={BLOB_GRAY_MARGIN:.0f}"
    )

    motion = MotionState(max_dt=VEL_MAX_DT)
    gray0 = cv2.cvtColor(first_frame, cv2.COLOR_BGR2GRAY)
    for oid, msk in init_masks.items():
        cxy = mask_centroid_xy(msk)
        if cxy is not None:
            gmed = None
            sel = msk > 127
            if sel.any():
                gmed = float(np.median(gray0[sel]))
            motion.seed(int(oid), cxy, ar.ann_frame_idx, mask=msk, gray_med=gmed)

    outputs_per_frame = {}
    n_recover = 0
    n_early = 0
    cooldown_until = -1
    seg_start = ar.ann_frame_idx

    while seg_start < n_frames:
        recovered = False
        remaining = n_frames - seg_start
        print(f"\nSegment start={seg_start}, remaining={remaining}")
        for frame_idx, obj_ids, _, video_res_masks, _ in predictor.propagate_in_video(
            inference_state,
            start_frame_idx=seg_start,
            max_frame_num_to_track=remaining,
            reverse=False,
            propagate_preflight=True,
        ):
            obj_id_to_mask = {}
            for i, out_obj_id in enumerate(obj_ids):
                mt = video_res_masks[i]
                if hasattr(mt, "detach"):
                    mt = mt.detach()
                mask_uint8 = ar.mask_to_uint8((mt > 0.0).cpu().numpy())
                if mask_uint8.sum() > 0:
                    obj_id_to_mask[int(out_obj_id)] = mask_uint8
            outputs_per_frame[frame_idx] = obj_id_to_mask
            ar._save_frame_masks(frame_idx, obj_id_to_mask)

            rgb = ar._read_rgb(frame_files, frame_idx)
            gray_img = cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY)
            _update_motion(obj_id_to_mask, frame_idx, motion, gray=gray_img)
            max_iou, vanished, collapse_pair = ar._status_summary(obj_id_to_mask)
            collapsed = collapse_pair is not None
            oversized = [
                int(o) for o in ar.ALL_IDS
                if ar._mask_area(obj_id_to_mask.get(int(o))) >= OVERSIZE_AREA
            ]
            has_vanish = len(vanished) > 0

            # ── anomaly detection: per-ID area spike + displacement ──
            area_anom, step_anom = _detect_anomalies(obj_id_to_mask, frame_idx, motion)
            all_anom = sorted(set(area_anom) | set(step_anom))

            # ── v3: relative-collapse detection (isolated small mask) ──
            rel_collapsed = _detect_relative_collapse(obj_id_to_mask, motion)

            need = collapsed or has_vanish or bool(oversized) or bool(all_anom) or bool(rel_collapsed)

            # ── skip detection right after a recovery to let propagation stabilize ──
            if frame_idx - seg_start < RECOVER_SETTLE:
                need = False

            # ── early-warning: trigger only on rising edge (IoU crosses threshold low→high) ──
            early_pair = None
            if not collapsed and not has_vanish and not oversized:
                # scan all pairs, find those above EARLY_IOU
                pairs_above = []
                for i in range(len(ar.ALL_IDS)):
                    a = ar.ALL_IDS[i]
                    for j in range(i + 1, len(ar.ALL_IDS)):
                        b = ar.ALL_IDS[j]
                        iou = mask_pairwise_iou(
                            obj_id_to_mask.get(int(a)),
                            obj_id_to_mask.get(int(b)),
                        )
                        if iou >= EARLY_IOU and iou < ar.COLLAPSE_IOU:
                            pairs_above.append((iou, a, b))
                # update active set and find rising-edge pairs
                current_above = set()
                rising_edge = []
                for iou, a, b in pairs_above:
                    key = frozenset({int(a), int(b)})
                    current_above.add(key)
                    if key not in _early_active_pairs:
                        rising_edge.append((iou, a, b, key))
                # pairs that dropped below threshold → remove from active
                _early_active_pairs.clear()
                _early_active_pairs.update(current_above)
                # fire only on rising edge
                if rising_edge:
                    # pick the highest IoU among newly-rising pairs
                    rising_edge.sort(key=lambda x: x[0], reverse=True)
                    best = rising_edge[0]
                    early_pair = (best[1], best[2], best[0])
                    need = True

            if frame_idx % 50 == 0:
                print(
                    f"  frame {frame_idx}: IDs {sorted(obj_id_to_mask)} "
                    f"maxIoU={max_iou:.3f} vanish={vanished} oversize={oversized}"
                    f"{' COLLAPSE' + str(collapse_pair[:2]) if collapsed else ''}"
                    f"{' EARLY' + str(early_pair[:2]) if early_pair else ''}"
                    f"{' AREA_ANOM' + str(area_anom) if area_anom else ''}"
                    f"{' STEP_ANOM' + str(step_anom) if step_anom else ''}"
                    f"{' REL_COLL' + str(rel_collapsed) if rel_collapsed else ''}"
                )

            cooled = frame_idx < cooldown_until and not has_vanish
            if n_recover >= ar.MAX_RECOVERIES or cooled or not need:
                continue

            new_masks, info = None, None

            # Layer 0: early-warning (last_good re-prompt with negatives).
            if early_pair is not None:
                new_masks, info = _try_early_warning(
                    predictor, inference_state, frame_idx, obj_id_to_mask,
                    early_pair[0], early_pair[1], early_pair[2],
                    rgb, width, height, motion, init_areas,
                )
                if new_masks is None:
                    print(f"  skip early @ {frame_idx}: {info}")

            # Layer 0c: v3 relative-collapse recovery (isolated small mask).
            # Only when NOT collapsed (overlap) — overlap goes through joint split.
            if new_masks is None and rel_collapsed and not collapsed:
                for cid in rel_collapsed:
                    new_masks, info = _try_recover_relative_collapse(
                        predictor, inference_state, frame_idx, obj_id_to_mask,
                        cid, rgb, width, height, motion, init_areas,
                    )
                    if new_masks is not None:
                        break
                    print(f"  skip rel-collapse ID{cid} @ {frame_idx}: {info}")

            # Layer 0b: anomaly recovery (area spike / displacement).
            # Only when NOT collapsed — collapsed should go through joint k-means split.
            if new_masks is None and all_anom and not collapsed:
                new_masks, info = _try_recover_anomaly(
                    predictor, inference_state, frame_idx, obj_id_to_mask,
                    all_anom, rgb, width, height, motion, init_areas,
                )
                if new_masks is None:
                    print(f"  skip anomaly @ {frame_idx}: {info}")

            # Layer 1: joint recovery.
            if new_masks is None and (collapsed or has_vanish or bool(oversized)):
                new_masks, info = _try_recover_joint(
                    predictor, inference_state, frame_idx, obj_id_to_mask,
                    rgb, width, height, motion, init_areas,
                )
                if new_masks is None:
                    print(f"  skip joint @ {frame_idx}: {info}")

            # Layer 2: pairwise collapse fallback.
            if new_masks is None and collapsed:
                pair_a, pair_b, pair_iou = collapse_pair
                new_masks, info = _try_recover_collapse(
                    predictor, inference_state, frame_idx, obj_id_to_mask,
                    pair_a, pair_b, pair_iou, rgb, width, height,
                    motion, init_areas,
                )
                if new_masks is None:
                    print(f"  skip collapse {pair_a}-{pair_b} @ {frame_idx}: {info}")

            # Layer 3: single-ID vanish fallback.
            if new_masks is None and has_vanish:
                def _vanish_priority(lid):
                    lg = motion.centroids.get(int(lid))
                    if lg is None:
                        return 0.0
                    dists = []
                    for oid in ar.ALL_IDS:
                        if int(oid) == int(lid):
                            continue
                        mm = obj_id_to_mask.get(oid)
                        c = mask_centroid_xy(mm) if ar._mask_area(mm) >= ar.TINY_AREA else None
                        if c is not None:
                            dists.append(float(np.hypot(lg[0] - c[0], lg[1] - c[1])))
                    return max(dists) if dists else 0.0

                for lost_id in sorted(vanished, key=_vanish_priority, reverse=True):
                    new_masks, info = _try_recover_vanish(
                        predictor, inference_state, frame_idx, obj_id_to_mask,
                        lost_id, rgb, width, height, motion, init_areas,
                    )
                    if new_masks is not None:
                        break
                    print(f"  skip vanish ID{lost_id} @ {frame_idx}: {info}")

            if new_masks is None:
                cooldown_until = frame_idx + max(3, ar.RECOVER_COOLDOWN // 4)
                continue

            if early_pair is not None:
                tag = "EARLY"
            elif rel_collapsed and not (collapsed or has_vanish or bool(oversized)):
                tag = "REL_COLLAPSE"
            elif all_anom and not (collapsed or has_vanish or bool(oversized)):
                tag = "ANOMALY"
            else:
                tag = "RECOVER"
            print(f"\n  {tag} frame {frame_idx}: {info}")
            outputs_per_frame[frame_idx] = new_masks
            ar._save_frame_masks(frame_idx, new_masks)
            prune_outputs_from_frame(outputs_per_frame, frame_idx + 1)
            _early_active_pairs.clear()  # reset edge tracking after recovery (masks changed)
            _rel_collapse_counter.clear()  # v3: reset collapse counter after recovery
            if early_pair is not None:
                n_early += 1
            n_recover += 1
            cooldown_until = frame_idx + ar.RECOVER_COOLDOWN
            seg_start = frame_idx
            recovered = True
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            break

        if not recovered:
            break

    print(
        f"Done: {len(outputs_per_frame)} frames, recoveries={n_recover} "
        f"(early={n_early}) -> {ar.per_frame_id_masks_dir}"
    )
    if temp_input_video_path and os.path.exists(temp_input_video_path):
        try:
            os.remove(temp_input_video_path)
        except OSError:
            pass
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()


if __name__ == "__main__":
    main()
