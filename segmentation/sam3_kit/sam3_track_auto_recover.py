#!/usr/bin/env python3
"""SAM3 auto-recover tracking: user only supplies ID positive points.

Minimal input:
  - frames directory
  - points.json with positive clicks per ID on frame 0
    {
      "ann_frame_idx": 0,
      "id_points": { "1": [[x,y], ...], "2": [[x,y], ...], ... }
    }
    (also accepts sam3_mouse_points / mouse_points / worm_points)

Everything else is inferred from successful frame-0 masks + clip length:
  area / sep / gray polarity, collapse & good IoU gates, recover cooldown & budget.
  No species hand-tuned defaults — calib must succeed (or explicit SAM3_* env overrides).

Collapse / vanish recovery supports N IDs (>=2):
  - worst pairwise IoU collapse first
  - single-ID vanish next
  - other healthy masks are excluded from lost-blob search

Usage:
  python sam3_track_auto_recover.py <frames_dir> [masks_dir] [points.json]
Env:
  SAM3_GPU_ID, SAM3_MAX_FRAMES, SAM3_FPS
  optional overrides only if set: SAM3_COLLAPSE_IOU, SAM3_MAX_GOOD_IOU,
  SAM3_MAX_RECOVERIES, SAM3_RECOVER_COOLDOWN
"""
from __future__ import annotations

import gc
import json
import os
import sys
import tempfile
import uuid
from pathlib import Path

import cv2
import numpy as np
import torch

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

from sam3_overlap_recovery import (
    append_other_id_negatives,
    assign_keep_and_lost_ids,
    build_collapse_recovery_points,
    find_lost_mouse_blobs,
    find_worst_collapse_pair,
    list_vanished_ids,
    mask_centroid_xy,
    mask_pairwise_iou,
    pick_lost_mouse_blob,
    prune_outputs_from_frame,
    sample_points_from_mask,
    union_masks,
)
from sam3.model_builder import build_sam3_video_model

# Checkpoint resolution: the whole project goes through checkpoint_resolver, sharing
# the same priority order with the GUI
# (SAM3_CHECKPOINT env var -> <repo>/checkpoints/sam3.pt -> modelscope cache)
from checkpoint_resolver import resolve_sam3_ckpt
checkpoint_path = str(resolve_sam3_ckpt()[0])
fps = int(os.environ.get("SAM3_FPS", "50"))
ann_frame_idx = 0
save_per_frame_id_masks = True
per_frame_id_masks_dir = "."

# Default: previous 7-fish initial positives (frame 0). Override via points.json.
id_points = {
    1: np.array([[53, 209], [51, 187], [52, 162]], dtype=np.float32),
    2: np.array([[59, 146], [79, 163], [105, 187]], dtype=np.float32),
    3: np.array([[98, 118], [121, 122], [159, 132]], dtype=np.float32),
    4: np.array([[120, 229], [141, 216], [152, 182]], dtype=np.float32),
    5: np.array([[180, 277], [178, 253], [183, 222]], dtype=np.float32),
    6: np.array([[164, 361], [140, 352], [102, 339]], dtype=np.float32),
    7: np.array([[321, 392], [340, 377], [365, 359]], dtype=np.float32),
}
ALL_IDS = sorted(id_points)

# All recovery thresholds start unset; filled by apply_calib_from_masks / finalize_temporal_calib.
COLLAPSE_IOU = None
MAX_RECOVERIES = None
RECOVER_COOLDOWN = None
MIN_OCC_AREA = None
MAX_OCC_AREA = None
MAX_LOST_AREA = None
TINY_AREA = None
MIN_GOOD_SEP = None
MAX_GOOD_IOU = None
BLOB_MIN_AREA = None
BLOB_MAX_AREA = None
BLOB_MAX_SEP = None
GRAY_MAX = None
GRAY_MIN = None
BLOB_MIN_SEP = None
DARK_OBJECTS = None

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


class Frame0Calib:
    area_med = None
    major = None
    iou0 = None
    sep0 = None
    dark_objects = None
    ready = False


CALIB = Frame0Calib()


def _env_override_float(name: str):
    if name not in os.environ:
        return None
    return float(os.environ[name])


def _env_override_int(name: str):
    if name not in os.environ:
        return None
    return int(os.environ[name])


def apply_calib_from_masks(id_to_mask: dict, rgb, all_ids) -> None:
    """Infer ALL recovery thresholds from successful frame-0 masks."""
    global TINY_AREA, MIN_OCC_AREA, MAX_OCC_AREA, MAX_LOST_AREA
    global BLOB_MIN_AREA, BLOB_MAX_AREA, BLOB_MAX_SEP, GRAY_MAX, GRAY_MIN
    global MIN_GOOD_SEP, BLOB_MIN_SEP
    global DARK_OBJECTS, MAX_GOOD_IOU, COLLAPSE_IOU, RECOVER_COOLDOWN

    gray = cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY) if rgb is not None and rgb.ndim == 3 else rgb
    areas, obj_grays, majors, centroids = [], [], [], {}
    union = None
    for oid in all_ids:
        m = id_to_mask.get(int(oid))
        if m is None:
            continue
        a = m > 127
        area = int(a.sum())
        if area < 50:
            continue
        areas.append(area)
        union = a if union is None else (union | a)
        if gray is not None:
            obj_grays.append(float(gray[a].mean()))
        ys, xs = np.where(a)
        if len(xs) >= 8:
            rw, rh = cv2.minAreaRect(np.column_stack([xs, ys]).astype(np.float32))[1]
            majors.append(float(max(rw, rh)))
        cxy = mask_centroid_xy(m)
        if cxy is not None:
            centroids[int(oid)] = cxy
    if not areas:
        raise RuntimeError("Frame-0 calib failed: no valid masks from positive points")

    med = float(np.median(areas))
    major = float(np.median(majors)) if majors else max(20.0, med ** 0.5)
    CALIB.area_med = med
    CALIB.major = major

    # Pairwise geometry across all seeded IDs (median IoU + median nearest-neighbor sep).
    ids_ok = [int(i) for i in all_ids if int(i) in centroids and id_to_mask.get(int(i)) is not None]
    pair_ious, nn_seps = [], []
    for i, ia in enumerate(ids_ok):
        seps_all = []
        for j, ib in enumerate(ids_ok):
            if ia == ib:
                continue
            ca, cb = centroids[ia], centroids[ib]
            seps_all.append(float(np.hypot(ca[0] - cb[0], ca[1] - cb[1])))
            if j > i:
                pair_ious.append(float(mask_pairwise_iou(id_to_mask[ia], id_to_mask[ib])))
        if seps_all:
            nn_seps.append(min(seps_all))
    iou0 = float(np.median(pair_ious)) if pair_ious else 0.0
    sep0 = float(np.median(nn_seps)) if nn_seps else float(major)
    CALIB.iou0 = iou0
    CALIB.sep0 = sep0

    # Area gates — scale with median animal area.
    TINY_AREA = max(80, int(0.133 * med))
    MIN_OCC_AREA = max(120, int(0.60 * med))
    MAX_OCC_AREA = int(2.00 * med)
    MAX_LOST_AREA = int(2.67 * med)
    BLOB_MIN_AREA = max(80, int(0.45 * med))
    BLOB_MAX_AREA = int(2.67 * med)

    # Separation: body-scale near gates; far gate covers most of the frame (multi-ID tanks).
    MIN_GOOD_SEP = float(np.clip(0.25 * major, 20.0, 60.0))
    BLOB_MIN_SEP = float(np.clip(0.18 * major, 15.0, 45.0))
    if rgb is not None:
        h, w = rgb.shape[:2]
        diag = float(np.hypot(w, h))
    else:
        diag = max(400.0, 8.0 * major)
    BLOB_MAX_SEP = float(
        _env_override_float("SAM3_BLOB_MAX_SEP")
        if "SAM3_BLOB_MAX_SEP" in os.environ
        else np.clip(max(3.5 * sep0, 0.55 * diag), 120.0, diag)
    )

    # IoU: collapse only on strong lock (mild contact → wait / use vanish path).
    max_good = float(np.clip(iou0 + 0.04, 0.02, 0.12))
    collapse = float(np.clip(0.70 + 0.15 * (1.0 - min(iou0, 0.3)), 0.70, 0.85))
    MAX_GOOD_IOU = _env_override_float("SAM3_MAX_GOOD_IOU")
    if MAX_GOOD_IOU is None:
        MAX_GOOD_IOU = max_good
    COLLAPSE_IOU = _env_override_float("SAM3_COLLAPSE_IOU")
    if COLLAPSE_IOU is None:
        COLLAPSE_IOU = collapse

    RECOVER_COOLDOWN = _env_override_int("SAM3_RECOVER_COOLDOWN")
    if RECOVER_COOLDOWN is None:
        RECOVER_COOLDOWN = int(np.clip(0.10 * major, 15, 30))

    if gray is not None and union is not None and obj_grays:
        bg = gray[~union]
        bg_med = float(np.median(bg)) if bg.size else 128.0
        obj_med = float(np.median(obj_grays))
        DARK_OBJECTS = bool(obj_med < bg_med)
        CALIB.dark_objects = DARK_OBJECTS
        if DARK_OBJECTS:
            GRAY_MAX = float(obj_med + max(35.0, 0.85 * max(bg_med - obj_med, 0.0)))
            GRAY_MIN = 0.0
        else:
            GRAY_MIN = float(obj_med - max(35.0, 0.85 * max(obj_med - bg_med, 0.0)))
            GRAY_MAX = 255.0
        polarity = "dark-on-light" if DARK_OBJECTS else "light-on-dark"
        print(f"Calib polarity: {polarity} (obj_gray={obj_med:.1f}, bg_gray={bg_med:.1f})")
    else:
        DARK_OBJECTS = True
        CALIB.dark_objects = True
        GRAY_MAX = float(np.median(obj_grays) + 40.0) if obj_grays else 110.0
        GRAY_MIN = 0.0

    CALIB.ready = True
    print(
        f"Calib(from frame-0): n_ids={len(all_ids)} area_med={med:.0f} major={major:.1f} "
        f"iou0={iou0:.4f} sep0={sep0:.1f} "
        f"tiny={TINY_AREA} occ={MIN_OCC_AREA}-{MAX_OCC_AREA} max_lost={MAX_LOST_AREA} "
        f"blob={BLOB_MIN_AREA}-{BLOB_MAX_AREA} max_sep={BLOB_MAX_SEP:.1f} "
        f"gray_max={GRAY_MAX:.1f} gray_min={GRAY_MIN:.1f} "
        f"good_sep={MIN_GOOD_SEP:.1f} blob_sep={BLOB_MIN_SEP:.1f} "
        f"good_iou<{MAX_GOOD_IOU:.3f} collapse_iou>={COLLAPSE_IOU:.3f} "
        f"cooldown~{RECOVER_COOLDOWN}"
    )


def finalize_temporal_calib(n_frames: int) -> None:
    """Set recover budget from clip length (and optional env override)."""
    global MAX_RECOVERIES, RECOVER_COOLDOWN
    if RECOVER_COOLDOWN is None:
        raise RuntimeError("finalize_temporal_calib called before frame-0 calib")
    # Keep cool-down short enough that crossings can be fixed more than once.
    RECOVER_COOLDOWN = int(np.clip(RECOVER_COOLDOWN, 5, max(5, n_frames // 20)))
    ov = _env_override_int("SAM3_MAX_RECOVERIES")
    if ov is not None:
        MAX_RECOVERIES = ov
    else:
        # ~one recovery every ~2 cool-down windows; floor so short clips still recover.
        # Cap 120: shorter cool-downs get proportionally more budget instead of
        # being starved by a fixed cap (cd5 on 1812f would otherwise exhaust 30 by ~f640).
        MAX_RECOVERIES = int(np.clip(n_frames // max(RECOVER_COOLDOWN * 2, 1), 6, 120))
    print(
        f"Calib(temporal): n_frames={n_frames} cooldown={RECOVER_COOLDOWN} "
        f"max_recoveries={MAX_RECOVERIES}"
    )


def _extract_number(text: str) -> int:
    nums = "".join(ch if ch.isdigit() else " " for ch in text).split()
    return int(nums[-1]) if nums else -1


def collect_frame_files(frames_dir: Path):
    frame_files = [
        p
        for p in frames_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES and p.stem.isdigit()
    ]
    frame_files.sort(key=lambda p: (_extract_number(p.stem), p.name))
    return frame_files


def build_temp_video_from_frames(frames_dir: Path, out_fps: int) -> str:
    frame_files = collect_frame_files(frames_dir)
    if not frame_files:
        raise RuntimeError(f"No frame images found in directory: {frames_dir}")
    first = cv2.imread(str(frame_files[0]))
    if first is None:
        raise RuntimeError(f"Failed to read first frame: {frame_files[0]}")
    height, width = first.shape[:2]
    temp_video_path = Path(tempfile.gettempdir()) / f"sam3_rec_{uuid.uuid4().hex}.mp4"
    writer = cv2.VideoWriter(
        str(temp_video_path), cv2.VideoWriter_fourcc(*"mp4v"), out_fps, (width, height)
    )
    if not writer.isOpened():
        raise RuntimeError(f"Failed to create temporary video: {temp_video_path}")
    for frame_file in frame_files:
        frame = cv2.imread(str(frame_file))
        if frame is None:
            continue
        if frame.shape[:2] != (height, width):
            frame = cv2.resize(frame, (width, height))
        writer.write(frame)
    writer.release()
    return str(temp_video_path)


def mask_to_uint8(mask_like) -> np.ndarray:
    if hasattr(mask_like, "detach"):
        mask_like = mask_like.detach().float().cpu()
    mask_np = np.asarray(mask_like)
    if mask_np.ndim > 2:
        mask_np = np.squeeze(mask_np)
    return (mask_np > 0.5).astype(np.uint8) * 255


def create_predictor_with_cpu_offload(checkpoint_path=None, gpus_to_use=None):
    if gpus_to_use is None:
        gpus_to_use = [0]
    device = f"cuda:{gpus_to_use[0]}"
    torch.cuda.set_device(gpus_to_use[0])
    torch.autocast("cuda", dtype=torch.bfloat16).__enter__()
    if torch.cuda.get_device_properties(gpus_to_use[0]).major >= 8:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    sam3_model = build_sam3_video_model(
        checkpoint_path=checkpoint_path, load_from_HF=False, device=device
    )
    predictor = sam3_model.tracker
    predictor.backbone = sam3_model.detector.backbone
    predictor.to(device)
    predictor.backbone.to(device)
    return predictor


def _add_points(predictor, inference_state, frame_idx, obj_id, pts, labels, width, height):
    rel = [[float(x) / width, float(y) / height] for x, y in np.asarray(pts)]
    _, out_ids, _, video_res_masks = predictor.add_new_points(
        inference_state=inference_state,
        frame_idx=int(frame_idx),
        obj_id=int(obj_id),
        points=torch.tensor(rel, dtype=torch.float32),
        labels=torch.tensor(np.asarray(labels), dtype=torch.int32),
        clear_old_points=True,
    )
    rec = None
    for idx, oid in enumerate(out_ids):
        if int(oid) != int(obj_id):
            continue
        mt = video_res_masks[idx]
        if hasattr(mt, "detach"):
            mt = mt.detach()
        if len(mt.shape) == 3 and mt.shape[0] == 1:
            mask_np = (mt[0] > 0.0).cpu().numpy()
        else:
            mask_np = (mt > 0.0).cpu().numpy()
        rec = mask_to_uint8(mask_np)
        break
    n_pos = int((np.asarray(labels) == 1).sum())
    n_neg = int((np.asarray(labels) == 0).sum())
    px = 0 if rec is None else int((rec > 127).sum())
    print(f"    ID{obj_id}: {n_pos} pos + {n_neg} neg -> {px} px")
    return rec


def _mask_area(mask) -> int:
    return 0 if mask is None else int((mask > 127).sum())


def _largest_cc_bool(mask_bool: np.ndarray) -> np.ndarray:
    u8 = mask_bool.astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(u8)
    if n <= 1:
        return mask_bool
    areas = stats[1:, cv2.CC_STAT_AREA]
    idx = 1 + int(np.argmax(areas))
    return lab == idx


def refine_init_bright_spill(
    predictor,
    inference_state,
    init_masks: dict,
    rgb,
    width: int,
    height: int,
) -> dict:
    """Fix frame-0 masks that bleed onto bright bedding (dark animals).

    Uses the darkest sibling mask as appearance reference; re-prompts spilled IDs
    with positives on the dark core and negatives on the bright spill.
    """
    if rgb is None or not init_masks:
        return init_masks
    gray = cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY) if rgb.ndim == 3 else rgb
    stats = {}
    for oid, m in init_masks.items():
        b = m > 127
        area = int(b.sum())
        if area < 50:
            continue
        stats[int(oid)] = {
            "area": area,
            "med": float(np.median(gray[b])),
            "p90": float(np.percentile(gray[b], 90)),
        }
    if len(stats) < 1:
        return init_masks

    dark_ref = float(min(s["med"] for s in stats.values()))
    area_med = float(np.median([s["area"] for s in stats.values()]))
    gray_thr = dark_ref + max(18.0, 0.35 * max(float(np.median(gray)) - dark_ref, 20.0))

    for oid, s in stats.items():
        # Never refine the darkest (already clean) animal; only brighter/spillier ones.
        if s["med"] <= dark_ref + 10.0:
            continue
        brightish = s["med"] >= dark_ref + 18.0
        oversized = s["area"] >= 1.35 * area_med
        if not (brightish or oversized):
            continue
        m = init_masks[oid]
        core = (m > 127) & (gray <= gray_thr)
        core = _largest_cc_bool(core)
        spill = (m > 127) & (~core)
        if int(core.sum()) < max(80, int(0.25 * area_med)) or int(spill.sum()) < 60:
            continue
        pos = sample_points_from_mask((core.astype(np.uint8) * 255), n=3)
        neg = sample_points_from_mask((spill.astype(np.uint8) * 255), n=5)
        if pos is None:
            continue
        # Also push away from other IDs' current masks.
        for oid2, m2 in init_masks.items():
            if int(oid2) == int(oid) or m2 is None:
                continue
            neg_o = sample_points_from_mask(m2, n=2)
            if neg_o is not None:
                neg = neg_o if neg is None else np.vstack([neg, neg_o])
        if neg is None:
            labs = np.ones(len(pos), dtype=np.int32)
            pts = pos
        else:
            pts = np.vstack([pos, neg])
            labs = np.concatenate(
                [np.ones(len(pos), dtype=np.int32), np.zeros(len(neg), dtype=np.int32)]
            )
        print(
            f"  refine ID{oid}: area {s['area']}->{int(core.sum())} "
            f"med_gray {s['med']:.1f} (dark_ref={dark_ref:.1f}) spill={int(spill.sum())}"
        )
        rec = _add_points(
            predictor, inference_state, ann_frame_idx, oid, pts, labs, width, height
        )
        if rec is not None and int((rec > 127).sum()) >= max(80, int(0.20 * area_med)):
            init_masks[int(oid)] = rec
            _save_frame_masks(ann_frame_idx, {int(oid): rec})
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return init_masks


def _load_points_json(json_path: str) -> None:
    global id_points, ALL_IDS, ann_frame_idx, fps
    data = json.loads(Path(json_path).read_text(encoding="utf-8"))
    pts = (
        data.get("id_points")
        or data.get("sam3_mouse_points")
        or data.get("mouse_points")
        or data.get("worm_points")
    )
    if not pts:
        raise RuntimeError(f"No id_points / mouse_points in {json_path}")
    id_points = {int(k): np.array(v, dtype=np.float32) for k, v in pts.items()}
    ALL_IDS = sorted(id_points)
    if len(ALL_IDS) < 2:
        # Single animal: pairwise logic such as pairwise collapse / early warning never
        # triggers anyway, yet per-ID vanish / anomaly recovery still works, so this
        # must not block the run.
        print(f"Single-ID points.json ({ALL_IDS}); pairwise recovery disabled")
    if "ann_frame_idx" in data:
        ann_frame_idx = int(data["ann_frame_idx"])
    if "fps" in data:
        fps = int(data["fps"])
    print(f"Loaded {len(ALL_IDS)} IDs {ALL_IDS} from {json_path}")


def _save_frame_masks(frame_idx, obj_id_to_mask):
    if not save_per_frame_id_masks:
        return
    for oid in ALL_IDS:
        path = os.path.join(
            per_frame_id_masks_dir, f"frame_{frame_idx:06d}_id_{int(oid)}.png"
        )
        mask = obj_id_to_mask.get(oid)
        if mask is not None:
            cv2.imwrite(path, mask)
        elif os.path.exists(path):
            os.remove(path)


def _read_rgb(frame_files, frame_idx):
    if frame_files is None or frame_idx >= len(frame_files):
        return None
    return cv2.imread(str(frame_files[frame_idx]))


def _update_good_centroids(obj_id_to_mask: dict, last_good_centroids: dict) -> None:
    """Freeze each ID's identity when it is not locked onto another ID."""
    for oid in ALL_IDS:
        m = obj_id_to_mask.get(int(oid))
        if _mask_area(m) < TINY_AREA:
            continue
        c = mask_centroid_xy(m)
        if c is None:
            continue
        ok = True
        for oid2 in ALL_IDS:
            if int(oid2) == int(oid):
                continue
            m2 = obj_id_to_mask.get(int(oid2))
            if _mask_area(m2) < TINY_AREA:
                continue
            if mask_pairwise_iou(m, m2) >= MAX_GOOD_IOU:
                ok = False
                break
        if ok:
            last_good_centroids[int(oid)] = c


def _status_summary(obj_id_to_mask: dict):
    """Return (max_pair_iou, n_vanish, collapse_pair_or_None) for logging."""
    vanished = list_vanished_ids(obj_id_to_mask, ALL_IDS, TINY_AREA)
    pair = find_worst_collapse_pair(obj_id_to_mask, ALL_IDS, COLLAPSE_IOU)
    max_iou = 0.0
    for i, a in enumerate(ALL_IDS):
        ma = obj_id_to_mask.get(a)
        if ma is None:
            continue
        for b in ALL_IDS[i + 1 :]:
            mb = obj_id_to_mask.get(b)
            if mb is None:
                continue
            max_iou = max(max_iou, mask_pairwise_iou(ma, mb))
    return max_iou, vanished, pair


def _try_recover_collapse(
    predictor,
    inference_state,
    frame_idx,
    obj_id_to_mask,
    pair_a,
    pair_b,
    pair_iou,
    rgb,
    width,
    height,
    last_good_centroids,
):
    """Recover one collapsed ID pair. Returns (new_masks, info) or (None, reason)."""
    m1 = obj_id_to_mask.get(pair_a)
    m2 = obj_id_to_mask.get(pair_b)
    occupied = union_masks([m1, m2])
    if occupied is None:
        return None, "no occupied"
    occ_area = int((occupied > 127).sum())
    if occ_area < MIN_OCC_AREA or occ_area > MAX_OCC_AREA:
        return None, f"occ_area={occ_area} out of [{MIN_OCC_AREA},{MAX_OCC_AREA}]"

    others = union_masks(
        [obj_id_to_mask.get(oid) for oid in ALL_IDS if int(oid) not in (int(pair_a), int(pair_b))]
    )
    blob = pick_lost_mouse_blob(
        find_lost_mouse_blobs(
            rgb,
            occupied,
            min_area=BLOB_MIN_AREA,
            max_area=BLOB_MAX_AREA,
            min_sep_px=BLOB_MIN_SEP,
            max_sep_px=BLOB_MAX_SEP,
            gray_max=GRAY_MAX,
            gray_min=GRAY_MIN,
            dark_objects=DARK_OBJECTS,
            exclude_mask=others,
        ),
        occupied_mask=occupied,
        min_sep=BLOB_MIN_SEP,
    )
    if blob is None:
        return None, "no lost blob"

    occ_xy = mask_centroid_xy(occupied)
    keep_id, lost_id = assign_keep_and_lost_ids(
        last_good_centroids, occ_xy, pair_a, pair_b
    )
    pts_keep, lab_keep = build_collapse_recovery_points(
        blob["mask"], occupied, clip_ring=False, include_farthest=True
    )
    pts_lost, lab_lost = build_collapse_recovery_points(
        occupied, blob["mask"], n_pos=2, clip_ring=True, include_farthest=False
    )
    if pts_keep is None or pts_lost is None:
        return None, "could not sample points"

    # Push away from other healthy IDs (critical for N>2).
    pts_keep, lab_keep = append_other_id_negatives(
        pts_keep, lab_keep, obj_id_to_mask, skip_ids={keep_id, lost_id}, n_per=2
    )
    pts_lost, lab_lost = append_other_id_negatives(
        pts_lost, lab_lost, obj_id_to_mask, skip_ids={keep_id, lost_id}, n_per=2
    )

    rec_keep = _add_points(
        predictor, inference_state, frame_idx, keep_id, pts_keep, lab_keep, width, height
    )
    rec_lost = _add_points(
        predictor, inference_state, frame_idx, lost_id, pts_lost, lab_lost, width, height
    )
    lost_px = 0 if rec_lost is None else int((rec_lost > 127).sum())
    keep_px = 0 if rec_keep is None else int((rec_keep > 127).sum())
    if lost_px > MAX_LOST_AREA or lost_px < TINY_AREA or keep_px < TINY_AREA:
        return None, f"area keep={keep_px} lost={lost_px} out of [{TINY_AREA},{MAX_LOST_AREA}]"

    new_masks = dict(obj_id_to_mask)
    if rec_keep is not None and rec_keep.sum() > 0:
        new_masks[keep_id] = rec_keep
    if rec_lost is not None and rec_lost.sum() > 0:
        new_masks[lost_id] = rec_lost
    info = (
        f"collapse IoU={pair_iou:.3f} occ={occ_area} blob={blob['area']} "
        f"keep=ID{keep_id} lost=ID{lost_id}"
    )
    return new_masks, info


def _try_recover_vanish(
    predictor,
    inference_state,
    frame_idx,
    obj_id_to_mask,
    lost_id,
    rgb,
    width,
    height,
    last_good_centroids,
):
    """Re-seed a vanished ID onto an unclaimed blob. Returns (new_masks, info) or (None, reason)."""
    present = [
        obj_id_to_mask.get(oid)
        for oid in ALL_IDS
        if int(oid) != int(lost_id) and _mask_area(obj_id_to_mask.get(oid)) >= TINY_AREA
    ]
    occupied = union_masks(present)
    if occupied is None:
        return None, "no present masks"

    search_xy = last_good_centroids.get(int(lost_id))
    if search_xy is None:
        search_xy = mask_centroid_xy(occupied)

    # Area-ratio reference ≈ one animal (not the full multi-ID union).
    ref_area = int(CALIB.area_med) if CALIB.area_med else MIN_OCC_AREA
    ref_mask = np.zeros(occupied.shape, np.uint8)
    # pick_lost uses occupied area for ratio; synthesize a disk-sized proxy via count
    # by passing a mask with exactly ref_area pixels near search center when possible.
    if search_xy is not None:
        cx, cy = int(round(search_xy[0])), int(round(search_xy[1]))
        rr = max(3, int(round(np.sqrt(ref_area / np.pi))))
        yy, xx = np.ogrid[: occupied.shape[0], : occupied.shape[1]]
        disk = (xx - cx) ** 2 + (yy - cy) ** 2 <= rr * rr
        ref_mask[disk] = 255
        if int((ref_mask > 127).sum()) < max(50, ref_area // 4):
            ref_mask = None
    else:
        ref_mask = None

    blob = pick_lost_mouse_blob(
        find_lost_mouse_blobs(
            rgb,
            occupied,
            min_area=BLOB_MIN_AREA,
            max_area=BLOB_MAX_AREA,
            min_sep_px=max(5.0, BLOB_MIN_SEP * 0.5),
            max_sep_px=BLOB_MAX_SEP,
            gray_max=GRAY_MAX,
            gray_min=GRAY_MIN,
            dark_objects=DARK_OBJECTS,
            exclude_mask=None,  # already in occupied
            min_dist_from_occ=10.0,
            search_center=search_xy,
        ),
        occupied_mask=ref_mask,
        min_area_ratio=0.35,
        max_area_ratio=1.60,
        min_sep=0.0,
    )
    if blob is None:
        return None, "no lost blob"

    # Positives on found blob; negatives on all present animals.
    pts_lost, lab_lost = build_collapse_recovery_points(
        occupied, blob["mask"], n_pos=3, clip_ring=True, include_farthest=True
    )
    if pts_lost is None:
        return None, "could not sample points"
    pts_lost, lab_lost = append_other_id_negatives(
        pts_lost, lab_lost, obj_id_to_mask, skip_ids={lost_id}, n_per=2
    )
    rec_lost = _add_points(
        predictor, inference_state, frame_idx, lost_id, pts_lost, lab_lost, width, height
    )
    lost_px = 0 if rec_lost is None else int((rec_lost > 127).sum())
    if lost_px > MAX_LOST_AREA or lost_px < TINY_AREA:
        return None, f"lost area={lost_px} out of [{TINY_AREA},{MAX_LOST_AREA}]"

    new_masks = dict(obj_id_to_mask)
    new_masks[int(lost_id)] = rec_lost
    info = (
        f"vanish lost=ID{lost_id} blob={blob['area']} "
        f"cent=({blob['cx']:.0f},{blob['cy']:.0f})"
    )
    return new_masks, info


def main() -> None:
    global per_frame_id_masks_dir
    print("=" * 60)
    print("SAM3 auto-recover multi-ID (frame-0 calib; user points only)")
    print("=" * 60)
    if len(sys.argv) < 2:
        print(
            "Usage: python sam3_track_auto_recover.py "
            "<frames_dir> [masks_dir] [points.json]"
        )
        sys.exit(1)

    input_source_path = sys.argv[1]
    if len(sys.argv) > 2:
        per_frame_id_masks_dir = os.path.abspath(sys.argv[2])
        os.makedirs(per_frame_id_masks_dir, exist_ok=True)
        print(f"Mask output: {per_frame_id_masks_dir}")

    points_json = os.environ.get("SAM3_POINTS_JSON", "").strip()
    if len(sys.argv) > 3:
        points_json = sys.argv[3]
    if points_json:
        _load_points_json(points_json)
    else:
        print(f"Using built-in default points for IDs {ALL_IDS}")

    print(f"Tracking {len(ALL_IDS)} IDs: {ALL_IDS}")

    frame_files = None
    temp_input_video_path = None
    if os.path.isdir(input_source_path):
        print(f"Input: frame directory {input_source_path}")
        frame_files = collect_frame_files(Path(input_source_path))
        temp_input_video_path = build_temp_video_from_frames(Path(input_source_path), fps)
        input_video_path = temp_input_video_path
    else:
        input_video_path = input_source_path

    _gpu_env = os.environ.get("SAM3_GPU_ID", "0").strip()
    try:
        gpus_to_use = [int(_gpu_env)]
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

    predictor = create_predictor_with_cpu_offload(
        checkpoint_path=checkpoint_path, gpus_to_use=gpus_to_use
    )
    inference_state = predictor.init_state(
        video_path=input_video_path,
        offload_video_to_cpu=True,
        offload_state_to_cpu=True,
        async_loading_frames=True,
    )
    print("Inference state ready")
    predictor.clear_all_points_in_video(inference_state)

    # SAM3_SEED_NEG: negative-point strategy on the initial frame
    #   full     = use all seed points of the other IDs as negatives (default, current behavior)
    #   centroid = legacy script method: 1 centroid negative per other ID + 4 dish-corner
    #              negatives (inset by 18px)
    #   none     = no negatives at all, positives only
    seed_neg = os.environ.get("SAM3_SEED_NEG", "full").strip().lower()
    print(f"\nSeeding {len(id_points)} IDs on frame {ann_frame_idx} (seed_neg={seed_neg})...")
    init_masks = {}
    for obj_id, points in sorted(id_points.items(), key=lambda kv: int(kv[0])):
        pts = np.asarray(points, dtype=np.float32)
        labs = np.ones(len(pts), dtype=np.int32)
        neg_pts, neg_labs = [], []
        if seed_neg == "none":
            pass
        elif seed_neg == "centroid":
            for oid2, pts2 in id_points.items():
                if int(oid2) == int(obj_id):
                    continue
                c = np.asarray(pts2, dtype=np.float32).mean(axis=0, keepdims=True)
                neg_pts.append(c)
                neg_labs.append(np.zeros(1, dtype=np.int32))
            m = 18.0
            corners = np.array(
                [
                    [m, m],
                    [width - 1 - m, m],
                    [m, height - 1 - m],
                    [width - 1 - m, height - 1 - m],
                ],
                dtype=np.float32,
            )
            neg_pts.append(corners)
            neg_labs.append(np.zeros(len(corners), dtype=np.int32))
        else:  # full
            for oid2, pts2 in id_points.items():
                if int(oid2) == int(obj_id):
                    continue
                neg_pts.append(np.asarray(pts2, dtype=np.float32))
                neg_labs.append(np.zeros(len(pts2), dtype=np.int32))
        if neg_pts:
            pts = np.vstack([pts] + neg_pts)
            labs = np.concatenate([labs] + neg_labs)
        rec = _add_points(
            predictor, inference_state, ann_frame_idx, obj_id, pts, labs, width, height
        )
        if rec is not None:
            init_masks[int(obj_id)] = rec
            _save_frame_masks(ann_frame_idx, {obj_id: rec})
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # SAM3_REFINE_INIT=0 disables frame-0 initial refinement (enabled by default)
    refine_init = os.environ.get("SAM3_REFINE_INIT", "1").strip().lower() not in ("0", "false", "off")
    if refine_init:
        print("Refining frame-0 masks if bright bedding spill detected...")
        init_masks = refine_init_bright_spill(
            predictor, inference_state, init_masks, first_frame, width, height
        )
    else:
        print("SAM3_REFINE_INIT=0: frame-0 refinement disabled")

    apply_calib_from_masks(init_masks, first_frame, ALL_IDS)

    max_track = int(os.environ.get("SAM3_MAX_FRAMES", "0") or "0")
    n_frames = int(inference_state["num_frames"])
    if max_track > 0:
        n_frames = min(n_frames, max_track)
    finalize_temporal_calib(n_frames)
    print(f"\nPropagating {n_frames} frames; multi-ID collapse/vanish recovery on {ALL_IDS}")
    print(
        f"Thresh: COLLAPSE_IOU={COLLAPSE_IOU:.3f} MAX_GOOD_IOU={MAX_GOOD_IOU:.3f} "
        f"TINY={TINY_AREA} OCC={MIN_OCC_AREA}-{MAX_OCC_AREA} "
        f"cooldown={RECOVER_COOLDOWN} max_rec={MAX_RECOVERIES} "
        f"dark_objects={DARK_OBJECTS} blob_max_sep={BLOB_MAX_SEP:.1f}"
    )

    outputs_per_frame = {}
    last_good_centroids = {}
    for oid, m in init_masks.items():
        cxy = mask_centroid_xy(m)
        if cxy is not None:
            last_good_centroids[int(oid)] = cxy
    n_recover = 0
    cooldown_until = -1
    seg_start = ann_frame_idx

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
                mask_uint8 = mask_to_uint8((mt > 0.0).cpu().numpy())
                if mask_uint8.sum() > 0:
                    obj_id_to_mask[int(out_obj_id)] = mask_uint8
            outputs_per_frame[frame_idx] = obj_id_to_mask
            _save_frame_masks(frame_idx, obj_id_to_mask)

            _update_good_centroids(obj_id_to_mask, last_good_centroids)
            max_iou, vanished, collapse_pair = _status_summary(obj_id_to_mask)
            collapsed = collapse_pair is not None
            has_vanish = len(vanished) > 0

            if frame_idx % 50 == 0:
                print(
                    f"  frame {frame_idx}: IDs {sorted(obj_id_to_mask)} "
                    f"maxIoU={max_iou:.3f} vanish={vanished}"
                    f"{' COLLAPSE' + str(collapse_pair[:2]) if collapsed else ''}"
                )

            need = collapsed or has_vanish
            cooled = frame_idx < cooldown_until and not has_vanish
            if n_recover >= MAX_RECOVERIES or cooled or not need:
                continue

            rgb = _read_rgb(frame_files, frame_idx)
            new_masks, info = None, None

            if collapsed:
                pair_a, pair_b, pair_iou = collapse_pair
                new_masks, info = _try_recover_collapse(
                    predictor,
                    inference_state,
                    frame_idx,
                    obj_id_to_mask,
                    pair_a,
                    pair_b,
                    pair_iou,
                    rgb,
                    width,
                    height,
                    last_good_centroids,
                )
                if new_masks is None:
                    print(f"  skip collapse {pair_a}-{pair_b} @ {frame_idx}: {info}")

            if new_masks is None and has_vanish:
                # Prefer the vanished ID whose last-good is farthest from any present centroid.
                def _vanish_priority(lid):
                    lg = last_good_centroids.get(int(lid))
                    if lg is None:
                        return 0.0
                    dists = []
                    for oid in ALL_IDS:
                        if int(oid) == int(lid):
                            continue
                        m = obj_id_to_mask.get(oid)
                        c = mask_centroid_xy(m) if _mask_area(m) >= TINY_AREA else None
                        if c is not None:
                            dists.append(float(np.hypot(lg[0] - c[0], lg[1] - c[1])))
                    return max(dists) if dists else 0.0

                for lost_id in sorted(vanished, key=_vanish_priority, reverse=True):
                    new_masks, info = _try_recover_vanish(
                        predictor,
                        inference_state,
                        frame_idx,
                        obj_id_to_mask,
                        lost_id,
                        rgb,
                        width,
                        height,
                        last_good_centroids,
                    )
                    if new_masks is not None:
                        break
                    print(f"  skip vanish ID{lost_id} @ {frame_idx}: {info}")

            if new_masks is None:
                # Soft cool-down so a stuck collapse doesn't hammer every frame.
                cooldown_until = frame_idx + max(3, RECOVER_COOLDOWN // 4)
                continue

            print(f"\n  RECOVER frame {frame_idx}: {info}")
            outputs_per_frame[frame_idx] = new_masks
            _save_frame_masks(frame_idx, new_masks)
            prune_outputs_from_frame(outputs_per_frame, frame_idx + 1)
            n_recover += 1
            cooldown_until = frame_idx + RECOVER_COOLDOWN
            seg_start = frame_idx
            recovered = True
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            break

        if not recovered:
            break

    print(
        f"Done: {len(outputs_per_frame)} frames, recoveries={n_recover} "
        f"-> {per_frame_id_masks_dir}"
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
