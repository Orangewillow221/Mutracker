#!/usr/bin/env python3
"""SAM3 fused multi-ID tracking — BIDIRECTIONAL (mid-seed) variant.

本文件为 sam3_tracking_kit_bidir 的主入口；逻辑与旧 kit 的
sam3_track_fused_v3_midseed.py 相同（改名以示方法定位）。

与 sam3_track_fused_v3.py 的唯一区别：prompt 不再强制在帧0。
points.json 中可指定 "ann_frame_idx": K（默认 0），流程变为：

  1. 在第 K 帧用每 ID 3 个正点播种（positives only）；
  2. 在第 K 帧执行近邻 mask 修复（复用 v3 的 _frame0_near_neighbor_fix）；
  3. 面积/灰度标定基于【第 K 帧图像 + 第 K 帧 mask】；
  4. 反向 fused 矫正传播 K-1 → 0（与正向完全相同的矫正链路，仅方向反转）；
  5. 正向 fused 矫正传播 K → 末帧（与 v3 逐行同构）。

两个方向的 fused pass 使用同一个 _run_fused_pass 实现：
  - settle      : abs(frame_idx - seg_start) < fv.RECOVER_SETTLE（方向无关）
  - cooldown    : cooldown_until = frame_idx ± RECOVER_COOLDOWN（沿传播方向）
  - prune cache : prune_outputs_from_frame(outputs, frame_idx ± 1)
  - motion/EARLY/ANOMALY 等检测均按传播顺序自洽运行

points.json 格式：
  {
    "ann_frame_idx": 40,
    "id_points": {"1": [[x,y],[x,y],[x,y]], ..., "6": [...]}
  }

Usage:
  python sam3_track_fused_v3_bidir.py <frames_dir> [masks_dir] [points.json]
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
import sam3_track_fused_v3 as fv
from sam3_overlap_recovery import mask_centroid_xy, prune_outputs_from_frame

# 直接复用 v3 的全部矫正组件与阈值（单一事实来源，不复制逻辑）
_frame0_near_neighbor_fix = fv._frame0_near_neighbor_fix
apply_fused_calib = fv.apply_fused_calib
MotionState = fv.MotionState
_update_motion = fv._update_motion
_detect_anomalies = fv._detect_anomalies
_detect_relative_collapse = fv._detect_relative_collapse
_try_early_warning = fv._try_early_warning
_try_recover_relative_collapse = fv._try_recover_relative_collapse
_try_recover_anomaly = fv._try_recover_anomaly
_try_recover_joint = fv._try_recover_joint
_try_recover_collapse = fv._try_recover_collapse
_try_recover_vanish = fv._try_recover_vanish
mask_pairwise_iou = fv.mask_pairwise_iou


def _read_frame_by_index(input_video_path: str, frame_files, frame_idx: int):
    """读取指定索引的 BGR 帧；优先用帧目录，其次对视频做 seek。"""
    if frame_files is not None:
        return ar._read_rgb(frame_files, frame_idx)
    cap = cv2.VideoCapture(input_video_path)
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok, frame = cap.read()
        if not ok:
            raise RuntimeError(f"cannot seek frame {frame_idx} in {input_video_path}")
        return frame
    finally:
        cap.release()


MEMORY_KEEP_FRAMES = int(os.environ.get("SAM3_MEMORY_KEEP_FRAMES", "1024"))


def _trim_old_memory(inference_state, outputs_per_frame, frame_idx: int,
                     keep: int = MEMORY_KEEP_FRAMES) -> None:
    """滑动窗口：丢弃 keep 帧之前的记忆缓存。

    两处都随帧数线性增长，是长视频吃光主机内存的主因：
    - outputs_per_frame：bidir 自存的全分辨率 uint8 mask（约 10MB/帧），
      mask 已由 _save_frame_masks 落盘，这份仅 recovery 时 prune 用，历史值从不读取；
    - non_cond_frame_outputs：SAM3 记忆，但推理只读最近 num_maskmem-1(=6) 帧特征、
      object pointer 最多 16 帧，更老的帧无用。
    keep=1024 远大于上述需求与 recovery 回退距离。
    """
    old = int(frame_idx) - keep
    if old < 0:
        return
    if outputs_per_frame is not None:
        outputs_per_frame.pop(old, None)
    out = inference_state.get("output_dict")
    if out is not None:
        out["non_cond_frame_outputs"].pop(old, None)
    per_obj = inference_state.get("output_dict_per_obj")
    if per_obj is not None:
        # output_dict_per_obj 可能是 dict（键为 obj_idx）或 list
        items = per_obj.values() if isinstance(per_obj, dict) else per_obj
        for obj_out in items:
            if isinstance(obj_out, dict):
                non_cond = obj_out.get("non_cond_frame_outputs")
                if non_cond is not None:
                    non_cond.pop(old, None)
    inds = inference_state.get("consolidated_frame_inds")
    if inds is not None:
        inds["non_cond_frame_outputs"].discard(old)
    tracked = inference_state.get("frames_already_tracked")
    if isinstance(tracked, dict):
        tracked.pop(old, None)


def _run_fused_pass(
    predictor, inference_state, frame_files, input_video_path,
    width, height, motion, init_areas, outputs_per_frame,
    seg_start: int, n_frames: int, reverse: bool, pass_tag: str,
) -> tuple[int, int]:
    """一个方向的完整 fused 矫正传播（与 sam3_track_fused_v3.py 主循环同构）。

    reverse=False: seg_start → n_frames-1（含 seg_start）
    reverse=True : seg_start-1 → 0（seg_start 本身由调用方已落盘）

    返回 (n_recover, n_early)。
    """
    step = -1 if reverse else 1
    end_frame = n_frames - 1 if not reverse else 0
    print(f"\n{'#' * 60}")
    print(f"# {pass_tag} fused propagation "
          f"{'%d -> %d' % (seg_start, end_frame) if not reverse else '%d -> %d' % (seg_start - 1, 0)}")
    print(f"{'#' * 60}")

    fv._early_active_pairs.clear()
    fv._rel_collapse_counter.clear()

    n_recover = 0
    n_early = 0
    cooldown_until = None

    while (seg_start < n_frames) if not reverse else (seg_start > 0):
        recovered = False
        remaining = (n_frames - seg_start) if not reverse else seg_start
        print(f"\nSegment start={seg_start}, remaining={remaining}, "
              f"direction={'backward' if reverse else 'forward'}")
        for frame_idx, obj_ids, _, video_res_masks, _ in predictor.propagate_in_video(
            inference_state,
            start_frame_idx=seg_start,
            max_frame_num_to_track=remaining,
            reverse=reverse,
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
            # 滑动窗口裁剪，避免 mask 缓存与 non_cond 记忆随帧数线性增长
            _trim_old_memory(inference_state, outputs_per_frame, frame_idx)

            rgb = ar._read_rgb(frame_files, frame_idx) if frame_files is not None \
                else _read_frame_by_index(input_video_path, None, frame_idx)
            gray_img = cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY)
            _update_motion(obj_id_to_mask, frame_idx, motion, gray=gray_img)
            max_iou, vanished, collapse_pair = ar._status_summary(obj_id_to_mask)
            collapsed = collapse_pair is not None
            oversized = [
                int(o) for o in ar.ALL_IDS
                if ar._mask_area(obj_id_to_mask.get(int(o))) >= fv.OVERSIZE_AREA
            ]
            has_vanish = len(vanished) > 0

            # ── anomaly detection: per-ID area spike + displacement ──
            area_anom, step_anom = _detect_anomalies(obj_id_to_mask, frame_idx, motion)
            all_anom = sorted(set(area_anom) | set(step_anom))

            # ── v3: relative-collapse detection (isolated small mask) ──
            rel_collapsed = _detect_relative_collapse(obj_id_to_mask, motion)

            need = (collapsed or has_vanish or bool(oversized)
                    or bool(all_anom) or bool(rel_collapsed))

            # ── skip detection right after a recovery to let propagation
            #    stabilize (distance along the CURRENT pass direction) ──
            if abs(frame_idx - seg_start) < fv.RECOVER_SETTLE:
                need = False

            # ── early-warning: trigger only on rising edge ──
            early_pair = None
            if not collapsed and not has_vanish and not oversized:
                pairs_above = []
                for i in range(len(ar.ALL_IDS)):
                    a = ar.ALL_IDS[i]
                    for j in range(i + 1, len(ar.ALL_IDS)):
                        b = ar.ALL_IDS[j]
                        iou = mask_pairwise_iou(
                            obj_id_to_mask.get(int(a)),
                            obj_id_to_mask.get(int(b)),
                        )
                        if iou >= fv.EARLY_IOU and iou < ar.COLLAPSE_IOU:
                            pairs_above.append((iou, a, b))
                current_above = set()
                rising_edge = []
                for iou, a, b in pairs_above:
                    key = frozenset({int(a), int(b)})
                    current_above.add(key)
                    if key not in fv._early_active_pairs:
                        rising_edge.append((iou, a, b, key))
                fv._early_active_pairs.clear()
                fv._early_active_pairs.update(current_above)
                if rising_edge:
                    rising_edge.sort(key=lambda x: x[0], reverse=True)
                    best = rising_edge[0]
                    early_pair = (best[1], best[2], best[0])
                    need = True

            if frame_idx % 50 == 0:
                print(
                    f"  frame {frame_idx}: mem={torch.cuda.memory_allocated() / 2**30:.2f}GiB"
                    f"/rsv={torch.cuda.memory_reserved() / 2**30:.2f}GiB "
                    f"IDs {sorted(obj_id_to_mask)} "
                    f"maxIoU={max_iou:.3f} vanish={vanished} oversize={oversized}"
                    f"{' COLLAPSE' + str(collapse_pair[:2]) if collapsed else ''}"
                    f"{' EARLY' + str(early_pair[:2]) if early_pair else ''}"
                    f"{' AREA_ANOM' + str(area_anom) if area_anom else ''}"
                    f"{' STEP_ANOM' + str(step_anom) if step_anom else ''}"
                    f"{' REL_COLL' + str(rel_collapsed) if rel_collapsed else ''}"
                )

            cooled = (
                cooldown_until is not None
                and (frame_idx - cooldown_until) * step < 0
                and not has_vanish
            )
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
                cooldown_until = frame_idx + step * max(3, ar.RECOVER_COOLDOWN // 4)
                continue

            if early_pair is not None:
                tag = "EARLY"
            elif rel_collapsed and not (collapsed or has_vanish or bool(oversized)):
                tag = "REL_COLLAPSE"
            elif all_anom and not (collapsed or has_vanish or bool(oversized)):
                tag = "ANOMALY"
            else:
                tag = "RECOVER"
            print(f"\n  [{pass_tag}] {tag} frame {frame_idx}: {info}")
            outputs_per_frame[frame_idx] = new_masks
            ar._save_frame_masks(frame_idx, new_masks)
            prune_outputs_from_frame(outputs_per_frame, frame_idx + step)
            fv._early_active_pairs.clear()   # reset edge tracking after recovery
            fv._rel_collapse_counter.clear()
            if early_pair is not None:
                n_early += 1
            n_recover += 1
            cooldown_until = frame_idx + step * ar.RECOVER_COOLDOWN
            seg_start = frame_idx
            recovered = True
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            break

        if not recovered:
            break

    return n_recover, n_early


def main() -> None:
    print("=" * 60)
    print("SAM3 fused MID-SEED multi-ID (bidirectional fused recovery)")
    print("=" * 60)
    if len(sys.argv) < 2:
        print("Usage: python sam3_track_fused_v3_bidir.py "
              "<frames_dir> [masks_dir] [points.json]")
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
    if len(ar.ALL_IDS) < 2:
        raise RuntimeError("Need at least 2 IDs for fused recovery tracking")

    seed_idx = int(ar.ann_frame_idx)
    print(f"Tracking {len(ar.ALL_IDS)} IDs: {ar.ALL_IDS}")
    print(f"Mid-seed frame index: {seed_idx}")

    frame_files = None
    if os.path.isdir(input_source_path):
        print(f"Input: frame directory {input_source_path}")
        frame_files = ar.collect_frame_files(Path(input_source_path))
        if seed_idx >= len(frame_files):
            raise RuntimeError(
                f"ann_frame_idx={seed_idx} out of range (n={len(frame_files)})")
        # 直接让 SAM3 吃帧目录（其 loader 已支持纯整数命名的 PNG/JPEG 帧），
        # 省掉把数万帧逐帧编码成临时 mp4 的纯 CPU 耗时步骤。
        input_video_path = str(input_source_path)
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

    if frame_files is not None:
        first_frame = cv2.imread(str(frame_files[0]))
        if first_frame is None:
            print(f"Failed to read first frame: {frame_files[0]}")
            sys.exit(1)
    else:
        cap = cv2.VideoCapture(input_video_path)
        ret, first_frame = cap.read()
        if not ret:
            print("Failed to read first frame")
            sys.exit(1)
        cap.release()
    height, width = first_frame.shape[:2]
    print(f"Size: {width}x{height}")

    predictor = ar.create_predictor_with_cpu_offload(
        checkpoint_path=ar.checkpoint_path, gpus_to_use=gpus_to_use)
    inference_state = predictor.init_state(
        video_path=input_video_path,
        offload_video_to_cpu=True,
        offload_state_to_cpu=True,
        async_loading_frames=True,
    )
    print(f"Inference state ready (storage_device={inference_state['storage_device']})")
    predictor.clear_all_points_in_video(inference_state)

    n_frames = int(inference_state["num_frames"])
    max_track = int(os.environ.get("SAM3_MAX_FRAMES", "0") or "0")
    if max_track > 0:
        n_frames = min(n_frames, max_track)
    if not (0 <= seed_idx < n_frames):
        raise RuntimeError(f"seed {seed_idx} out of range, n_frames={n_frames}")

    # 播种帧图像（标定、灰度锚点全部基于播种帧，而非帧0）
    seed_rgb = _read_frame_by_index(input_video_path, frame_files, seed_idx)
    if seed_rgb.shape[:2] != (height, width):
        raise RuntimeError("seed frame size mismatch")

    # ── 播种：仅正点（与 v3 帧0播种一致，但发生在 seed_idx）──
    print(f"\nSeeding {len(ar.id_points)} IDs on frame {seed_idx} "
          f"(positives only)...")
    init_masks = {}
    init_areas = {}
    for obj_id, points in sorted(ar.id_points.items(), key=lambda kv: int(kv[0])):
        pts = np.asarray(points, dtype=np.float32)
        labs = np.ones(len(pts), dtype=np.int32)
        rec = ar._add_points(
            predictor, inference_state, seed_idx, obj_id, pts, labs, width, height)
        if rec is not None:
            init_masks[int(obj_id)] = rec
            init_areas[int(obj_id)] = ar._mask_area(rec)
            ar._save_frame_masks(seed_idx, {obj_id: rec})
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ── 播种帧近邻修复（函数名沿用 v3，内部用 ar.ann_frame_idx）──
    print(f"\n[seed-fix] checking initial mask separation on frame {seed_idx} ...")
    init_masks, n_seed_fixed = _frame0_near_neighbor_fix(
        predictor, inference_state, ar, init_masks, width, height)
    init_areas = {int(oid): ar._mask_area(m) for oid, m in init_masks.items()}
    print(f"[seed-fix] done: {n_seed_fixed} ID(s) re-segmented on frame {seed_idx}")

    # ── 标定：基于播种帧 ──
    ar.apply_calib_from_masks(init_masks, seed_rgb, ar.ALL_IDS)
    apply_fused_calib(init_masks, seed_rgb)
    ar.finalize_temporal_calib(n_frames)

    print(f"\nTotal {n_frames} frames; seed={seed_idx}: backward fused "
          f"{seed_idx} frame(s) + forward fused {n_frames - seed_idx} frame(s)")
    print(
        f"Thresh: COLLAPSE_IOU={ar.COLLAPSE_IOU:.3f} EARLY_IOU={fv.EARLY_IOU:.2f} "
        f"MAX_GOOD_IOU={ar.MAX_GOOD_IOU:.3f} TINY={ar.TINY_AREA} "
        f"OCC={ar.MIN_OCC_AREA}-{ar.MAX_OCC_AREA} "
        f"cooldown={ar.RECOVER_COOLDOWN} max_rec={ar.MAX_RECOVERIES} "
        f"dark={ar.DARK_OBJECTS}\n")

    motion = MotionState(max_dt=fv.VEL_MAX_DT)
    gray_seed = cv2.cvtColor(seed_rgb, cv2.COLOR_BGR2GRAY)
    for oid, msk in init_masks.items():
        cxy = mask_centroid_xy(msk)
        if cxy is not None:
            sel = msk > 127
            gmed = float(np.median(gray_seed[sel])) if sel.any() else None
            motion.seed(int(oid), cxy, seed_idx, mask=msk, gray_med=gmed)

    outputs_per_frame = {seed_idx: init_masks}

    # ── 反向 fused 矫正传播 seed_idx-1 → 0 ──
    bw_rec, bw_early = (0, 0)
    try:
        if seed_idx > 0:
            bw_rec, bw_early = _run_fused_pass(
                predictor, inference_state, frame_files, input_video_path,
                width, height, motion, init_areas, outputs_per_frame,
                seg_start=seed_idx, n_frames=seed_idx + 1, reverse=True,
                pass_tag="BWD",
            )

        # ── 正向 fused 矫正传播 seed_idx → 末帧 ──
        fw_rec, fw_early = _run_fused_pass(
            predictor, inference_state, frame_files, input_video_path,
            width, height, motion, init_areas, outputs_per_frame,
            seg_start=seed_idx, n_frames=n_frames, reverse=False,
            pass_tag="FWD",
        )
    except RuntimeError:
        # 崩溃瞬间的完整证据：分配器状态 + 整卡占用，便于区分
        # 自身增长 / 碎片化 / 外部抢占三种 OOM 成因
        print("\n" + "!" * 60)
        print("! CRASH: dumping CUDA memory summary")
        print("!" * 60)
        try:
            print(torch.cuda.memory_summary())
        except Exception as e:
            print(f"memory_summary failed: {e}")
        try:
            import subprocess as _sp
            print(_sp.check_output(["nvidia-smi"], text=True))
        except Exception as e:
            print(f"nvidia-smi failed: {e}")
        sys.stdout.flush()
        raise

    print(
        f"\nDone: seed@{seed_idx}, {n_frames} frames (video total), "
        f"backward recoveries={bw_rec} (early={bw_early}), "
        f"forward recoveries={fw_rec} (early={fw_early}) "
        f"-> {ar.per_frame_id_masks_dir}")
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    gc.collect()
    try:
        del predictor
    except Exception:
        pass
    try:
        del inference_state
    except Exception:
        pass
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
