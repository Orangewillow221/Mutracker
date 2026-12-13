#!/usr/bin/env python3
"""循环一致性后处理：给已有预测生成 *_cycle.txt 遮挡标记 sidecar。

对每个帧 B、每个 ID：
  1) 读已有 frameB_<L>_id_XX_pred.txt（原分辨率坐标，可能含 nan）
  2) 用与推理完全相同的方式构造输入（blackout 其他 ID + 背景填充 + 描边 → resize 832）
  3) 反向匹配：image0=B（keypoints0 = pred_B@832）、image1=anchor
  4) cycle[k] = ||anchor_kpt[k]@832 - back_projection[k]||（832 像素空间）

cycle 越大表示回投没有回到锚点位置 —— 典型原因是被遮挡或匹配到了错误的个体。
输出 <pred_root>/id_XX/frameB_<L>_id_XX_cycle.txt（每行一个浮点，行序与 pred.txt 一致；
nan 表示该点本来就是 nan 或反向匹配未返回）。

**不修改任何已有 pred/mconf 文件**，只新增 sidecar，可随时删除重算。

帧号约定与推理一致：pred 文件名里的 L 是 0 起逻辑帧号，按【排序位置】对应帧文件与
mask（SAM3 生成的 mask frame_idx = 帧文件排序位置），不依赖文件名里的数字。

来源：cycle_consist_postprocess_pack
      scripts/compute_cycle_consistency.py（已适配本仓库目录结构与参数）
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
# 复用推理脚本里的预处理 helper，保证反向匹配输入与正向完全一致
_INF_DIR = Path(__file__).resolve().parent
if str(_INF_DIR) not in sys.path:
    sys.path.insert(0, str(_INF_DIR))

from multimouse_match_anchor_to_all_frames import (  # noqa: E402
    align_ids_to_mask_ids,
    align_shared_template_id,
    apply_masked_only,
    background_fill_for,
    bg_mean_outside_union,
    blackout_other_except_current,
    draw_edge_on_gray,
    parse_id_points,
    read_gray,
    read_mask_bin,
    resize_points,
    union_masks_for_ids,
)
from tap.util import gui_notice  # noqa: E402

_FRAME_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def list_frame_files(frames_dir: Path) -> List[Path]:
    """帧文件按文件名排序；mask frame_idx / pred 逻辑帧号都等于这里的下标。"""
    return sorted(p for p in frames_dir.iterdir()
                  if p.is_file() and p.suffix.lower() in _FRAME_EXTS)


def read_pred_xy(path: Path) -> np.ndarray:
    rows: List[Tuple[float, float]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        if parts[0].lower() == "nan" or parts[1].lower() == "nan":
            rows.append((np.nan, np.nan))
            continue
        try:
            rows.append((float(parts[0]), float(parts[1])))
        except ValueError:
            rows.append((np.nan, np.nan))
    return np.array(rows, dtype=np.float64)


def save_cycle_txt(path: Path, vals: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for v in vals.tolist():
            if v is None or not np.isfinite(v):
                f.write("nan\n")
            else:
                f.write(f"{float(v):.6f}\n")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Cycle-consistency post-processing: write *_cycle.txt occlusion sidecars for "
                    "existing predictions.",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--frames_dir", required=True)
    p.add_argument("--masks_dir", required=True)
    p.add_argument("--pred_root", required=True,
                   help="Root directory of inference outputs (contains id_XX/frameB_*_pred.txt)")
    p.add_argument("--anchor_frame", type=int, required=True,
                   help="0-based logical frame index of the anchor frame (matches pred filenames)")
    p.add_argument("--ids", required=True, help="Comma-separated, e.g. 1,2")
    p.add_argument("--id_points", required=True,
                   help="Anchor coordinates, exactly the same as --id-points used for inference")
    p.add_argument("--ckpt_path", required=True)
    p.add_argument("--config_path", required=True)
    p.add_argument("--target_size", type=int, nargs=2, default=[832, 832])
    p.add_argument("--gpu_id", type=str, default="0")
    p.add_argument("--start_frame", type=int, default=None,
                   help="Start logical frame index (default: anchor+1)")
    p.add_argument("--end_frame", type=int, default=None, help="End logical frame index (inclusive)")
    p.add_argument("--step", type=int, default=1)
    p.add_argument("--overwrite", action="store_true",
                   help="Recompute existing cycle files (skipped by default, enabling resume)")

    p.add_argument("--masked_only", action="store_true")
    p.add_argument("--auto_align_ids", type=int, default=1,
                   help="Same as inference: remap anchor points to mask IDs using the anchor frame masks (default: on)")
    p.add_argument("--shared_template", action="store_true",
                   help="Same as inference single-template mode: provide points for 1 animal only, compare per instance")
    p.add_argument("--blackout_other_ids", action="store_true")
    p.add_argument("--other_id_fill", choices=["black", "bg_mean", "bg_image"], default="black")
    p.add_argument("--background_path", default=None,
                   help="other_id_fill=bg_image 时使用的纯净背景（与推理一致），缺失回退 bg_mean")
    p.add_argument("--blackout_dilate_px", type=int, default=2,
                   help="填充前被抹掉 mask 的膨胀像素（与推理一致，默认 2）")
    p.add_argument("--no_draw_edge_input", action="store_true")
    p.add_argument("--edge_value", type=int, default=0)
    p.add_argument("--edge_width", type=int, default=2)
    return p.parse_args()


def build_input(gray: np.ndarray, mask: np.ndarray, masks_dir: Path, mask_idx: int,
                obj_id: int, ids: List[int], args, fill: float,
                target_size: Tuple[int, int],
                fill_img: Optional[np.ndarray] = None) -> np.ndarray:
    """构造单只个体的模型输入（与推理脚本逐行同构）。"""
    img = gray.copy()
    if args.blackout_other_ids:
        for oid in ids:
            if oid == obj_id:
                continue
            mp = masks_dir / f"frame_{mask_idx:06d}_id_{oid}.png"
            if mp.exists():
                blackout_other_except_current(img, read_mask_bin(mp), mask,
                                              fill_value=fill, fill_img=fill_img,
                                              dilate_px=int(args.blackout_dilate_px))
    img_r = cv2.resize(img, target_size)
    mask_r = None
    if not args.no_draw_edge_input or args.masked_only:
        mask_r = cv2.resize((mask > 0).astype(np.uint8), target_size,
                            interpolation=cv2.INTER_NEAREST)
    if not args.no_draw_edge_input:
        # 与训练一致：描边在 832 空间做，宽度由同一个 edge_width 控制
        img_r = draw_edge_on_gray(img_r, mask_r, edge_value=int(args.edge_value),
                                  edge_width=int(args.edge_width))
    if args.masked_only:
        img_r = apply_masked_only(img_r, mask_r)
    return img_r


def main() -> int:
    args = parse_args()
    frames_dir = Path(args.frames_dir)
    masks_dir = Path(args.masks_dir)
    pred_root = Path(args.pred_root)
    if not frames_dir.is_dir():
        print(f"ERROR: frames directory not found: {frames_dir}", file=sys.stderr)
        return 2
    if not pred_root.is_dir():
        print(f"ERROR: predictions directory not found: {pred_root} (run inference first)", file=sys.stderr)
        return 3

    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu_id)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    target_size = (int(args.target_size[0]), int(args.target_size[1]))

    ids: List[int] = [int(x.strip()) for x in args.ids.split(",") if x.strip()]
    kpts_by_id = parse_id_points(args.id_points)
    try:
        # 模板标注更新时间：比它旧的 cycle 文件一律视为过期（改了模板/ID 后必须重算）
        tpl_mtime = Path(args.id_points).stat().st_mtime
    except OSError:
        tpl_mtime = 0.0
    shared_template = bool(args.shared_template)

    # ── 模型 ──
    from src.config.default import get_cfg_defaults
    from src.lightning.lightning_loftr_rmse import PL_LoFTR

    config = get_cfg_defaults()
    config.merge_from_file(args.config_path)
    if config.LOFTR.COARSE.NPE is None:
        config.LOFTR.COARSE.NPE = [832, 832, 832, 832]
    model = PL_LoFTR.load_from_checkpoint(args.ckpt_path, config=config, strict=False)
    model.eval().to(device)

    frame_files = list_frame_files(frames_dir)
    if not frame_files:
        print(f"ERROR: frames directory contains no images: {frames_dir}", file=sys.stderr)
        return 4

    anchor_frame = int(args.anchor_frame)
    anchor_mask_idx = anchor_frame
    if anchor_frame >= len(frame_files):
        print(f"ERROR: anchor frame {anchor_frame} exceeds frame count {len(frame_files)}", file=sys.stderr)
        return 5
    imgA_orig = read_gray(frame_files[anchor_frame])
    original_size = (imgA_orig.shape[1], imgA_orig.shape[0])

    # 与推理完全一致：pred 文件按 mask ID 命名，锚点按标注 ID 命名，两者可能对不上。
    # 推理侧靠 align_ids_to_mask_ids 重映射；这里必须做同样的对齐，否则会把
    # "正常的 ID 重映射" 误判成遮挡（回投距离会大几百像素）。
    if int(args.auto_align_ids):
        if shared_template:
            # 单模板只有一份点，未标注 ID 默认映射自己会与对齐结果撞车
            _template_src_id = next(iter(kpts_by_id)) if len(kpts_by_id) == 1 else None
            kpts_by_id = align_shared_template_id(
                kpts_by_id, ids, masks_dir, anchor_mask_idx)
            _tpl_id = next(iter(kpts_by_id))
            if _template_src_id is not None and _tpl_id != _template_src_id:
                mapping = f"{_template_src_id} -> {_tpl_id}"
                gui_notice("id_auto_align", f"{pred_root.name}:single:{mapping}",
                           video=pred_root.name, mode="single", mapping=mapping)
        else:
            kpts_by_id, _id_map = align_ids_to_mask_ids(
                kpts_by_id, masks_dir, anchor_mask_idx)
            changed = {u: t for u, t in _id_map.items() if u != t}
            if changed:
                mapping = ", ".join(f"{u} -> {t}" for u, t in sorted(changed.items()))
                gui_notice("id_auto_align", f"{pred_root.name}:multi:{mapping}",
                           video=pred_root.name, mode="multi", mapping=mapping)

    # 单模板模式：只用那一只的图/点做基准，逐实例比较
    if shared_template:
        if len(kpts_by_id) != 1:
            raise SystemExit(f"--shared_template requires exactly 1 ID in --id_points, got {len(kpts_by_id)}")
        anchor_ids: List[int] = [next(iter(kpts_by_id))]
    else:
        # ids 是预测目录里的实例 ID（可能已被推理侧 auto-align 从标注 ID 重映射过），
        # 只有拿得到锚点的实例才能算回投距离
        anchor_ids = [i for i in ids if i in kpts_by_id]
        missing = [i for i in ids if i not in kpts_by_id]
        if missing:
            print(f"[cycle] no anchor points for pred IDs {missing}; skipping them", flush=True)
        if not anchor_ids:
            raise ValueError(
                f"no anchor points for any prediction ID {ids} "
                f"(anchor annotation IDs: {sorted(kpts_by_id)})")
    tmpl_of: Dict[int, int] = {i: (anchor_ids[0] if shared_template else i) for i in ids}

    # ── 锚点图输入（每个 ID 一张 832 输入 + 832 空间锚点坐标）──
    fill_anchor = 0.0
    bg_anchor: Optional[np.ndarray] = None
    if args.blackout_other_ids and args.other_id_fill in ("bg_mean", "bg_image"):
        fill_anchor = bg_mean_outside_union(
            imgA_orig, union_masks_for_ids(masks_dir, anchor_mask_idx, ids))
        if args.other_id_fill == "bg_image":
            bg_anchor = background_fill_for(imgA_orig, args.background_path)
            if bg_anchor is None:
                print(f"[cycle] clean background unavailable ({args.background_path}); "
                      "fallback to bg_mean", flush=True)
                gui_notice("background_fallback", f"{pred_root.name}:background_fallback",
                           video=pred_root.name)

    anchor_inputs: Dict[int, np.ndarray] = {}
    anchor_kpts_832: Dict[int, np.ndarray] = {}
    for oid in anchor_ids:
        mp = masks_dir / f"frame_{anchor_mask_idx:06d}_id_{oid}.png"
        if not mp.exists():
            print(f"[warn] anchor frame missing mask for id={oid}; skipping this ID", file=sys.stderr)
            continue
        maskA = read_mask_bin(mp)
        if maskA.shape[:2] != imgA_orig.shape[:2]:
            raise RuntimeError(f"Anchor mask size mismatch: id={oid}")
        anchor_inputs[oid] = build_input(
            imgA_orig, maskA, masks_dir, anchor_mask_idx, oid, ids, args,
            fill_anchor, target_size, fill_img=bg_anchor)
        anchor_kpts_832[oid] = resize_points(
            kpts_by_id[oid], original_size, target_size).astype(np.float64)

    # ── 待处理帧：直接扫 pred 文件，按逻辑帧号排序 ──
    todo: List[int] = []
    for oid in ids:
        d = pred_root / f"id_{oid:02d}"
        if not d.is_dir():
            continue
        for f in d.glob("frameB_*_pred.txt"):
            try:
                todo.append(int(f.stem.split("_")[1]))
            except (IndexError, ValueError):
                continue
    todo = sorted(set(todo))
    # 默认覆盖整段视频（anchor 之前的帧也要做反向匹配）。
    # 之前默认 anchor_frame + 1，导致 anchor 之前的预测没有 cycle sidecar，
    # 可视化时那些帧永远不会被判为遮挡。
    start_frame = args.start_frame if args.start_frame is not None else 0
    end_frame = args.end_frame if args.end_frame is not None else (len(frame_files) - 1)
    frame_seq = [f for f in todo
                 if start_frame <= f <= end_frame and f != anchor_frame
                 and f % max(1, args.step) == 0]

    print(f"[cycle] ids={ids} frames {start_frame}..{end_frame} step={args.step} "
          f"{len(frame_seq)} frames total; device {device}", flush=True)

    n_done = 0
    n_skip = 0
    for logical in frame_seq:
        if logical >= len(frame_files):
            continue
        anchor_cycle_paths = {
            oid: pred_root / f"id_{oid:02d}" / f"frameB_{logical:06d}_id_{oid:02d}_cycle.txt"
            for oid in ids
        }
        # 断点续跑：只有 cycle 文件比本帧 pred 和模板标注都新才跳过，
        # 否则重跑推理/改模板后旧结果会被静默沿用（曾表现为"重跑一次结果没变"）
        ref_mtime = tpl_mtime
        for oid in ids:
            pp = pred_root / f"id_{oid:02d}" / f"frameB_{logical:06d}_id_{oid:02d}_pred.txt"
            try:
                ref_mtime = max(ref_mtime, pp.stat().st_mtime)
            except OSError:
                pass

        def _fresh() -> bool:
            for p in anchor_cycle_paths.values():
                try:
                    if p.stat().st_mtime < ref_mtime:
                        return False
                except OSError:
                    return False
            return True

        if not args.overwrite and _fresh():
            n_skip += 1
            continue

        imgB_orig = read_gray(frame_files[logical])
        if imgB_orig.shape[:2] != imgA_orig.shape[:2]:
            continue

        fill_b = 0.0
        bg_b: Optional[np.ndarray] = None
        if args.blackout_other_ids and args.other_id_fill in ("bg_mean", "bg_image"):
            fill_b = bg_mean_outside_union(
                imgB_orig, union_masks_for_ids(masks_dir, logical, ids))
            if args.other_id_fill == "bg_image":
                bg_b = background_fill_for(imgB_orig, args.background_path)

        for oid in ids:
            # 帧侧按实例 ID 取 pred/mask；模板侧（anchor 图与基准点）按 tmpl_of 映射
            tpl = tmpl_of[oid]
            if tpl not in anchor_inputs:
                continue
            pred_path = pred_root / f"id_{oid:02d}" / f"frameB_{logical:06d}_id_{oid:02d}_pred.txt"
            if not pred_path.is_file():
                continue
            mpB = masks_dir / f"frame_{logical:06d}_id_{oid}.png"
            if not mpB.exists():
                continue
            maskB = read_mask_bin(mpB)
            if maskB.shape[:2] != imgB_orig.shape[:2]:
                continue

            imgB_r = build_input(imgB_orig, maskB, masks_dir, logical, oid, ids, args,
                                fill_b, target_size, fill_img=bg_b)

            pred_orig = read_pred_xy(pred_path)
            n_kp = int(pred_orig.shape[0])
            pred_832 = resize_points(pred_orig, original_size, target_size).astype(np.float64)
            finite = np.isfinite(pred_832).all(axis=1)
            cycle = np.full(n_kp, np.nan, dtype=np.float64)

            if finite.sum() >= 1:
                kpts0 = pred_832[finite].astype(np.float32)
                img0_t = torch.from_numpy(imgB_r).unsqueeze(0).unsqueeze(0).float().to(device) / 255.0
                img1_t = torch.from_numpy(anchor_inputs[tpl]).unsqueeze(0).unsqueeze(0).float().to(device) / 255.0
                kpts0_t = torch.from_numpy(kpts0).float().to(device)
                batch = {
                    "image0": img0_t,
                    "image1": img1_t,
                    "keypoints0": [kpts0_t],
                    "keypoints1": [kpts0_t],
                }
                with torch.no_grad():
                    with torch.autocast(enabled=bool(config.LOFTR.MP), device_type="cuda"):
                        model.matcher(batch)

                mkpts1 = batch.get("mkpts1_f", None)
                m_bids = batch.get("m_bids", None)
                if mkpts1 is not None and m_bids is not None:
                    b_mask = m_bids.detach().cpu().numpy() == 0
                    back = mkpts1.detach().cpu().numpy()[b_mask].astype(np.float64)
                    if back.shape[0] == kpts0.shape[0]:
                        ref = anchor_kpts_832[tpl]
                        for i_local, k in enumerate(np.where(finite)[0]):
                            cycle[k] = float(np.hypot(back[i_local, 0] - ref[k, 0],
                                                      back[i_local, 1] - ref[k, 1]))

            save_cycle_txt(anchor_cycle_paths[oid], cycle)

        n_done += 1
        if n_done % 25 == 0:
            print(f"[cycle] {n_done}/{len(frame_seq)} frames (logical={logical})", flush=True)

    print(f"[cycle] done: {n_done} frames computed, {n_skip} skipped as existing", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
