#!/usr/bin/env python3
"""Cycle-consistency post-processing: generate *_cycle.txt occlusion sidecars for
existing predictions.

For every frame B and every ID:
  1) read the existing frameB_<L>_id_XX_pred.txt (original-resolution coordinates, may contain nan)
  2) build the input exactly the same way as inference (black out other IDs + background fill + edge -> resize 832)
  3) backward matching: image0=B (keypoints0 = pred_B@832), image1=anchor
  4) cycle[k] = ||anchor_kpt[k]@832 - back_projection[k]|| (832 pixel space)

A larger cycle means the back-projection did not return to the anchor position -- typically
because the point is occluded or matched to the wrong individual.
Outputs <pred_root>/id_XX/frameB_<L>_id_XX_cycle.txt (one float per line, line order matches
pred.txt; nan means the point was already nan or the backward match returned nothing).

**Does not modify any existing pred/mconf file**, it only adds sidecars, which can be deleted
and recomputed at any time.

Frame numbering matches inference: the L in the pred filename is a 0-based logical frame
index, mapped by [sorted position] to frame files and masks (SAM3 mask frame_idx = frame file
sort position), independent of the numbers in the file names.

Origin: cycle_consist_postprocess_pack
        scripts/compute_cycle_consistency.py (adapted to this repo's layout and arguments)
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
# Reuse the preprocessing helpers from the inference script so backward-matching inputs are
# exactly identical to the forward ones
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
    """Frame files are sorted by file name; mask frame_idx / pred logical frame index equal that index here."""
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
                   help="Clean background used when other_id_fill=bg_image (same as inference); falls back to bg_mean if missing")
    p.add_argument("--blackout_dilate_px", type=int, default=2,
                   help="Dilation in pixels applied to erased masks before filling (same as inference, default 2)")
    p.add_argument("--no_draw_edge_input", action="store_true")
    p.add_argument("--edge_value", type=int, default=0)
    p.add_argument("--edge_width", type=int, default=2)
    return p.parse_args()


def build_input(gray: np.ndarray, mask: np.ndarray, masks_dir: Path, mask_idx: int,
                obj_id: int, ids: List[int], args, fill: float,
                target_size: Tuple[int, int],
                fill_img: Optional[np.ndarray] = None) -> np.ndarray:
    """Build the model input for a single individual (line-by-line isomorphic to the inference script)."""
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
        # Same as training: edges are drawn in 832 space, width controlled by the same edge_width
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
        # Template annotation mtime: any cycle file older than this is considered stale
        # (changing the template/IDs requires a recompute)
        tpl_mtime = Path(args.id_points).stat().st_mtime
    except OSError:
        tpl_mtime = 0.0
    shared_template = bool(args.shared_template)

    # ── Model ──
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

    # Exactly like inference: pred files are named by mask ID while anchors are named by
    # annotation ID, so the two may not line up. The inference side remaps via
    # align_ids_to_mask_ids; the same alignment must be done here, otherwise a
    # "normal ID remap" would be misjudged as occlusion (the back-projection distance
    # would be hundreds of pixels off).
    if int(args.auto_align_ids):
        if shared_template:
            # A single template has only one set of points; unannotated IDs mapping to
            # themselves would collide with the alignment result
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

    # Single-template mode: use only that animal's image/points as reference, comparing instance by instance
    if shared_template:
        if len(kpts_by_id) != 1:
            raise SystemExit(f"--shared_template requires exactly 1 ID in --id_points, got {len(kpts_by_id)}")
        anchor_ids: List[int] = [next(iter(kpts_by_id))]
    else:
        # ids are the instance IDs in the prediction directory (possibly already remapped
        # from annotation IDs by the inference-side auto-align); only instances that have
        # anchor points can have a back-projection distance
        anchor_ids = [i for i in ids if i in kpts_by_id]
        missing = [i for i in ids if i not in kpts_by_id]
        if missing:
            print(f"[cycle] no anchor points for pred IDs {missing}; skipping them", flush=True)
        if not anchor_ids:
            raise ValueError(
                f"no anchor points for any prediction ID {ids} "
                f"(anchor annotation IDs: {sorted(kpts_by_id)})")
    tmpl_of: Dict[int, int] = {i: (anchor_ids[0] if shared_template else i) for i in ids}

    # ── Anchor image inputs (one 832 input per ID + anchor coordinates in 832 space) ──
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

    # ── Frames to process: scan the pred files directly, sorted by logical frame index ──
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
    # Cover the whole clip by default (frames before the anchor also need backward matching).
    # The old default was anchor_frame + 1, which left predictions before the anchor without
    # a cycle sidecar, so those frames could never be flagged as occluded during visualization.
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
        # Resume support: skip only if the cycle file is newer than both this frame's pred
        # and the template annotation; otherwise stale results would be silently reused after
        # re-running inference or changing the template (once seen as "re-running changed nothing")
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
            # Frame side takes pred/mask by instance ID; template side (anchor image and
            # reference points) is looked up through the tmpl_of mapping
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
