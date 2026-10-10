#!/usr/bin/env python3
"""Flatten multimouse material (id_XX/images+masks) into flat jpg+_mask for generate_val_set.

Example::

    python scripts/flatten_multimouse_material.py \\
      --material_dir data/ourdataset/3mice420433_material \\
      --output_dir data/ourdataset/3mice420433_flat_valsrc \\
      --holdout_per_id 12 --seed 12345

    # Then build simulated val pairs (drives val_loss / ckpt selection):
    python scripts/generate_val_set.py \\
      --source_dir data/ourdataset/3mice420433_flat_valsrc \\
      --output_dir data/our_val_pairs_3mice420433 \\
      --num_samples 400 --seed 12345 \\
      --num_keypoints 12 --min_keypoints 8 --kpt_sampling spread --overwrite
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
from pathlib import Path


def _list_frames(id_dir: Path):
    img_dir = id_dir / "images"
    mask_dir = id_dir / "masks"
    if not img_dir.is_dir():
        return []
    frames = []
    for img in sorted(img_dir.glob("*.png")) + sorted(img_dir.glob("*.jpg")):
        stem = img.stem
        mask = mask_dir / f"{stem}.png"
        if not mask.is_file():
            mask = mask_dir / f"{stem}.jpg"
        if mask.is_file():
            frames.append((img, mask))
    return frames


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--material_dir", type=Path, required=True)
    ap.add_argument("--output_dir", type=Path, required=True)
    ap.add_argument(
        "--holdout_per_id",
        type=int,
        default=0,
        help="If >0, randomly hold out N frames per id (for valsrc). 0 = copy all.",
    )
    ap.add_argument(
        "--train_output_dir",
        type=Path,
        default=None,
        help="Optional: write remaining frames (not held out) here as flat train material.",
    )
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument(
        "--ids",
        type=str,
        default="",
        help="Comma-separated id numbers (e.g. 1,2,3). Empty = all id_* dirs.",
    )
    args = ap.parse_args()

    root = args.material_dir
    if not root.is_dir():
        raise SystemExit(f"material_dir not found: {root}")

    id_dirs = sorted(root.glob("id_*"))
    if args.ids.strip():
        want = {f"id_{int(x):02d}" for x in args.ids.split(",") if x.strip()}
        id_dirs = [d for d in id_dirs if d.name in want]

    if not id_dirs:
        # Already flat? copy jpg+_mask
        flat_imgs = list(root.glob("*.jpg")) + list(root.glob("*.png"))
        flat_imgs = [p for p in flat_imgs if "_mask" not in p.name]
        if not flat_imgs:
            raise SystemExit(f"No id_* or flat images under {root}")
        print(f"[flat-input] {len(flat_imgs)} images under {root}")
        id_dirs = []

    if args.output_dir.exists() and any(args.output_dir.iterdir()) and not args.overwrite:
        raise SystemExit(f"output_dir not empty (use --overwrite): {args.output_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.train_output_dir is not None:
        args.train_output_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(args.seed)
    meta = {"material_dir": str(root), "seed": args.seed, "holdout_per_id": args.holdout_per_id, "ids": {}}

    # Copy shared background if present
    bg_src = root / "background"
    if bg_src.is_dir():
        for dst in filter(None, [args.output_dir, args.train_output_dir]):
            bg_dst = dst / "background"
            if bg_dst.exists() and args.overwrite:
                shutil.rmtree(bg_dst)
            if not bg_dst.exists():
                shutil.copytree(bg_src, bg_dst)

    out_idx = 0
    train_idx = 0

    def _write(dst_root: Path, idx: int, img: Path, mask: Path, prefix: str):
        stem = f"{prefix}{idx:06d}"
        # Always jpg + _mask.png for AugmentedObjectDataset / generate_val_set
        img_out = dst_root / f"{stem}.jpg"
        mask_out = dst_root / f"{stem}_mask.png"
        im = __import__("cv2").imread(str(img), __import__("cv2").IMREAD_COLOR)
        mk = __import__("cv2").imread(str(mask), __import__("cv2").IMREAD_GRAYSCALE)
        if im is None or mk is None:
            raise RuntimeError(f"failed read {img} / {mask}")
        __import__("cv2").imwrite(str(img_out), im)
        __import__("cv2").imwrite(str(mask_out), mk)
        return stem

    if not id_dirs:
        # Flat root
        pairs = []
        for img in sorted(root.glob("*.jpg")) + sorted(root.glob("*.png")):
            if "_mask" in img.name:
                continue
            mask = root / f"{img.stem}_mask.png"
            if not mask.is_file():
                mask = root / f"{img.stem}_mask.jpg"
            if mask.is_file():
                pairs.append((img, mask))
        if args.holdout_per_id > 0 and len(pairs) > args.holdout_per_id:
            hold = set(rng.sample(range(len(pairs)), args.holdout_per_id))
        else:
            hold = set(range(len(pairs))) if args.holdout_per_id > 0 else set()
            if args.holdout_per_id <= 0:
                hold = set(range(len(pairs)))
        for i, (img, mask) in enumerate(pairs):
            if i in hold or args.holdout_per_id <= 0:
                _write(args.output_dir, out_idx, img, mask, "")
                out_idx += 1
            elif args.train_output_dir is not None:
                _write(args.train_output_dir, train_idx, img, mask, "")
                train_idx += 1
        meta["flat"] = {"n_out": out_idx, "n_train": train_idx}
    else:
        for id_dir in id_dirs:
            frames = _list_frames(id_dir)
            if not frames:
                print(f"[skip] empty {id_dir}")
                continue
            if args.holdout_per_id > 0:
                n = min(args.holdout_per_id, len(frames))
                hold_idx = set(rng.sample(range(len(frames)), n))
            else:
                hold_idx = set(range(len(frames)))
            id_meta = {"n_frames": len(frames), "holdout": sorted(hold_idx), "written": []}
            for i, (img, mask) in enumerate(frames):
                prefix = f"{id_dir.name}_"
                if i in hold_idx:
                    stem = _write(args.output_dir, out_idx, img, mask, prefix)
                    id_meta["written"].append(stem)
                    out_idx += 1
                elif args.train_output_dir is not None:
                    _write(args.train_output_dir, train_idx, img, mask, prefix)
                    train_idx += 1
            meta["ids"][id_dir.name] = id_meta
            print(f"[{id_dir.name}] holdout={len(hold_idx)}/{len(frames)} -> valsrc cumulative {out_idx}")

    (args.output_dir / "flatten_meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"Wrote {out_idx} flat frames -> {args.output_dir}")
    if args.train_output_dir is not None:
        print(f"Wrote {train_idx} train frames -> {args.train_output_dir}")


if __name__ == "__main__":
    main()
