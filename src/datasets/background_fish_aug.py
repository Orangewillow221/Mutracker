"""
Fish-specific augmentation for AugmentedObjectDataset (zebrafish in petri dish).

Does NOT modify src/datasets/background.py — imports shared helpers only.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import albumentations as A
import cv2
import numpy as np

from src.datasets.background import AugmentedObjectDataset, UniformBend, create_augmentation_pipeline

# Mild: translation-dominant (default fish01_v1 on GPU 1,2).
FISH_AUG_CONFIG_MILD: Dict = {
    # Primary geometry — one Affine (translate + slight scale/rotate), not full 180° spin.
    "affine_translate": 0.14,
    "affine_scale": 0.06,
    "affine_rotate": 10,
    "affine_p": 0.92,
    "horizontal_flip": True,
    "vertical_flip": False,
    # Legacy keys kept off (use affine_* above instead).
    "rotate_limit": 0,
    "scale_limit": 0,
    "shift_limit": 0,
    # Tail-like local warp (elastic); whole-body uniform bend stays off by default.
    "elastic_transform": True,
    "elastic_alpha": 10.0,
    "elastic_sigma": 3.5,
    "elastic_p": 0.32,
    "uniform_bend": False,
    "bend_factor": 0.14,
    "bend_direction": "horizontal",
    "uniform_bend_p": 0.25,
    "radial_distortion": False,
    "grid_distortion": False,
    "brightness_contrast": True,
    "brightness_limit": 0.22,
    "contrast_limit": 0.22,
    "color_jitter": True,
    "color_jitter_brightness": 0.18,
    "color_jitter_contrast": 0.22,
    "color_jitter_saturation": 0.04,
    "color_jitter_hue": 0.01,
    "gaussian_blur": True,
    "blur_limit": 3,
    "noise_limit": 0.01,
    "cutout": False,
}

# Strong: mouse-like pipeline but weaker (no 360 spin, single bend, no cutout, lower distortion).
FISH_AUG_CONFIG_STRONG: Dict = {
    "affine_translate": 0,
    "affine_scale": 0,
    "affine_rotate": 0,
    "affine_p": 0,
    "horizontal_flip": True,
    "vertical_flip": False,
    "rotate_limit": 180,
    "rotate_p": 0.88,
    "scale_limit": 0.10,
    "shift_limit": 0.06,
    "grid_distortion": True,
    "grid_distortion_steps": 5,
    "grid_distortion_limit": 0.22,
    "grid_distortion_p": 0.32,
    "radial_distortion": True,
    "radial_distortion_k1": 0.36,
    "radial_distortion_k2": 0.14,
    "radial_distortion_p": 0.42,
    "uniform_bend": True,
    "bend_factor": 0.22,
    "bend_direction": "horizontal",
    "uniform_bend_p": 0.42,
    "uniform_bend_repeats": 1,
    "elastic_transform": True,
    "elastic_alpha": 14.0,
    "elastic_sigma": 4.0,
    "elastic_p": 0.38,
    "brightness_contrast": True,
    "brightness_limit": 0.28,
    "contrast_limit": 0.28,
    "color_jitter": True,
    "color_jitter_brightness": 0.22,
    "color_jitter_contrast": 0.28,
    "color_jitter_saturation": 0.12,
    "color_jitter_hue": 0.04,
    "gaussian_blur": True,
    "blur_limit": 5,
    "noise_limit": 0.018,
    "cutout": False,
}

# Same aug_config as src/lightning/data_ours.py (OurDataModule / train.py).
# Uses create_augmentation_pipeline from background.py via _pipeline marker.
MOUSE_AUG_CONFIG: Dict = {
    "_pipeline": "background",
    "rotate_limit": 360,
    "scale_limit": 0,
    "shear_limit": 0.0,
    "shift_limit": 0,
    "radial_distortion": True,
    "radial_distortion_p": 0.5,
    "radial_distortion_k1": 0.5,
    "radial_distortion_k2": 0.25,
    "brightness_contrast": False,
    "blur_limit": 0,
    "grid_distortion": True,
    "grid_distortion_steps": 5,
    "grid_distortion_limit": 0.3,
    "color_jitter": True,
    "color_jitter_brightness": 0.3,
    "color_jitter_contrast": 0.3,
    "color_jitter_saturation": 0.4,
    "color_jitter_hue": 0.3,
    "noise_limit": 0.02,
    "cutout": False,
    "cutout_max_holes": 8,
    "uniform_bend": True,
}

FISH_AUG_CONFIG = FISH_AUG_CONFIG_MILD

FISH_AUG_PRESETS: Dict[str, Dict] = {
    "mild": FISH_AUG_CONFIG_MILD,
    "strong": FISH_AUG_CONFIG_STRONG,
    "mouse": MOUSE_AUG_CONFIG,
}


def get_fish_aug_config(preset: str = "mild") -> Dict:
    key = (preset or "mild").lower()
    if key not in FISH_AUG_PRESETS:
        raise ValueError(f"Unknown fish aug preset '{preset}'; choose from {list(FISH_AUG_PRESETS)}")
    return dict(FISH_AUG_PRESETS[key])


def create_fish_augmentation_pipeline(aug_config: Optional[Dict] = None, apply_to_mask: bool = True):
    """Albumentations pipeline: translation-dominant fish motion + optional mild tail warp."""
    cfg = dict(FISH_AUG_CONFIG)
    if aug_config:
        cfg.update(aug_config)

    transforms = []

    if cfg.get("horizontal_flip", False):
        transforms.append(A.HorizontalFlip(p=0.5))
    if cfg.get("vertical_flip", False):
        transforms.append(A.VerticalFlip(p=0.35))

    t = float(cfg.get("affine_translate", 0) or 0)
    s = float(cfg.get("affine_scale", 0) or 0)
    r = float(cfg.get("affine_rotate", 0) or 0)
    if t > 0 or s > 0 or r > 0:
        transforms.append(
            A.Affine(
                translate_percent={"x": (-t, t), "y": (-t, t)},
                scale=(1.0 - s, 1.0 + s) if s > 0 else 1.0,
                rotate=(-r, r) if r > 0 else 0,
                shear=0,
                p=float(cfg.get("affine_p", 0.9)),
                mode=cv2.BORDER_REPLICATE,
            )
        )

    # Backward-compatible separate ops (older configs).
    if cfg.get("rotate_limit", 0) > 0:
        transforms.append(
            A.Rotate(
                limit=cfg["rotate_limit"],
                p=float(cfg.get("rotate_p", 0.4)),
                border_mode=cv2.BORDER_REPLICATE,
            )
        )
    if cfg.get("scale_limit", 0) > 0:
        transforms.append(A.RandomScale(scale_limit=cfg["scale_limit"], p=0.5))
    if cfg.get("shift_limit", 0) > 0:
        transforms.append(
            A.Affine(
                translate_percent={"x": (-cfg["shift_limit"], cfg["shift_limit"]),
                                   "y": (-cfg["shift_limit"], cfg["shift_limit"])},
                scale=1.0,
                rotate=0,
                shear=0,
                p=0.5,
                mode=cv2.BORDER_REPLICATE,
            )
        )

    if cfg.get("elastic_transform", False):
        transforms.append(
            A.ElasticTransform(
                alpha=float(cfg.get("elastic_alpha", 10.0)),
                sigma=float(cfg.get("elastic_sigma", 3.5)),
                alpha_affine=0,
                border_mode=cv2.BORDER_REPLICATE,
                p=float(cfg.get("elastic_p", 0.32)),
            )
        )

    if cfg.get("uniform_bend", False):
        bend_p = float(cfg.get("uniform_bend_p", 0.25))
        for _ in range(int(cfg.get("uniform_bend_repeats", 1))):
            transforms.append(
                UniformBend(
                    bend_factor=float(cfg.get("bend_factor", 0.14)),
                    direction=cfg.get("bend_direction", "horizontal"),
                    wave_type=cfg.get("bend_type", "quadratic"),
                    p=bend_p,
                )
            )

    if cfg.get("grid_distortion", False):
        transforms.append(
            A.GridDistortion(
                num_steps=int(cfg.get("grid_distortion_steps", 5)),
                distort_limit=float(cfg.get("grid_distortion_limit", 0.22)),
                border_mode=cv2.BORDER_REPLICATE,
                p=float(cfg.get("grid_distortion_p", 0.32)),
            )
        )

    if cfg.get("radial_distortion", False):
        transforms.append(
            A.OpticalDistortion(
                distort_limit=cfg.get("radial_distortion_k1", 0.22),
                shift_limit=cfg.get("radial_distortion_k2", 0.08),
                interpolation=cv2.INTER_LINEAR,
                border_mode=cv2.BORDER_REPLICATE,
                p=cfg.get("radial_distortion_p", 0.4),
            )
        )

    if cfg.get("brightness_contrast", False):
        transforms.append(
            A.RandomBrightnessContrast(
                brightness_limit=cfg.get("brightness_limit", 0.25),
                contrast_limit=cfg.get("contrast_limit", 0.25),
                p=0.6,
            )
        )

    if cfg.get("color_jitter", False):
        transforms.append(
            A.ColorJitter(
                brightness=cfg.get("color_jitter_brightness", 0.2),
                contrast=cfg.get("color_jitter_contrast", 0.25),
                saturation=cfg.get("color_jitter_saturation", 0.05),
                hue=cfg.get("color_jitter_hue", 0.02),
                p=0.5,
            )
        )

    if cfg.get("gaussian_blur", False):
        transforms.append(A.GaussianBlur(blur_limit=(3, cfg.get("blur_limit", 3)), p=0.25))

    if cfg.get("noise_limit", 0) > 0:
        transforms.append(
            A.GaussNoise(
                var_limit=(5.0, cfg["noise_limit"] * 255.0),
                p=float(cfg.get("noise_p", 0.25)),
            )
        )

    if cfg.get("cutout", False):
        transforms.append(
            A.CoarseDropout(
                max_holes=int(cfg.get("cutout_max_holes", 6)),
                max_height=3,
                max_width=3,
                min_holes=1,
                min_height=1,
                min_width=1,
                fill_value=0,
                mask_fill_value=0,
                p=float(cfg.get("cutout_p", 0.25)),
            )
        )

    keypoint_params = A.KeypointParams(format="xyas", remove_invisible=False, angle_in_degrees=True)

    if apply_to_mask:
        return A.Compose(
            transforms,
            additional_targets={"mask": "mask"},
            keypoint_params=keypoint_params,
        )
    return A.Compose(transforms, keypoint_params=keypoint_params)


class AugmentedFishObjectDataset(AugmentedObjectDataset):
    """
    Same as AugmentedObjectDataset but:
    - fish-tuned augmentation pipeline
    - supports flat numeric names, id-prefix names, and id_XX/images/ layout
    """

    def __init__(
        self,
        obj_mask_dir: str,
        target_size: Tuple[int, int] = (832, 832),
        num_keypoints: int = 200,
        aug_config: Optional[Dict] = None,
        min_keypoints: int = 6,
        use_background: bool = True,
        background_dir: Optional[str] = None,
        background_scale: float = 1.0,
        subsample_size: Optional[int] = None,
        subsample_seed: int = 66,
    ):
        cfg = dict(aug_config or {})
        pipeline_kind = cfg.pop("_pipeline", "fish")
        self._fish_aug_config = cfg
        super().__init__(
            obj_mask_dir=obj_mask_dir,
            target_size=target_size,
            num_keypoints=num_keypoints,
            aug_config=cfg,
            min_keypoints=min_keypoints,
            use_background=use_background,
            background_dir=background_dir,
            background_scale=background_scale,
            subsample_size=subsample_size,
            subsample_seed=subsample_seed,
        )
        if pipeline_kind == "background":
            self.aug_pipeline = create_augmentation_pipeline(cfg, apply_to_mask=True)
        else:
            self.aug_pipeline = create_fish_augmentation_pipeline(
                self._fish_aug_config, apply_to_mask=True
            )

    def _find_object_files(self) -> List[Path]:
        root = self.obj_mask_dir
        found: List[Path] = []

        for pattern in ("*.jpg", "*.jpeg", "*.png"):
            for f in root.glob(pattern):
                if f.is_file() and "_mask" not in f.stem.lower():
                    found.append(f)

        for sub in sorted(root.glob("id_*")):
            if not sub.is_dir():
                continue
            img_dir = sub / "images"
            search_dir = img_dir if img_dir.is_dir() else sub
            for pattern in ("*.jpg", "*.jpeg", "*.png"):
                for f in search_dir.glob(pattern):
                    if f.is_file() and "_mask" not in f.stem.lower():
                        found.append(f)

        uniq = sorted(set(found))
        logging.info(f"[FishDataset] {len(uniq)} object images under {root}")
        return uniq

    def _find_mask_file(self, obj_file: Path) -> Path:
        """Support prepare_multimouse layout: id_XX/masks/000123.png."""
        obj_file = Path(obj_file)
        stem = obj_file.stem
        parent = obj_file.parent
        if parent.name == "images" and parent.parent.name.startswith("id_"):
            for name in (f"{stem}_mask.png", f"{stem}.png"):
                cand = parent.parent / "masks" / name
                if cand.exists():
                    return cand
        return super()._find_mask_file(obj_file)
