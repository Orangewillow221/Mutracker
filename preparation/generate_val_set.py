"""Generate a static (pair-mode) validation set with augmentation-derived GT.

**Single workflow** (same as training): load one object+mask from
``--source_dir``, build a fixed template ``img0`` by pasting the un-augmented
object onto a centered background and resizing to ``--target_size``, sample
(or optionally load) keypoints once, then for each pair generate ``img1`` by
augmenting the object and pasting onto a random background.

**When only one frame of manual GT exists**, other video frames cannot serve as true correspondences (the same semantic annotation is missing). This script, **without changing img0 / kpts0**, increases the difficulty and diversity of **img1** via the switches below:

- ``--aug_tier``: stack an intensity tier on top of the training default config (stronger grid distortion, optical distortion always applied, etc.).
- ``--probe_geom_passes``: apply **several chained rounds** of geometric augmentation to the object crop (keypoints tracked throughout),
  equivalent to more complex deformation combinations.
- ``--probe_post_blur_max``: apply a **light Gaussian blur to img1 only** on the final 832 image (coordinates unchanged),
  raising appearance difficulty.
- ``--template_indices``: build one set of ``img0``+mask sample points on **multiple source objects** and **round-robin** the
  ``num_samples`` across the list (each pair still comes from the same source object, GT is derived from the augmentation chain, which is valid).
- ``--kpt_sampling spread``: **farthest-point greedy** sampling over the mask foreground, so that a few points (e.g. 12)
  are more spread out on the object; use together with ``--num_keypoints 12``.
- ``--kpt_sampling uniform``: divide the mask bounding box into a grid and **take one foreground point per cell** (more spatially uniform),
  suitable for dense correspondences such as ``--num_keypoints 50``.
- ``--all_images``: generate several pairs for **every** object image under ``source_dir`` (see ``--aug_per_image``);
  ``num_samples`` is overridden as ``frame count * aug_per_image``.
- ``--aug_per_image K`` (requires ``--all_images``): fix ``img0`` per source image and generate ``K`` ``img1`` samples for the same keypoint set
  with **independent randomness** (i.e. K random augmentations per image); in the output directory index,
  ``out_idx // K`` is the source frame index and ``out_idx % K`` is which augmentation of that frame.
- ``--foreground_crop``: (optional) crop to a patch by the mask bounding box before augmenting. **Off by default**: in that case the full frame
  and its corresponding ``*_mask.png`` from ``source_dir`` are used as-is, consistent with the annotation and never cut off by a bbox.
  If cropping is still enabled, combine with ``--foreground_bbox_dilate`` to dilate before computing the bbox, which reduces long thin limbs being cut at the edge.

Output layout::

    <output_dir>/
        000000/
            img0.png            # the template for this pair (identical across pairs for a single source; varies with template round-robin for multiple sources)
            img1.png            # augmented probe for this pair
            keypoints.txt       # one line per kp:  "x0 y0 x1 y1"
            pair_meta.json      # optional: --write_pair_meta -> source jpg / mask file names
        ...
        meta.txt

Example::

    python scripts/generate_val_set.py \\
        --source_dir /path/to/holdout_or_train_root \\
        --output_dir data/our_val_pairs \\
        --num_samples 200 --seed 12345 --template_idx 0

    # stronger probe (recommended when only a fixed img0+GT is available)
    python scripts/generate_val_set.py ... \\
        --aug_tier hard --probe_geom_passes 2 --probe_post_blur_max 5

    # multiple source images + 12 spread-out points
    python scripts/generate_val_set.py ... \\
        --template_indices 0,1,2,3,4 --num_keypoints 12 --min_keypoints 8 \\
        --kpt_sampling spread
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from tqdm import tqdm


# Ensure project root is on the Python path so `src.*` imports work
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.datasets.background import (  # noqa: E402
    AugmentedObjectDataset,
    apply_augmentation_to_object,
    load_image_and_mask,
    resize_image_and_keypoints,
    sample_keypoints_from_mask,
)

try:
    from src.utils.centroid_dot import (
        draw_centroid_dot as _draw_centroid_dot_img,
        draw_centroid_dot_from_xy as _draw_centroid_dot_from_xy_img,
        mask_centroid_xy as _mask_centroid_xy,
        _DEFAULT_RADIUS_PX as _DOT_RADIUS,
    )
except Exception:  # fallback
    def _draw_centroid_dot_img(img, mask, radius_px=4, is_rgb=False):
        if mask is None or img is None:
            return False
        if img.ndim == 2 or img.shape[2] == 1:
            raise ValueError("draw_centroid_dot requires a 3-channel color image")
        ys, xs = np.nonzero(mask > 0)
        if len(xs) == 0:
            return False
        cx, cy = int(round(xs.mean())), int(round(ys.mean()))
        if not (0 <= cy < img.shape[0] and 0 <= cx < img.shape[1]):
            return False
        # Solid black: (0,0,0) in both RGB and BGR. Grayscale conversion happens downstream.
        color = (0, 0, 0)
        cv2.circle(img, (cx, cy), max(1, int(radius_px)), color, -1, lineType=cv2.LINE_AA)
        return True

    def _draw_centroid_dot_from_xy_img(img, cx, cy, radius_px=4, is_rgb=False):
        if img is None:
            return
        if img.ndim == 2 or img.shape[2] == 1:
            raise ValueError("draw_centroid_dot requires a 3-channel color image")
        icx, icy = int(round(cx)), int(round(cy))
        if not (0 <= icy < img.shape[0] and 0 <= icx < img.shape[1]):
            return
        color = (0, 0, 0)
        cv2.circle(img, (icx, icy), max(1, int(radius_px)), color, -1, lineType=cv2.LINE_AA)

    def _mask_centroid_xy(mask):
        if mask is None:
            return None
        ys, xs = np.nonzero(mask > 0)
        if len(xs) == 0:
            return None
        return float(xs.mean()), float(ys.mean())

    _DOT_RADIUS = 4


# Augmentation config copied from `data_ours.OurDataModule._setup_dataset` so the
# val set's transformation distribution matches training exactly.  Update both
# places together if you change augmentation knobs.
_DEFAULT_AUG_CONFIG = {
    'rotate_limit': 360,
    'scale_limit': 0,
    'shear_limit': 0.0,
    'shift_limit': 0,
    'radial_distortion': True,
    'radial_distortion_p': 0.5,
    'radial_distortion_k1': 0.5,
    'radial_distortion_k2': 0.25,
    'brightness_contrast': False,
    'blur_limit': 0,
    'grid_distortion': True,
    'grid_distortion_steps': 5,
    'grid_distortion_limit': 0.3,
    'color_jitter': True,
    'color_jitter_brightness': 0.3,
    'color_jitter_contrast': 0.3,
    'color_jitter_saturation': 0.4,
    'color_jitter_hue': 0.3,
    'noise_limit': 0.02,
    'cutout': False,
    'cutout_max_holes': 8,
    'uniform_bend': True,
}


def build_aug_config(tier: str) -> dict:
    """Return aug_config dict; ``tier`` stacks overrides on ``_DEFAULT_AUG_CONFIG``."""
    cfg = dict(_DEFAULT_AUG_CONFIG)
    tier = (tier or 'train').lower().strip()
    if tier == 'train':
        return cfg
    if tier == 'hard':
        cfg['grid_distortion_limit'] = 0.48
        cfg['radial_distortion_p'] = 1.0
        cfg['radial_distortion_k1'] = 0.62
        cfg['radial_distortion_k2'] = 0.28
        cfg['noise_limit'] = 0.035
        cfg['bend_factor'] = 0.42
        return cfg
    if tier == 'extreme':
        cfg['grid_distortion_limit'] = 0.58
        cfg['radial_distortion_p'] = 1.0
        cfg['radial_distortion_k1'] = 0.72
        cfg['radial_distortion_k2'] = 0.32
        cfg['noise_limit'] = 0.05
        cfg['bend_factor'] = 0.5
        return cfg
    raise ValueError(f'Unknown --aug_tier={tier!r}; use train|hard|extreme')


def _seed_everything(seed: int) -> None:
    seed = int(seed) % (2 ** 31 - 1)
    random.seed(seed)
    np.random.seed(seed % (2 ** 32 - 1))
    torch.manual_seed(seed)


def _gray_to_uint8(img):
    """Make sure an RGB/gray array is uint8 grayscale."""
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)
    return img


class _TemplateProbeBuilder:
    """Build a single fixed template + many independently-augmented probes.

    Workflow:
      - Load the source object (`template_idx`) and mask once.
      - Resolve `original_keypoints` (in source-obj coords) — either from a
        user-provided list of points in template (final 832x832) coords (which
        we inverse-map back to source-obj coords), or by random sampling from
        the mask.
      - Build the **template** view ONCE: paste the un-augmented object onto a
        fixed background (centered) and resize to target_size.  This view is
        reused in every pair.
      - Each call to `gen_probe(seed)` runs the same augmentation pipeline as
        training to produce a new (probe_img, probe_keypoints) tied to the
        original keypoints by index.

    Keypoints in template / probe correspond by index because
    ``apply_augmentation_to_object`` keeps the keypoint order
    (``KeypointParams(remove_invisible=False)``).
    """

    def __init__(self, base_ds: AugmentedObjectDataset, template_idx: int,
                 master_seed: int,
                 user_template_kpts: 'np.ndarray | None' = None,
                 probe_geom_passes: int = 1,
                 probe_post_blur_max: int = 0,
                 kpt_sampling: str = 'random',
                 spread_max_pool: int = 12000,
                 foreground_crop: bool = False,
                 foreground_crop_margin: int = 0,
                 foreground_bbox_dilate_px: int = 0,
                 draw_centroid_dot: bool = False,
                 centroid_dot_radius_px: int = _DOT_RADIUS, centroid_dot_marker: str = 'circle'):
        if probe_geom_passes < 1:
            raise ValueError('probe_geom_passes must be >= 1')
        self.probe_geom_passes = int(probe_geom_passes)
        self.probe_post_blur_max = int(probe_post_blur_max)
        self.draw_centroid_dot = bool(draw_centroid_dot)
        self.centroid_dot_radius_px = int(centroid_dot_radius_px)
        self.centroid_dot_marker = centroid_dot_marker

        if template_idx < 0 or template_idx >= len(base_ds):
            raise IndexError(
                f'template_idx={template_idx} out of range [0, {len(base_ds)})'
            )
        self.base_ds = base_ds
        self.template_idx = template_idx
        self.master_seed = master_seed

        obj_file = base_ds.obj_files[template_idx]
        mask_file = base_ds._find_mask_file(obj_file)
        self.obj_img, self.mask = load_image_and_mask(
            str(obj_file), str(mask_file), to_rgb=True
        )

        if foreground_crop:
            # Bbox from (optionally dilated) mask only; crop uses original image + original mask slice.
            mbin = ((self.mask > 127).astype(np.uint8)) * 255
            m_bbox = mbin
            dpx = max(0, int(foreground_bbox_dilate_px))
            if dpx > 0:
                k = 2 * dpx + 1
                ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
                m_bbox = cv2.dilate(mbin, ker, iterations=1)
            ys, xs = np.where(m_bbox > 127)
            if ys.size > 0:
                pad = max(0, int(foreground_crop_margin))
                y0 = max(0, int(ys.min()) - pad)
                y1 = min(self.obj_img.shape[0], int(ys.max()) + pad + 1)
                x0 = max(0, int(xs.min()) - pad)
                x1 = min(self.obj_img.shape[1], int(xs.max()) + pad + 1)
                if y1 > y0 and x1 > x0:
                    self.obj_img = self.obj_img[y0:y1, x0:x1].copy()
                    self.mask = self.mask[y0:y1, x0:x1].copy()

        # ---- Build the template image AND capture the paste / resize transform
        # parameters so we can map source-obj <-> template (final 832x832) coords.
        # Native-resolution background: the native crop is pasted onto the
        # original-frame-sized canvas, then the WHOLE canvas is resized to
        # target_size — same geometry / interpolation as inference's full-frame
        # resize, keeping the pasted worm at its true original-frame proportion.
        _seed_everything(master_seed)
        target_h, target_w = base_ds.target_size
        if base_ds.use_background:
            bg = base_ds._get_background(None)
            pasted, bbox, paste_scale, obj_mask_on_bg = base_ds._paste_object_on_background(
                self.obj_img, self.mask, bg, position='center'
            )
            self._paste_bbox = (float(bbox[0]), float(bbox[1]),
                                float(bbox[2]), float(bbox[3]))
            self._paste_scale = float(paste_scale)
        else:
            pasted = self.obj_img.copy()
            h, w = self.obj_img.shape[:2]
            obj_mask_on_bg = self.mask.copy()
            self._paste_bbox = (0.0, 0.0, float(w), float(h))
            self._paste_scale = 1.0
        bg_h, bg_w = pasted.shape[:2]
        self._resize_sx = target_w / bg_w
        self._resize_sy = target_h / bg_h

        template_rgb = cv2.resize(pasted, (target_w, target_h))
        # Centroid dot on the FINAL canvas after paste+resize (before RGB2GRAY):
        # centroid comes from the obj mask transformed through the SAME
        # paste+resize pipeline, so the dot sits on the worm with the exact
        # radius used at inference. Black dot -> gray signature 0.
        if self.draw_centroid_dot:
            final_mask = cv2.resize(obj_mask_on_bg, (target_w, target_h),
                                    interpolation=cv2.INTER_NEAREST)
            cc = _mask_centroid_xy(final_mask)
            if cc is not None:
                _draw_centroid_dot_from_xy_img(
                    template_rgb, cc[0], cc[1],
                    radius_px=self.centroid_dot_radius_px, is_rgb=True,
                    marker_type=self.centroid_dot_marker
                )
        self.template_img = _gray_to_uint8(template_rgb)

        # ---- Resolve the keypoints used for both template and probes
        if user_template_kpts is not None:
            arr = np.asarray(user_template_kpts, dtype=np.float32)
            assert arr.ndim == 2 and arr.shape[1] == 2, \
                f'user_template_kpts must be (N, 2), got {arr.shape}'
            self.template_kpts = arr.copy()
            src_xy = self._template_to_source(arr)
            self.original_kpts_4tuple = [
                (float(x), float(y), 0.0, 1.0) for x, y in src_xy
            ]
        else:
            ks = (kpt_sampling or 'random').lower().strip()
            sampled = sample_keypoints_from_mask(
                self.mask,
                num_points=base_ds.num_keypoints,
                min_points=base_ds.min_keypoints,
                spread=(ks == 'spread'),
                spread_max_pool=int(spread_max_pool),
                sampling=ks,
                uniform_seed=int(master_seed),
            )
            if len(sampled) < base_ds.min_keypoints:
                h, w = self.mask.shape
                fallback = [
                    (w // 4, h // 4, 0.0, 1.0),
                    (w // 2, h // 4, 0.0, 1.0),
                    (3 * w // 4, h // 4, 0.0, 1.0),
                    (w // 4, h // 2, 0.0, 1.0),
                    (w // 2, h // 2, 0.0, 1.0),
                    (3 * w // 4, h // 2, 0.0, 1.0),
                ]
                sampled = fallback[: base_ds.min_keypoints]
            self.original_kpts_4tuple = list(sampled)
            src_xy = np.asarray([(kp[0], kp[1]) for kp in sampled], dtype=np.float32)
            self.template_kpts = self._source_to_template(src_xy)

    def _source_to_template(self, pts_src: np.ndarray) -> np.ndarray:
        """Forward: source-obj coords -> final (target_h, target_w) template coords."""
        x = pts_src[:, 0] * self._paste_scale + self._paste_bbox[0]
        y = pts_src[:, 1] * self._paste_scale + self._paste_bbox[1]
        x = x * self._resize_sx
        y = y * self._resize_sy
        return np.stack([x, y], axis=1).astype(np.float32)

    def _template_to_source(self, pts_tpl: np.ndarray) -> np.ndarray:
        """Inverse: final template coords -> source-obj coords."""
        x = pts_tpl[:, 0] / self._resize_sx
        y = pts_tpl[:, 1] / self._resize_sy
        x = (x - self._paste_bbox[0]) / self._paste_scale
        y = (y - self._paste_bbox[1]) / self._paste_scale
        return np.stack([x, y], axis=1).astype(np.float32)

    def gen_probe(self, seed: int):
        ds = self.base_ds
        _seed_everything(seed)

        cur_img = self.obj_img
        cur_mask = self.mask
        cur_kpts = list(self.original_kpts_4tuple)
        for p in range(self.probe_geom_passes):
            sub = (seed + p * 1_000_003 + 17 * p * p) % (2 ** 31 - 1)
            _seed_everything(sub)
            aug_img, aug_mask, aug_xy = apply_augmentation_to_object(
                cur_img, cur_mask, cur_kpts, ds.aug_pipeline
            )
            cur_img, cur_mask = aug_img, aug_mask
            cur_kpts = [(float(x), float(y), 0.0, 1.0) for x, y in aug_xy]

        aug_img, aug_mask, aug_kpts = cur_img, cur_mask, cur_kpts
        # ``apply_augmentation_to_object`` returns (x,y); loop stores xyas — paste/resize expect (x,y).
        aug_kpts_xy = [(float(k[0]), float(k[1])) for k in aug_kpts]

        if ds.use_background:
            # Native-resolution background (original frame size): paste native crop
            # then resize the whole canvas — same geometry as training & inference.
            bg = ds._get_background(None)
            final_img, bbox, scale, obj_mask_on_bg = ds._paste_object_on_background(
                aug_img, aug_mask, bg, position='random'
            )
            final_kpts = ds._adjust_keypoints_for_background(aug_kpts_xy, bbox, scale)
        else:
            final_img = aug_img
            final_kpts = list(aug_kpts_xy)
            obj_mask_on_bg = aug_mask.copy()

        final_img, final_kpts = resize_image_and_keypoints(
            final_img, final_kpts, ds.target_size
        )
        # ---- Centroid-dot anchor ----
        # Draw on the FINAL canvas after paste+resize (before RGB2GRAY), with the
        # centroid from the obj mask transformed through the SAME pipeline —
        # identical timing/radius to training's background.py and to inference.
        if self.draw_centroid_dot:
            tgt_h, tgt_w = ds.target_size[:2]
            final_mask = cv2.resize(obj_mask_on_bg, (tgt_w, tgt_h),
                                    interpolation=cv2.INTER_NEAREST)
            cc = _mask_centroid_xy(final_mask)
            if cc is not None:
                _draw_centroid_dot_from_xy_img(
                    final_img, cc[0], cc[1],
                    radius_px=self.centroid_dot_radius_px, is_rgb=True,
                    marker_type=self.centroid_dot_marker
                )
        gray = _gray_to_uint8(final_img)
        if self.probe_post_blur_max >= 3:
            rng = random.Random((seed * 7919 + 42) % (2 ** 31 - 1))
            if rng.random() < 0.5:
                kmax = min(self.probe_post_blur_max, 15)
                k = rng.choice(range(3, kmax + 1, 2))
                gray = cv2.GaussianBlur(gray, (k, k), 0)
        return gray, np.asarray(final_kpts, dtype=np.float32)


def _load_keypoints_xy(path: Path) -> np.ndarray:
    """Read a `# x y` text file and return [N, 2] float32."""
    pts = []
    with open(path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            parts = line.split()
            if len(parts) < 2:
                continue
            pts.append([float(parts[0]), float(parts[1])])
    if not pts:
        raise ValueError(f'No keypoints parsed from {path}')
    return np.asarray(pts, dtype=np.float32)


def _parse_template_indices(s: str | None) -> list[int] | None:
    """Comma-separated indices, e.g. ``0,1,2``. Whitespace allowed. None / empty -> None."""
    if s is None or not str(s).strip():
        return None
    out: list[int] = []
    for part in str(s).split(','):
        part = part.strip()
        if not part:
            continue
        out.append(int(part))
    return out if out else None


def _filter_in_bounds(template_kpts: np.ndarray, probe_kpts: np.ndarray,
                      img_hw: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Keep only keypoint indices that are in-bounds in both views."""
    h, w = img_hw
    if template_kpts.shape[0] == 0 or probe_kpts.shape[0] == 0:
        empty = np.zeros((0, 2), dtype=np.float32)
        return empty, empty
    t_ok = (template_kpts[:, 0] >= 0) & (template_kpts[:, 0] < w) & \
           (template_kpts[:, 1] >= 0) & (template_kpts[:, 1] < h)
    p_ok = (probe_kpts[:, 0] >= 0) & (probe_kpts[:, 0] < w) & \
           (probe_kpts[:, 1] >= 0) & (probe_kpts[:, 1] < h)
    keep = t_ok & p_ok
    return template_kpts[keep], probe_kpts[keep]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument('--source_dir', type=str, required=True,
                   help='Folder of objects/masks/backgrounds (same layout as '
                        'training data root). Use with --template_idx to build '
                        'the fixed template by paste+resize.')
    p.add_argument('--output_dir', type=str, required=True,
                   help='Where to write the generated val pairs.')
    p.add_argument('--num_samples', type=int, default=200,
                   help='How many (template, probe) pairs to generate.')
    p.add_argument('--seed', type=int, default=12345,
                   help='Master seed; per-probe seeds are derived deterministically.')
    p.add_argument('--num_keypoints', type=int, default=200,
                   help='Keypoints per pair (matches training default).')
    p.add_argument('--min_keypoints', type=int, default=6,
                   help='Skip pairs whose surviving keypoint count drops below this.')
    p.add_argument('--target_size', type=int, nargs=2, default=[832, 832],
                   metavar=('H', 'W'))
    p.add_argument('--no_background', action='store_true',
                   help='Disable background paste (default: enabled, like training).')
    p.add_argument('--template_idx', type=int, default=0,
                   help='Source dataset index when --template_indices is not set '
                        '(default single-template mode).')
    p.add_argument('--template_indices', type=str, default=None,
                   help='Comma-separated source indices, e.g. ``0,1,2,5``. '
                        'Pairs round-robin across these objects (each has its own '
                        'img0 + mask-sampled keypoints). Incompatible with '
                        '--template_kpts_file unless exactly one index.')
    p.add_argument('--template_kpts_file', type=str, default=None,
                   help='Optional: plain-text `# x y` keypoints in the *final '
                        '832x832 template* coordinate system. When set, replaces '
                        'mask-sampled keypoints; values are inverse-mapped to '
                        'source-crop coords and run through the same augment '
                        'pipeline as mask-sampled points.')
    p.add_argument('--overwrite', action='store_true',
                   help='Overwrite output_dir if it already exists.')
    p.add_argument('--aug_tier', type=str, default='train',
                   choices=['train', 'hard', 'extreme'],
                   help='Aug strength on probe crop: train=match training cfg; '
                        'hard/extreme = stronger grid/optical/noise/bend (see build_aug_config).')
    p.add_argument('--probe_geom_passes', type=int, default=1,
                   help='How many times to chain the full geom aug pipeline on the '
                        'object crop before paste (>=1). 2+ compounds warping.')
    p.add_argument('--probe_post_blur_max', type=int, default=0,
                   help='If >=3, randomly Gaussian-blur img1 after resize with odd '
                        'kernel in [3, min(max,15)] (50%% prob); keypoints unchanged.')
    p.add_argument('--kpt_sampling', type=str, default='random',
                   choices=['random', 'spread', 'uniform'],
                   help='Mask keypoint init: random=i.i.d. foreground pixels; '
                        'spread=greedy farthest-point sampling (better spread for few K); '
                        'uniform=stratified grid over mask bbox (spatially even for many K).')
    p.add_argument('--spread_max_pool', type=int, default=12000,
                   help='When --kpt_sampling spread and foreground pixels exceed this, '
                        'subsample before farthest-point (speed).')
    p.add_argument('--all_images', action='store_true',
                   help='Generate pairs for every object file in source_dir (overrides '
                        '--num_samples and --template_indices / --template_idx). '
                        'Count = N_frames * --aug_per_image.')
    p.add_argument('--aug_per_image', type=int, default=1,
                   help='Only with --all_images: random probe (img1) count per source '
                        'frame; same img0 and keypoints, different aug each time (>=1).')
    p.add_argument('--foreground_crop', action='store_true',
                   help='Crop image+mask to a bbox around the mask before aug. '
                        'Default OFF: full-frame RGB + *_mask.png from source_dir are used '
                        'unchanged (recommended when masks must match DLC exactly).')
    p.add_argument('--foreground_crop_margin', type=int, default=8,
                   help='Pixels of padding around mask bbox when --foreground_crop.')
    p.add_argument('--foreground_bbox_dilate_px', type=int, default=0,
                   help='With --foreground_crop only: dilate this many pixels (radius-like '
                        'kernel) before computing bbox so thin structures are less likely '
                        'to be clipped; cropped mask values still come from the original mask.')
    p.add_argument('--write_pair_meta', action='store_true',
                   help='Write pair_meta.json per pair (source image and mask filenames).')
    p.add_argument('--draw_centroid_dot', action='store_true',
                   help='Draw a fixed solid red centroid dot (mask centroid, default 3px radius) onto the object crop of the val pair '
                        'img0/img1; must match the training and inference switches.')
    p.add_argument('--centroid_dot_marker', type=str, default='circle',
                     choices=['circle', 'cross', 'star', 'diamond', 'square', 'tilted_cross'],
                     help='Centroid marker shape (default circle).')
    p.add_argument('--centroid_dot_radius_px', type=int, default=_DOT_RADIUS,
                   help='Centroid dot radius in px (default 3). train / inference should use the same value.')
    return p.parse_args()


def _clear_output_dir(out_dir: Path) -> None:
    for child in sorted(out_dir.iterdir()):
        if child.is_dir():
            for f in child.iterdir():
                f.unlink()
            child.rmdir()
        else:
            child.unlink()


def main() -> int:
    args = parse_args()

    out_dir = Path(args.output_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        if not args.overwrite:
            logging.error(f'{out_dir} is non-empty. Pass --overwrite to clear it.')
            return 1
        _clear_output_dir(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    h_t, w_t = args.target_size
    logging.info(
        f'[centroid_dot] draw={args.draw_centroid_dot} radius_px={args.centroid_dot_radius_px} marker={args.centroid_dot_marker}'
    )

    aug_cfg = build_aug_config(args.aug_tier)
    logging.info(
        f'Probe aug tier={args.aug_tier!r}, geom_passes={args.probe_geom_passes}, '
        f'post_blur_max={args.probe_post_blur_max}'
    )

    base_ds = AugmentedObjectDataset(
        obj_mask_dir=args.source_dir,
        target_size=tuple(args.target_size),
        num_keypoints=args.num_keypoints,
        aug_config=aug_cfg,
        min_keypoints=args.min_keypoints,
        use_background=not args.no_background,
        num_views=2,
    )
    if len(base_ds) == 0:
        logging.error(f'No objects found under {args.source_dir}')
        return 1

    user_template_kpts = None
    if args.template_kpts_file:
        user_template_kpts = _load_keypoints_xy(Path(args.template_kpts_file))
        logging.info(
            f'Loaded {user_template_kpts.shape[0]} user-provided template '
            f'keypoints from {args.template_kpts_file}'
        )

    parsed_tmpl = _parse_template_indices(args.template_indices)
    if args.all_images:
        if parsed_tmpl is not None:
            logging.warning('--all_images set: ignoring --template_indices')
        template_id_list = list(range(len(base_ds)))
        aug_pi = max(1, int(args.aug_per_image))
        if aug_pi != args.aug_per_image:
            logging.warning(
                f'--aug_per_image={args.aug_per_image!r} invalid; using {aug_pi}'
            )
            args.aug_per_image = aug_pi
        args.num_samples = len(template_id_list) * args.aug_per_image
        logging.info(
            f'--all_images: {len(template_id_list)} frames x {args.aug_per_image} '
            f'random probes -> num_samples={args.num_samples}'
        )
    elif parsed_tmpl is not None:
        template_id_list = parsed_tmpl
    else:
        template_id_list = [args.template_idx]
        if int(args.aug_per_image) != 1:
            logging.warning('--aug_per_image ignored without --all_images')

    if len(set(template_id_list)) > 1 and user_template_kpts is not None:
        logging.error(
            '--template_kpts_file only works with a single template; for multiple sources remove that argument or use only '
            'one --template_indices entry.'
        )
        return 1

    for tid in template_id_list:
        if tid < 0 or tid >= len(base_ds):
            logging.error(
                f'template index {tid} out of range [0, {len(base_ds)})'
            )
            return 1

    _prime = 999_983
    builders: dict[int, _TemplateProbeBuilder] = {}
    for tid in sorted(set(template_id_list)):
        builders[tid] = _TemplateProbeBuilder(
            base_ds=base_ds,
            template_idx=tid,
            master_seed=(args.seed + tid * _prime) % (2 ** 31 - 1),
            user_template_kpts=user_template_kpts if len(set(template_id_list)) == 1 else None,
            probe_geom_passes=args.probe_geom_passes,
            probe_post_blur_max=args.probe_post_blur_max,
            kpt_sampling=args.kpt_sampling,
            spread_max_pool=args.spread_max_pool,
            foreground_crop=args.foreground_crop,
            foreground_crop_margin=args.foreground_crop_margin,
            foreground_bbox_dilate_px=args.foreground_bbox_dilate_px,
            draw_centroid_dot=args.draw_centroid_dot,
            centroid_dot_radius_px=args.centroid_dot_radius_px,
            centroid_dot_marker=args.centroid_dot_marker,
        )
        b0 = builders[tid]
        src_kw = 'user-provided' if user_template_kpts is not None else 'mask-sampled'
        logging.info(
            f'Built template source_idx={tid} with {b0.template_kpts.shape[0]} '
            f'{src_kw} keypoints; image shape {b0.template_img.shape}'
        )

    written = 0
    skipped_few_kpts = 0
    for out_idx in tqdm(range(args.num_samples), desc='generating val pairs'):
        if args.all_images:
            tid = out_idx // max(1, int(args.aug_per_image))
        else:
            tid = template_id_list[out_idx % len(template_id_list)]
        builder = builders[tid]
        template_img = builder.template_img
        template_kpts = builder.template_kpts

        per_sample_seed = (args.seed * 1_000_003 + out_idx + 1 + tid * 17) % (2 ** 31 - 1)
        probe_img, probe_kpts = builder.gen_probe(per_sample_seed)

        kpts0_kept, kpts1_kept = _filter_in_bounds(
            template_kpts, probe_kpts, img_hw=(h_t, w_t)
        )
        if kpts0_kept.shape[0] < args.min_keypoints:
            skipped_few_kpts += 1
            logging.warning(
                f'pair {out_idx:06d} only kept {kpts0_kept.shape[0]} kpts in-bounds; '
                f'skipping.'
            )
            continue

        pair_dir = out_dir / f'{out_idx:06d}'
        pair_dir.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(pair_dir / 'img0.png'), template_img)
        cv2.imwrite(str(pair_dir / 'img1.png'), probe_img)
        kpts_combined = np.concatenate([kpts0_kept, kpts1_kept], axis=1).astype(np.float32)
        np.savetxt(
            pair_dir / 'keypoints.txt',
            kpts_combined,
            fmt='%.4f',
            header='x0 y0 x1 y1', comments='# ',
        )
        if args.write_pair_meta:
            obj_p = base_ds.obj_files[tid]
            mask_p = base_ds._find_mask_file(obj_p)
            meta = {'img': obj_p.name, 'mask': mask_p.name}
            if args.all_images and int(args.aug_per_image) > 1:
                meta['source_frame_index'] = int(tid)
                meta['aug_index'] = int(out_idx % int(args.aug_per_image))
            (pair_dir / 'pair_meta.json').write_text(
                json.dumps(meta, ensure_ascii=False) + '\n', encoding='utf-8'
            )
        written += 1

    meta_lines = [
        'mode = source-crop + paste-on-bg (training-style)',
        f'source_dir = {args.source_dir}',
        f'template_idx = {args.template_idx}',
        f'template_indices = {args.template_indices}',
        f'template_id_list = {template_id_list}',
        f'template_kpts_file = {args.template_kpts_file}',
        f'num_keypoints = {args.num_keypoints}',
        f'kpt_sampling = {args.kpt_sampling}',
        f'spread_max_pool = {args.spread_max_pool}',
        f'aug_tier = {args.aug_tier}',
        f'probe_geom_passes = {args.probe_geom_passes}',
        f'probe_post_blur_max = {args.probe_post_blur_max}',
    ]
    meta_lines += [
        f'num_samples_requested = {args.num_samples}',
        f'num_samples_written = {written}',
        f'num_samples_skipped_few_kpts = {skipped_few_kpts}',
        f'seed = {args.seed}',
        f'min_keypoints = {args.min_keypoints}',
        f'target_size = {tuple(args.target_size)}',
        f'use_background = {not args.no_background}',
        f'all_images = {args.all_images}',
        f'aug_per_image = {args.aug_per_image}',
        f'foreground_crop = {args.foreground_crop}',
        f'foreground_crop_margin = {args.foreground_crop_margin}',
        f'foreground_bbox_dilate_px = {args.foreground_bbox_dilate_px}',
        f'write_pair_meta = {args.write_pair_meta}',
        'template_kpts_count_per_source = '
        + str({tid: int(builders[tid].template_kpts.shape[0])
               for tid in sorted(set(template_id_list))}),
    ]
    (out_dir / 'meta.txt').write_text('\n'.join(meta_lines) + '\n')

    logging.info(
        f'Wrote {written} val pairs to {out_dir} '
        f'(skipped {skipped_few_kpts} due to insufficient in-bounds keypoints)'
    )
    return 0


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    sys.exit(main())
