import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import Dataset, DataLoader
import numpy as np
import matplotlib.pyplot as plt
import cv2
import logging
import random
import argparse
from pathlib import Path
import os
import json
import shutil
from typing import Dict, List, Tuple, Optional, Any
from tqdm import tqdm
import albumentations as A

# Centroid-dot helper (solid black dot for stable matching anchor)
try:
    from src.utils.centroid_dot import (
        draw_centroid_dot,
        draw_centroid_dot_from_xy,
        mask_centroid_xy,
        _DEFAULT_RADIUS_PX as _DOT_RADIUS,
    )
except Exception:  # allow import without project-level PYTHONPATH (e.g. standalone unit tests)
    def draw_centroid_dot(img, mask, radius_px=4, is_rgb=False):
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

    def draw_centroid_dot_from_xy(img, cx, cy, radius_px=4, is_rgb=False):
        if img is None:
            return
        if img.ndim == 2 or img.shape[2] == 1:
            raise ValueError("draw_centroid_dot requires a 3-channel color image")
        icx, icy = int(round(cx)), int(round(cy))
        if not (0 <= icy < img.shape[0] and 0 <= icx < img.shape[1]):
            return
        color = (0, 0, 0)
        cv2.circle(img, (icx, icy), max(1, int(radius_px)), color, -1, lineType=cv2.LINE_AA)

    def mask_centroid_xy(mask):
        if mask is None:
            return None
        ys, xs = np.nonzero(mask > 0)
        if len(xs) == 0:
            return None
        return float(xs.mean()), float(ys.mean())

    _DOT_RADIUS = 4
from albumentations.pytorch import ToTensorV2
import glob
import numpy as np
import cv2
import random

class UniformBend(A.DualTransform):
    """
    Uniform bending transform: turns straight lines into uniform arcs
    Implemented with a quadratic or sine function
    """
    def __init__(self, 
                 bend_factor=0.3,  # bending strength, positive bends up/left, negative bends down/right
                 direction='horizontal',  # 'horizontal' or 'vertical', bending direction
                 wave_type='quadratic',  # 'quadratic' or 'sine', bending type
                 always_apply=False,
                 p=0.5):
        super(UniformBend, self).__init__(always_apply=always_apply, p=p)
        self.bend_factor = bend_factor
        self.direction = direction
        self.wave_type = wave_type
        
    def get_params(self):
        # Generate a random bend factor on each transform call
        return {
            'bend_factor': random.uniform(-self.bend_factor, self.bend_factor),
        }
    
    def apply(self, img, **params):
        # Read bend_factor from params; generate one if absent
        bend_factor = params.get('bend_factor', self.bend_factor)
        
        h, w = img.shape[:2]

        # Create the destination grid
        map_x = np.zeros((h, w), dtype=np.float32)
        map_y = np.zeros((h, w), dtype=np.float32)
        
        # Optimization: use vectorized operations
        rows, cols = np.meshgrid(np.arange(h), np.arange(w), indexing='ij')
        
        # Normalize coordinates to [-1, 1]
        y_norm = (rows / (h - 1)) * 2 - 1
        x_norm = (cols / (w - 1)) * 2 - 1
        
        if self.direction == 'horizontal':
            # Horizontal bending: the x coordinate varies with y
            if self.wave_type == 'quadratic':
                displacement = bend_factor * y_norm**2 * (w / 2)
            else:  # sine
                displacement = bend_factor * np.sin(np.pi * y_norm) * (w / 2)
            
            new_x = cols + displacement
            map_x = np.clip(new_x, 0, w-1).astype(np.float32)
            map_y = rows.astype(np.float32)
            
        else:  # vertical
            # Vertical bending: the y coordinate varies with x
            if self.wave_type == 'quadratic':
                displacement = bend_factor * x_norm**2 * (h / 2)
            else:  # sine
                displacement = bend_factor * np.sin(np.pi * x_norm) * (h / 2)
            
            new_y = rows + displacement
            map_x = cols.astype(np.float32)
            map_y = np.clip(new_y, 0, h-1).astype(np.float32)
        
        # Apply the bending transform
        if len(img.shape) == 3:
            result = np.zeros_like(img)
            for c in range(img.shape[2]):
                result[:, :, c] = cv2.remap(
                    img[:, :, c], 
                    map_x, 
                    map_y,
                    interpolation=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REFLECT
                )
        else:
            result = cv2.remap(
                img, 
                map_x, 
                map_y,
                interpolation=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REFLECT
            )
        
        return result
    
    def apply_to_mask(self, mask, **params):
        # Call apply directly
        return self.apply(mask, **params)
    
    def apply_to_keypoint(self, keypoint, **params):
        x, y, angle, scale = keypoint
        h = params['rows']
        w = params['cols']
        
        bend_factor = params.get('bend_factor', self.bend_factor)
        
        # Normalize coordinates to [-1, 1]
        y_norm = (y / (h - 1)) * 2 - 1 if h > 1 else 0
        
        if self.direction == 'horizontal':
            # Horizontal bending: inverse mapping
            # The keypoint (x,y) at this position in the destination image corresponds to (x + D(y), y) in the source image
            # So we need to find where (x_src, y) in the source image maps to in the destination image
            # In fact we need to solve: x_dst = x_src - D(y)
            
            if self.wave_type == 'quadratic':
                displacement = bend_factor * y_norm**2 * (w / 2)
            else:  # sine
                displacement = bend_factor * np.sin(np.pi * y_norm) * (w / 2)
            
            # Note: this is the inverse mapping!
            # The source keypoint (x_src, y) appears at (x_src - displacement, y) in the destination image
            new_x = x - displacement  # note the minus sign!
            new_y = y
            
        else:  # vertical
            x_norm = (x / (w - 1)) * 2 - 1 if w > 1 else 0
            
            if self.wave_type == 'quadratic':
                displacement = bend_factor * x_norm**2 * (h / 2)
            else:  # sine
                displacement = bend_factor * np.sin(np.pi * x_norm) * (h / 2)
            
            new_x = x
            new_y = y - displacement  # note the minus sign!
        
        # Make sure it stays in range
        new_x = max(0, min(w-1, new_x))
        new_y = max(0, min(h-1, new_y))
        
        return (new_x, new_y, angle, scale)
    
    def apply_to_keypoints(self, keypoints, **params):
        """
        Process a keypoint list - implemented here, not relying on the parent class
        Return format: numpy array of shape (N, 4), where the 4 values are (x, y, angle, scale)
        """
        transformed_keypoints = []
        
        for keypoint in keypoints:
            # Apply the transform to each keypoint
            transformed_kp = self.apply_to_keypoint(keypoint, **params)
            transformed_keypoints.append(transformed_kp)
        
        # Convert to a numpy array of shape (N, 4)
        return np.array(transformed_keypoints, dtype=np.float32)
    
    def get_transform_init_args_names(self):
        return ('bend_factor', 'direction', 'wave_type')
    
def draw_object_outline(image, mask, outline_color=(0, 0, 0), outline_thickness=2):
    """
    Draw the object outline on the image according to the mask
    
    Args:
        image: input image (H, W, 3) in RGB format
        mask: mask image (H, W) binary image, 0 and 255
        outline_color: outline color in RGB format, default red (255, 0, 0)
        outline_thickness: outline line width, default 2 pixels
    
    Returns:
        outlined_image: image with the outline drawn
    """
    if image is None or mask is None:
        return image
    
    # Make sure the image has 3 channels
    if len(image.shape) == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    
    # Make sure the mask is a binary image
    if mask.max() > 1:
        _, binary_mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
    else:
        binary_mask = (mask * 255).astype(np.uint8)
    
    # Find contours
    contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # Draw contours
    outlined_image = image.copy()
    cv2.drawContours(outlined_image, contours, -1, outline_color, outline_thickness)
    
    return outlined_image


def draw_object_outline_gray(
    image_gray: np.ndarray,
    mask,
    outline_color=(0, 0, 0),
    outline_thickness: int = 2,
) -> np.ndarray:
    """Grayscale wrapper for draw_object_outline (inference matches training)."""
    if image_gray is None or mask is None:
        return image_gray
    if len(image_gray.shape) == 3:
        image_gray = cv2.cvtColor(image_gray, cv2.COLOR_BGR2GRAY)
    rgb = cv2.cvtColor(image_gray, cv2.COLOR_GRAY2RGB)
    outlined = draw_object_outline(
        rgb, mask, outline_color=outline_color, outline_thickness=outline_thickness
    )
    return cv2.cvtColor(outlined, cv2.COLOR_RGB2GRAY)


def load_image_and_mask(img_path, mask_path, to_rgb=True):
    """
    Load the image and its corresponding mask
    """
    # Load the image
    if img_path.lower().endswith('.png'):
        img = cv2.imread(img_path, cv2.IMREAD_UNCHANGED)
        if img is None:
            raise ValueError(f"Failed to load image: {img_path}")
        
        # Handle the PNG alpha channel
        if img.shape[2] == 4:
            # Split the RGB and Alpha channels
            bgr = img[:, :, :3]
            alpha = img[:, :, 3]
            # Turn transparent regions into a white background
            img = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB) if to_rgb else bgr
            # Create a white background and blend the image with Alpha
            white_bg = np.ones_like(bgr) * 255
            alpha = alpha[:, :, np.newaxis] / 255.0
            img = (bgr * alpha + white_bg * (1 - alpha)).astype(np.uint8)
            if to_rgb:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        else:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB) if to_rgb else img
    else:
        img = cv2.imread(img_path)
        if img is None:
            raise ValueError(f"Failed to load image: {img_path}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB) if to_rgb else img
    
    # Load the mask
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise ValueError(f"Failed to load mask: {mask_path}")
    
    # Make sure the mask is binary (0 and 255)
    _, mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
    
    return img, mask

def _farthest_point_sample_xy(
    x_coords: np.ndarray,
    y_coords: np.ndarray,
    num_points: int,
    max_pool: int,
) -> List[int]:
    """Greedy farthest-point sampling on foreground pixels; returns indices into x_coords/y_coords."""
    n = int(x_coords.shape[0])
    if n == 0:
        return []
    if n <= num_points:
        return list(range(n))

    if n > max_pool:
        pool = np.random.choice(n, size=max_pool, replace=False)
    else:
        pool = np.arange(n, dtype=np.int64)

    px = x_coords[pool].astype(np.float64)
    py = y_coords[pool].astype(np.float64)
    m = px.shape[0]
    first = int(np.random.randint(0, m))
    chosen_pool_pos = [first]
    # min distance from each pool point to the current chosen set
    cx, cy = px[first], py[first]
    dist = np.hypot(px - cx, py - cy)
    dist[first] = -1.0
    for _ in range(num_points - 1):
        j = int(np.argmax(dist))
        if dist[j] < 0:
            break
        chosen_pool_pos.append(j)
        cx, cy = px[j], py[j]
        dist = np.minimum(dist, np.hypot(px - cx, py - cy))
        dist[j] = -1.0

    out_orig_idx: List[int] = []
    for jp in chosen_pool_pos:
        out_orig_idx.append(int(pool[jp]))
    # pad if mask was huge-subsampled edge case
    while len(out_orig_idx) < num_points:
        out_orig_idx.append(int(np.random.randint(0, n)))
    return out_orig_idx[:num_points]


def _uniform_stratified_sample_xy(
    x_coords: np.ndarray,
    y_coords: np.ndarray,
    num_points: int,
    seed: int,
) -> List[int]:
    """Stratified sampling on a grid over the mask bbox: one random fg pixel per cell when possible."""
    n = int(x_coords.shape[0])
    if n == 0:
        return []
    if n <= num_points:
        return list(range(n))

    rng = np.random.default_rng(int(seed) % (2 ** 32 - 1))
    xmin, xmax = int(np.min(x_coords)), int(np.max(x_coords))
    ymin, ymax = int(np.min(y_coords)), int(np.max(y_coords))
    bw = max(1, xmax - xmin + 1)
    bh = max(1, ymax - ymin + 1)
    aspect = bw / float(bh)
    gy = max(1, int(round((num_points / max(aspect, 1e-6)) ** 0.5)))
    gx = max(1, int(np.ceil(num_points / float(gy))))
    while gx * gy < num_points:
        gx += 1

    cell_w = max(1, int(np.ceil(bw / float(gx))))
    cell_h = max(1, int(np.ceil(bh / float(gy))))

    chosen: List[int] = []
    chosen_set: set[int] = set()
    for ci in range(gx):
        for cj in range(gy):
            if len(chosen) >= num_points:
                break
            x0 = xmin + ci * cell_w
            x1b = min(xmax + 1, x0 + cell_w)
            y0 = ymin + cj * cell_h
            y1b = min(ymax + 1, y0 + cell_h)
            in_cell = (
                (x_coords >= x0) & (x_coords < x1b)
                & (y_coords >= y0) & (y_coords < y1b)
            )
            idxs = np.flatnonzero(in_cell)
            if idxs.size == 0:
                continue
            j = int(rng.choice(idxs))
            if j not in chosen_set:
                chosen_set.add(j)
                chosen.append(j)
        if len(chosen) >= num_points:
            break

    perm = rng.permutation(n)
    pi = 0
    while len(chosen) < num_points:
        j = int(perm[pi % n])
        pi += 1
        if j not in chosen_set:
            chosen_set.add(j)
            chosen.append(j)

    return chosen[:num_points]


def sample_keypoints_from_mask(
    mask,
    num_points=10,
    min_points=6,
    spread=False,
    spread_max_pool=12000,
    sampling: Optional[str] = None,
    uniform_seed: int = 0,
):
    """
    Randomly sample keypoints from a binary mask.

    Args:
        mask: 2-D numpy array whose values should be 0 or 255.
        num_points: number of keypoints to sample.
        min_points: minimum number of keypoints; resample if not enough
        spread: if True and the foreground is large enough, use "greedy farthest point" sampling to spread the point set geometrically
            (approximately maximizing the minimum pairwise distance, suitable for a small number of points such as 12).
        spread_max_pool: when spread=True, if the foreground exceeds this count, randomly subsample first and then run farthest-point, to bound the cost.
        sampling: if set, takes precedence over spread: 'random' | 'spread' | 'uniform' (grid-stratified uniform over the mask bounding box).
        uniform_seed: random seed used when sampling='uniform' (one foreground point per cell).

    Returns:
        keypoints: a list where each element is an (x, y, 0, 1) tuple giving the point coordinates.
                   Albumentations expects the format: (x, y, angle, scale)
    """
    mode = (sampling or '').lower().strip() if sampling else ''
    if not mode:
        mode = 'spread' if spread else 'random'

    # Find the coordinates of all foreground points (value 255) in the mask
    y_coords, x_coords = np.where(mask == 255)

    if len(x_coords) == 0:
        # If the mask is empty, return an empty list
        return []

    # If there are not enough points, sample with replacement
    if len(x_coords) < num_points:
        # If even the minimum count is not reached, return all points
        if len(x_coords) < min_points:
            indices = list(range(len(x_coords)))
            # Repeat until the minimum count is reached
            while len(indices) < min_points:
                indices.append(random.randint(0, len(x_coords) - 1))
        else:
            # Resample until the target count is reached
            indices = np.random.choice(len(x_coords), num_points, replace=True).tolist()
    elif mode == 'spread':
        indices = _farthest_point_sample_xy(
            x_coords, y_coords, num_points, int(spread_max_pool)
        )
    elif mode == 'uniform':
        indices = _uniform_stratified_sample_xy(
            x_coords, y_coords, num_points, int(uniform_seed)
        )
    else:
        # Randomly pick points without replacement
        indices = np.random.choice(len(x_coords), num_points, replace=False).tolist()

    # Build the keypoint list in the format (x, y, angle, scale)
    # Albumentations expects keypoints to have 4 values
    keypoints = [(float(x_coords[i]), float(y_coords[i]), 0.0, 1.0) for i in indices]
    return keypoints

def mask_endpoint_xy(mask: np.ndarray, end: str = "bottom", band_px: int = 3):
    """Return (x, y) of one extreme end of a binary mask (whisker root / tip)."""
    if mask is None:
        return None
    m = mask if mask.ndim == 2 else mask[:, :, 0]
    ys, xs = np.nonzero(m > 0)
    if len(xs) == 0:
        return None
    end = (end or "bottom").lower()
    band_px = max(1, int(band_px))
    if end == "bottom":
        y_ext = int(ys.max())
        sel = ys >= (y_ext - band_px + 1)
        return float(xs[sel].mean()), float(y_ext)
    if end == "top":
        y_ext = int(ys.min())
        sel = ys <= (y_ext + band_px - 1)
        return float(xs[sel].mean()), float(y_ext)
    if end == "left":
        x_ext = int(xs.min())
        sel = xs <= (x_ext + band_px - 1)
        return float(x_ext), float(ys[sel].mean())
    if end == "right":
        x_ext = int(xs.max())
        sel = xs >= (x_ext - band_px + 1)
        return float(x_ext), float(ys[sel].mean())
    raise ValueError(f"Unknown FIXED_BASE_END={end!r}; use bottom|top|left|right")


def create_augmentation_pipeline(aug_config=None, apply_to_mask=True):
    """
    Create a data augmentation pipeline that applies synchronized transforms to keypoints.
    
    Args:
        aug_config: augmentation config dict
        apply_to_mask: whether to apply the augmentation to the mask
    
    Returns:
        pipeline: Albumentations augmentation pipeline
    """
    if aug_config is None:
        aug_config = {
            'rotate_limit': 360,  # rotation limit
            'scale_limit': 0,   # scaling limit
            'shear_limit': 0,    # shear limit
            'shift_limit': 0,   # translation limit
            'brightness_contrast': False,  # whether to adjust brightness and contrast
            'grid_distortion': False,  # whether to enable grid distortion
            'grid_distortion_steps': 5,  # grid distortion steps
            'grid_distortion_limit': 0.3,  # grid distortion limit
            'color_jitter': True,  # whether to enable color jitter
            'color_jitter_brightness': 0.2,  # brightness jitter range
            'color_jitter_contrast': 0.2,    # contrast jitter range
            'color_jitter_saturation': 0.3,  # saturation jitter range
            'color_jitter_hue': 0.1,         # hue jitter range
            'radial_distortion': True,  # whether to enable radial distortion
            'radial_distortion_p': 0.5,  # radial distortion application probability
            'radial_distortion_k1': 0.5,  # radial distortion parameter k1
            'radial_distortion_k2': 0.25,  # radial distortion parameter k2
            'uniform_bend': True,
            'bend_factor': 0.3,  # moderate bending strength
            'bend_direction': 'horizontal',  # horizontal bending
            'bend_type': 'quadratic',  # use quadratic bending
        }
    
    transforms = []
    
    # Geometric transforms (affect keypoints)
    if aug_config.get('rotate_limit', 0) > 0:
        transforms.append(A.Rotate(limit=aug_config['rotate_limit'], p=1.0))
    
    if aug_config.get('scale_limit', 0) > 0:
        transforms.append(A.RandomScale(scale_limit=aug_config['scale_limit'], p=0.7))

    # Add grid distortion
    if aug_config.get('grid_distortion', False):
        num_steps = aug_config.get('grid_distortion_steps', 5)
        distort_limit = aug_config.get('grid_distortion_limit', 0.3)
        transforms.append(A.GridDistortion(
            num_steps=num_steps,
            distort_limit=distort_limit,
            p=0.4
        ))
    
    # Radial distortion transform (using the built-in OpticalDistortion from Albumentations)
    if aug_config.get('radial_distortion', False):
        transforms.append(A.OpticalDistortion(
            distort_limit=aug_config.get('radial_distortion_k1', 0.5),
            shift_limit=aug_config.get('radial_distortion_k2', 0.25),
            interpolation=cv2.INTER_LINEAR,
            border_mode=cv2.BORDER_REPLICATE,
            p=aug_config.get('radial_distortion_p', 1.0)
        ))

    # Appearance transforms (applied to the image only, do not affect keypoints)
    if aug_config.get('brightness_contrast', False):
        transforms.append(A.RandomBrightnessContrast(
            brightness_limit=0.2,
            contrast_limit=0.2,
            p=0.5
        ))
    
    # Add color jitter
    if aug_config.get('color_jitter', False):
        transforms.append(A.ColorJitter(
            brightness=aug_config.get('color_jitter_brightness', 0.2),
            contrast=aug_config.get('color_jitter_contrast', 0.2),
            saturation=aug_config.get('color_jitter_saturation', 0.3),
            hue=aug_config.get('color_jitter_hue', 0.1),
            p=0.5
        ))

    if aug_config.get('uniform_bend', False):
        bend_factor = aug_config.get('bend_factor', 0.5)
        direction = aug_config.get('bend_direction', 'horizontal')
        bend_type = aug_config.get('bend_type', 'quadratic')
        
        transforms.append(UniformBend(
            bend_factor=bend_factor,
            direction=direction,
            wave_type=bend_type,
            p=0.6
        ))
        
        transforms.append(UniformBend(
            bend_factor=bend_factor,
            direction=direction,
            wave_type=bend_type,
            p=0.6
        ))
    
    if aug_config.get('noise_limit', 0) > 0:
        transforms.append(A.GaussNoise(
            var_limit=(10, aug_config['noise_limit']*255),
            p=0.3
        ))
    
    # Add CutOut augmentation
    if aug_config.get('cutout', False):
        transforms.append(A.CoarseDropout(
            max_holes=aug_config.get('cutout_max_holes', 8),
            max_height=3,
            max_width=3,
            min_holes=1,
            min_height=1,
            min_width=1,
            fill_value=0,
            mask_fill_value=0,
            p=0.5
        ))
    
    # Key point: use KeypointParams to specify the keypoint format
    keypoint_params = A.KeypointParams(
        format='xyas',  # x, y, angle, scale
        remove_invisible=False,  # do not remove invisible keypoints
        angle_in_degrees=True,  # angles are in degrees
    )
    
    # Create the pipeline depending on whether it applies to the mask
    if apply_to_mask:
        return A.Compose(
            transforms, 
            additional_targets={'mask': 'mask'},
            keypoint_params=keypoint_params
        )
    else:
        return A.Compose(
            transforms, 
            keypoint_params=keypoint_params
        )

def apply_augmentation_to_object(img, mask, keypoints, pipeline):
    """
    Apply augmentation to the object, mask and keypoints.
    
    Args:
        img: object image (H, W, 3)
        mask: object mask (H, W) or (H, W, 1)
        keypoints: keypoint list, format [(x1, y1, angle1, scale1), ...]
        pipeline: augmentation pipeline
    
    Returns:
        aug_img: augmented image
        aug_mask: augmented mask
        aug_keypoints: augmented keypoint list (contains x, y coordinates only)
    """
    # Make sure the mask is 3-dimensional (if needed)
    if 'mask' in pipeline.additional_targets and len(mask.shape) == 2:
        mask_input = mask[:, :, np.newaxis]
    else:
        mask_input = mask
    
    # Prepare the data dict
    data_to_transform = {'image': img}
    
    # If the pipeline supports masks, add the mask
    if 'mask' in pipeline.additional_targets:
        data_to_transform['mask'] = mask_input
    
    # Add keypoints (Albumentations expects keypoints to be a list)
    data_to_transform['keypoints'] = keypoints
    
    # Apply the augmentation
    augmented = pipeline(**data_to_transform)

    
    # Extract results
    aug_img = augmented['image']
    aug_keypoints_full = augmented['keypoints']  # contains x, y, angle, scale
    
    # Extract the mask (if present)
    if 'mask' in pipeline.additional_targets:
        aug_mask = augmented['mask']
        if len(aug_mask.shape) == 3 and aug_mask.shape[2] == 1:
            aug_mask = aug_mask[:, :, 0]
        # Re-binarize the mask
        _, aug_mask = cv2.threshold(aug_mask, 127, 255, cv2.THRESH_BINARY)
    else:
        aug_mask = mask
    
    # Return only the x, y coordinates, dropping angle and scale
    aug_keypoints = [(kp[0], kp[1]) for kp in aug_keypoints_full]
    
    return aug_img, aug_mask, aug_keypoints

def resize_image_and_keypoints(image, keypoints, target_size):
    """
    Resize the image and adjust the keypoint coordinates accordingly
    
    Args:
        image: input image (H, W, C)
        keypoints: keypoint list [(x, y), ...]
        target_size: target size (height, width)
    
    Returns:
        resized_image: resized image
        resized_keypoints: adjusted keypoints
    """
    if image is None:
        return None, keypoints
    
    # Get the original size
    original_h, original_w = image.shape[:2]
    target_h, target_w = target_size
    
    # Compute the scale factors
    scale_x = target_w / original_w
    scale_y = target_h / original_h
    
    # Resize the image
    resized_image = cv2.resize(image, (target_w, target_h))
    
    # Adjust the keypoint coordinates
    resized_keypoints = [(x * scale_x, y * scale_y) for x, y in keypoints]
    
    return resized_image, resized_keypoints

class AugmentedObjectDataset(Dataset):
    """
    Dataset that dynamically generates augmented data from original objects and masks
    
    This dataset will:
    1. Load original object images and masks
    2. Generate two different augmented versions for each object
    3. Sample keypoints from the mask and track the transforms
    4. Return the images and keypoints of the two augmented versions
    """
    
    def __init__(self, 
                 obj_mask_dir: str, 
                 target_size: Tuple[int, int] = (832, 832),
                 num_keypoints: int = 10,
                 aug_config: Optional[Dict] = None,
                 min_keypoints: int = 6,
                 use_background: bool = True,
                 background_dir: Optional[str] = None,
                 background_scale: float = 1.0,
                 num_views: int = 2,
                 subsample_size: Optional[int] = None,
                 subsample_seed: int = 66,
                 subsample_per_epoch: bool = False,
                 fixed_base_aug: bool = False,
                 fixed_base_end: str = "bottom",
                 fixed_base_anchor_x: float = 0.55,
                 fixed_base_anchor_y: float = 0.65,
                 fixed_base_anchor_jitter: float = 0.04):
        """
        Initialize the dataset
        
        Args:
            obj_mask_dir: directory containing object images and masks
            target_size: target image size (height, width)
            num_keypoints: number of keypoints sampled per object
            aug_config: augmentation config dict
            min_keypoints: minimum number of keypoints
            use_background: whether to use a background (paste the object onto the background)
            background_dir: background image directory
            background_scale: scale factor of the background relative to the target size
            num_views: number of augmented views generated per sample (2 or 3).
                2 -> pair mode (image0/image1 + keypoints0/keypoints1)
                3 -> triplet mode (additionally returns image2/keypoints2)
            subsample_size: if set to an integer N and the number of valid frames > N, randomly draw N frames without replacement for training (reproducible).
            subsample_seed: random seed used together with subsample_size.
            fixed_base_aug: if True, after geometric augmentation align the specified end of the mask (the root) to a fixed canvas point on the background.
            fixed_base_end: which end to align (bottom/top/left/right).
            fixed_base_anchor_*: canvas anchor point (as a ratio of the background width/height) and jitter.
        """
        super().__init__()
        assert num_views in (2, 3), f"num_views must be 2 or 3, got {num_views}"
        self.outline_object = True
        # Outline width: shared with inference/occlusion detection via inference.edge_width in project.yaml,
        # injected by the train/prepare stage as ELOFTR_EDGE_WIDTH (0 = no outline). Default 1 px, 832 space.
        self.outline_thickness = int(os.environ.get("ELOFTR_EDGE_WIDTH", "2"))
        # Draw a red solid centroid dot on the object crop (before placing on background)
        # so the visual signature propagates through paste + resize consistently.
        self.draw_centroid_dot = bool(
            os.environ.get("ELOFTR_DRAW_CENTROID_DOT", "0") not in ("", "0", "false", "False", "off", "OFF")
        )
        self.centroid_dot_radius = int(os.environ.get("ELOFTR_CENTROID_DOT_RADIUS", _DOT_RADIUS))
        self.centroid_dot_marker = os.environ.get("ELOFTR_CENTROID_DOT_MARKER", "circle")
        if self.draw_centroid_dot:
            logging.info(
                f"[centroid_dot] training augmentation enabled: drawn at the worm mask centroid, radius={self.centroid_dot_radius}px marker={self.centroid_dot_marker} "
                f"(color: RGB->BGR red, GRAY->255 white)"
            )
        self.obj_mask_dir = Path(obj_mask_dir)
        self.target_size = target_size
        self.num_keypoints = num_keypoints
        self.min_keypoints = min_keypoints
        self.use_background = use_background
        self.num_views = num_views
        self.background_dir = Path(obj_mask_dir)/'background'
        # Optional structured subdirectories for images and masks
        self.crop_dir = self.obj_mask_dir / 'crop'
        self.mask_dir = self.obj_mask_dir / 'mask'
        if not self.crop_dir.exists():
            self.crop_dir = None
        if not self.mask_dir.exists():
            self.mask_dir = None
        self.background_scale = background_scale
        self.fixed_base_aug = bool(fixed_base_aug)
        self.fixed_base_end = str(fixed_base_end or "bottom")
        self.fixed_base_anchor_x = float(fixed_base_anchor_x)
        self.fixed_base_anchor_y = float(fixed_base_anchor_y)
        self.fixed_base_anchor_jitter = float(fixed_base_anchor_jitter)
        
        # Create the augmentation pipeline
        self.aug_config = aug_config or {}
        self.aug_pipeline = create_augmentation_pipeline(self.aug_config, apply_to_mask=True)
        if self.fixed_base_aug:
            logging.info(
                f"[fixed_base] root-aligned pasting enabled: end={self.fixed_base_end} "
                f"anchor=({self.fixed_base_anchor_x:.3f},{self.fixed_base_anchor_y:.3f}) "
                f"jitter={self.fixed_base_anchor_jitter:.3f}"
            )
        
        # Find all object images
        self.obj_files = self._find_object_files()
        n_before = len(self.obj_files)
        self.all_obj_files = list(self.obj_files)  # full list, used for per-epoch resampling
        self._subsample_size = subsample_size
        self._subsample_seed = subsample_seed
        self._subsample_per_epoch = bool(subsample_per_epoch)
        if subsample_size is not None and subsample_size > 0 and n_before > subsample_size:
            if self._subsample_per_epoch:
                # per-epoch mode: sample randomly the first time too, then refresh via resample() every epoch
                self.resample()
                logging.info(
                    f"Training set per-epoch subsampling: randomly draw {subsample_size} / {n_before} frames each epoch"
                )
            else:
                rng = random.Random(int(subsample_seed))
                self.obj_files = rng.sample(self.obj_files, subsample_size)
                logging.info(
                    f"Training set random subsampling: keeping {subsample_size} / {n_before} frames (seed={subsample_seed})"
                )
        
        # If a background is needed, load background images
        self.backgrounds = []
        self._bg_cache = []  # preloaded background images (RGB), avoiding disk IO in every __getitem__ (matching mouse_fast)
        if self.use_background and self.background_dir and self.background_dir.exists():
            background_patterns = ['*.jpg', '*.jpeg', '*.png']
            for pattern in background_patterns:
                self.backgrounds.extend(list(self.background_dir.glob(pattern)))
            for bg_file in self.backgrounds:
                bg = cv2.imread(str(bg_file))
                if bg is not None:
                    self._bg_cache.append(cv2.cvtColor(bg, cv2.COLOR_BGR2RGB))

        logging.info(f"Loaded {len(self.obj_files)} object files")
        if self.use_background:
            logging.info(
                f"Loaded {len(self.backgrounds)} background images, preloaded {len(self._bg_cache)} into the memory cache"
            )

    
    def _find_object_files(self):
        """Find object image files (supports the root directory or the crop/ subdirectory; supports pure numeric or frame_000123 naming)"""
        import re
        search_dir = self.crop_dir if self.crop_dir is not None else self.obj_mask_dir
        obj_patterns = ['*.jpg', '*.jpeg', '*.png']
        obj_files: List[Path] = []
        for pattern in obj_patterns:
            obj_files.extend(list(search_dir.glob(pattern)))
        name_ok = re.compile(r'^\d+$|^frame_\d+$')  # e.g., 0001 or frame_000123
        filtered_files: List[Path] = []
        for f in obj_files:
            stem = f.stem
            if '_mask' in stem:
                continue
            if name_ok.match(stem):
                filtered_files.append(f)
        return sorted(filtered_files)
    
    def _find_mask_file(self, obj_file):
        """Find the corresponding mask file (preferring the mask/ subdirectory)"""
        base_name = obj_file.stem
        search_dir = self.mask_dir if self.mask_dir is not None else self.obj_mask_dir
        # Common naming: <stem>_mask.(png/jpg/jpeg) or variants that contain mask
        candidates = [
            search_dir / f"{base_name}_mask.png",
            search_dir / f"{base_name}_mask.jpg",
            search_dir / f"{base_name}_mask.jpeg",
            search_dir / f"mask_{base_name}.png",
            search_dir / f"{base_name}.mask.png",
        ]
        for m in candidates:
            if m.exists():
                return m
        # Loose matching
        any_mask = list(search_dir.glob(f"*{base_name}*mask*"))
        if any_mask:
            return any_mask[0]
        raise FileNotFoundError(f"No mask file found for object {obj_file} (in {search_dir})")
    
    def _get_background(self, size=None):
        """Get a background image (read from the memory cache, avoiding disk IO)"""
        if not self.use_background or not self._bg_cache:
            # Create a solid-color background
            if size is None:
                size = (int(self.target_size[0] * self.background_scale),
                        int(self.target_size[1] * self.background_scale))
            bg = np.ones((size[0], size[1], 3), dtype=np.uint8) * 255
            return bg

        bg = random.choice(self._bg_cache)
        if size is not None:
            bg = cv2.resize(bg, (size[1], size[0]))
        # Return a copy so augmentation does not modify the cached original image
        return bg.copy()
    
    def _paste_object_on_background(self, obj_img, obj_mask, background, position='random', margin=0):
        """
        Paste the object onto the background
        
        Args:
            obj_img: object image (RGB)
            obj_mask: object mask (binary, 0 and 255)
            background: background image
            position: placement position ('random', 'center', or an (x, y) coordinate)
            margin: minimum fixed distance between the object and the background edges (pixels)
        
        Returns:
            result: composite image
            bbox: bounding box (x1, y1, x2, y2)
            scale_factor: scale factor (if the object was resized)
        """
        bg_h, bg_w = background.shape[:2]
        obj_h, obj_w = obj_img.shape[:2]
        
        # Make sure margin is non-negative and reasonable (cannot exceed half of the background size)
        margin = max(0, int(margin))
        max_margin = min(bg_w, bg_h) // 2
        margin = min(margin, max_margin)
        
        # Compute the valid region where the object can be placed (taking margins into account)
        # The top-left corner of the valid region is at least (margin, margin)
        # The bottom-right corner of the valid region is at most (bg_w - obj_w - margin, bg_h - obj_h - margin)
        min_x = margin
        min_y = margin
        max_x = bg_w - obj_w - margin
        max_y = bg_h - obj_h - margin
        
        # Determine the placement position
        if position == 'random':
            # Check whether the object fits into the background while satisfying the margin requirement
            if max_x < min_x or max_y < min_y:
                # If the object is too large (including margins), it must be resized first
                # The scale factor must ensure: obj_w * scale + 2*margin <= bg_w
                scale_factor = min(
                    (bg_w - 2 * margin) / obj_w,
                    (bg_h - 2 * margin) / obj_h
                )
                new_w = int(obj_w * scale_factor)
                new_h = int(obj_h * scale_factor)
                obj_img = cv2.resize(obj_img, (new_w, new_h))
                obj_mask = cv2.resize(obj_mask, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
                _, obj_mask = cv2.threshold(obj_mask, 127, 255, cv2.THRESH_BINARY)
                obj_h, obj_w = new_h, new_w
                
                # Recompute the valid region after resizing
                max_x = bg_w - obj_w - margin
                max_y = bg_h - obj_h - margin
                # At this point max_x >= min_x and max_y >= min_y should hold
            else:
                scale_factor = 1.0
            # Randomly choose a position within the valid region
            pos_x = random.randint(min_x, max(max_x, min_x))
            pos_y = random.randint(min_y, max(max_y, min_y))
            
        elif position == 'center':
            # Center the placement and ensure margins
            # If the object is too large to be centered while satisfying margins, use scaling
            required_width_for_margin = obj_w + 2 * margin
            required_height_for_margin = obj_h + 2 * margin
            
            if required_width_for_margin > bg_w or required_height_for_margin > bg_h:
                # Scaling is needed
                scale_factor = min(
                    (bg_w - 2 * margin) / obj_w,
                    (bg_h - 2 * margin) / obj_h
                )
                new_w = int(obj_w * scale_factor)
                new_h = int(obj_h * scale_factor)
                obj_img = cv2.resize(obj_img, (new_w, new_h))
                obj_mask = cv2.resize(obj_mask, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
                _, obj_mask = cv2.threshold(obj_mask, 127, 255, cv2.THRESH_BINARY)
                obj_h, obj_w = new_h, new_w
            else:
                scale_factor = 1.0
            
            # Compute the centered position
            pos_x = (bg_w - obj_w) // 2
            pos_y = (bg_h - obj_h) // 2
            
            # Adjust the position so the margin requirement is satisfied
            pos_x = max(margin, min(pos_x, bg_w - obj_w - margin))
            pos_y = max(margin, min(pos_y, bg_h - obj_h - margin))
        else:
            # position is an (x, y) coordinate
            pos_x, pos_y = position
            scale_factor = 1.0
            # Force the user-specified position to satisfy the margin requirement
            pos_x = max(margin, min(pos_x, bg_w - obj_w - margin))
            pos_y = max(margin, min(pos_y, bg_h - obj_h - margin))
        
        # Final safety check (should always hold)
        pos_x = max(0, min(pos_x, bg_w - obj_w))
        pos_y = max(0, min(pos_y, bg_h - obj_h))
        
        # Create a copy of the background
        result = background.copy()
        
        # Get the region of the background to paste onto
        roi = result[pos_y:pos_y+obj_h, pos_x:pos_x+obj_w]
        
        # Make sure obj_mask has 3 channels
        if len(obj_mask.shape) == 2:
            obj_mask_3ch = np.stack([obj_mask, obj_mask, obj_mask], axis=2)
        else:
            obj_mask_3ch = obj_mask
        
        # Make sure the mask matches the ROI shape
        if obj_mask_3ch.shape != roi.shape:
            obj_mask_3ch = cv2.resize(obj_mask_3ch, (roi.shape[1], roi.shape[0]))
            _, obj_mask_3ch = cv2.threshold(obj_mask_3ch[:, :, 0], 127, 255, cv2.THRESH_BINARY)
            obj_mask_3ch = np.stack([obj_mask_3ch, obj_mask_3ch, obj_mask_3ch], axis=2)
        
        # Normalize the mask to the 0-1 range
        mask_normalized = obj_mask_3ch.astype(float) / 255.0
        
        # Blend the object and the background using the mask
        blended_roi = (obj_img * mask_normalized + roi * (1 - mask_normalized)).astype(np.uint8)
        
        # Put the blended region back into the background
        result[pos_y:pos_y+obj_h, pos_x:pos_x+obj_w] = blended_roi
        
        bbox = (pos_x, pos_y, pos_x + obj_w, pos_y + obj_h)

        final_obj_mask = np.zeros((bg_h, bg_w), dtype=np.uint8)
        final_obj_mask[pos_y:pos_y+obj_h, pos_x:pos_x+obj_w] = obj_mask

        if self.outline_object and self.outline_thickness > 0:
            result = draw_object_outline(
                result, final_obj_mask, outline_thickness=self.outline_thickness)

        # 4th value: object mask on the background canvas (pre-resize), so callers
        # can locate the pasted object (e.g. centroid-dot drawing on final image).
        return result, bbox, scale_factor, final_obj_mask

    def _paste_object_align_base(
        self,
        obj_img,
        obj_mask,
        background,
        base_xy,
        anchor_xy,
    ):
        """Paste so that mask base (base_xy in crop) lands on canvas anchor_xy.

        Allows the crop to partially leave the background; only the overlap is written.
        Keypoints use the same unclamped top-left offset as the conceptual paste.
        """
        bg_h, bg_w = background.shape[:2]
        obj_h, obj_w = obj_img.shape[:2]
        bx, by = float(base_xy[0]), float(base_xy[1])
        ax, ay = float(anchor_xy[0]), float(anchor_xy[1])
        pos_x = int(round(ax - bx))
        pos_y = int(round(ay - by))
        scale_factor = 1.0

        result = background.copy()
        final_obj_mask = np.zeros((bg_h, bg_w), dtype=np.uint8)

        src_x0 = max(0, -pos_x)
        src_y0 = max(0, -pos_y)
        src_x1 = min(obj_w, bg_w - pos_x)
        src_y1 = min(obj_h, bg_h - pos_y)
        if src_x1 > src_x0 and src_y1 > src_y0:
            dst_x0 = pos_x + src_x0
            dst_y0 = pos_y + src_y0
            dst_x1 = pos_x + src_x1
            dst_y1 = pos_y + src_y1
            roi = result[dst_y0:dst_y1, dst_x0:dst_x1]
            patch = obj_img[src_y0:src_y1, src_x0:src_x1]
            patch_mask = obj_mask[src_y0:src_y1, src_x0:src_x1]
            if len(patch_mask.shape) == 2:
                mask_3ch = np.stack([patch_mask, patch_mask, patch_mask], axis=2)
            else:
                mask_3ch = patch_mask
            if mask_3ch.shape[:2] != roi.shape[:2]:
                mask_3ch = cv2.resize(mask_3ch, (roi.shape[1], roi.shape[0]))
                _, m0 = cv2.threshold(mask_3ch[:, :, 0], 127, 255, cv2.THRESH_BINARY)
                mask_3ch = np.stack([m0, m0, m0], axis=2)
                patch_mask = m0
            mask_n = mask_3ch.astype(np.float32) / 255.0
            result[dst_y0:dst_y1, dst_x0:dst_x1] = (
                patch.astype(np.float32) * mask_n + roi.astype(np.float32) * (1.0 - mask_n)
            ).astype(np.uint8)
            final_obj_mask[dst_y0:dst_y1, dst_x0:dst_x1] = patch_mask

        if self.outline_object and self.outline_thickness > 0:
            result = draw_object_outline(
                result, final_obj_mask, outline_thickness=self.outline_thickness)

        bbox = (pos_x, pos_y, pos_x + obj_w, pos_y + obj_h)
        return result, bbox, scale_factor, final_obj_mask
    
    def _adjust_keypoints_for_background(self, keypoints, bbox, scale_factor=1.0):
        """
        Adjust keypoint coordinates to fit the background image
        
        Args:
            keypoints: keypoint list on the object image [(x, y), ...]
            bbox: bounding box of the object on the background (x1, y1, x2, y2)
            scale_factor: scale factor of the object
        
        Returns:
            keypoint list on the background image
        """
        x1, y1, x2, y2 = bbox
        adjusted_keypoints = []
        
        for x, y in keypoints:
            # Apply scaling (if the object was resized)
            x_scaled = x * scale_factor
            y_scaled = y * scale_factor
            
            # Add the offset
            x_final = x1 + x_scaled
            y_final = y1 + y_scaled
            
            adjusted_keypoints.append((float(x_final), float(y_final)))
        
        return adjusted_keypoints
    
    def _filter_keypoints(self, keypoints, image_shape):
        """
        Filter out keypoints that fall outside the image boundaries
        
        Args:
            keypoints: keypoint list [(x, y), ...]
            image_shape: image shape (height, width)
        
        Returns:
            filtered keypoint list and the validity mask
        """
        h, w = image_shape[:2]
        valid_keypoints = []
        valid_mask = []
        
        for x, y in keypoints:
            if 0 <= x < w and 0 <= y < h:
                valid_keypoints.append((x, y))
                valid_mask.append(True)
            else:
                valid_mask.append(False)
        
        return valid_keypoints, valid_mask
    
    def resample(self, seed=None):
        """per-epoch resampling: randomly draw subsample_size entries from the full obj_files without replacement."""
        if not self._subsample_per_epoch:
            return
        n = len(self.all_obj_files)
        if self._subsample_size is None or self._subsample_size <= 0 or n <= self._subsample_size:
            self.obj_files = list(self.all_obj_files)
            return
        rng = random.Random(seed) if seed is not None else random.Random()
        self.obj_files = rng.sample(self.all_obj_files, self._subsample_size)

    def __len__(self):
        return len(self.obj_files)
    
    def __getitem__(self, idx):
        """
        Generate num_views augmented samples with one-to-one corresponding keypoints.
        
        Returns:
            when num_views == 2:
                image0/image1 [1,H,W], keypoints0/keypoints1 [N,2]
            when num_views == 3:
                additionally image2 [1,H,W], keypoints2 [N,2]
        """
        # Load the original object and mask
        obj_file = self.obj_files[idx]
        mask_file = self._find_mask_file(obj_file)
        
        # Load the image and mask (returns an RGB image)
        obj_img, mask = load_image_and_mask(str(obj_file), str(mask_file), to_rgb=True)

        # Sample keypoints from the original mask (using the format expected by Albumentations)
        original_keypoints = sample_keypoints_from_mask(
            mask, 
            num_points=self.num_keypoints,
            min_points=self.min_keypoints
        )
        
        if len(original_keypoints) < self.min_keypoints:
            # If there are too few keypoints, use some fixed positions
            h, w = mask.shape
            original_keypoints = [(w//4, h//4, 0.0, 1.0), 
                                  (w//2, h//4, 0.0, 1.0), 
                                  (3*w//4, h//4, 0.0, 1.0),
                                  (w//4, h//2, 0.0, 1.0), 
                                  (w//2, h//2, 0.0, 1.0), 
                                  (3*w//4, h//2, 0.0, 1.0)]
            original_keypoints = original_keypoints[:self.min_keypoints]
        
        # ---- 1. Per-view augmentation + paste onto the background + resize ----
        # The background uses the native camera resolution (same size as the original frame): the native crop is pasted directly onto that canvas,
        # and finally the whole thing (with the background) is resized to target_size. This keeps the worm's proportion on the final canvas identical to the original frame,
        # and the resize interpolation acts on the worm + background as a whole, matching the imaging characteristics of inference (full-frame resize).
        background = None
        if self.use_background:
            background = self._get_background(None)
        
        final_imgs_gray = []          # length = num_views
        final_keypoints_list = []     # length = num_views, each item is list[(x, y), ...]
        for _ in range(self.num_views):
            aug_img, aug_mask, aug_kpts = apply_augmentation_to_object(
                obj_img, mask, original_keypoints, self.aug_pipeline
            )
            if self.use_background:
                used_fixed = False
                if self.fixed_base_aug:
                    base_xy = mask_endpoint_xy(aug_mask, self.fixed_base_end)
                    if base_xy is not None:
                        bg_h, bg_w = background.shape[:2]
                        j = self.fixed_base_anchor_jitter
                        ax = (self.fixed_base_anchor_x + random.uniform(-j, j)) * bg_w
                        ay = (self.fixed_base_anchor_y + random.uniform(-j, j)) * bg_h
                        ax = float(np.clip(ax, 0, bg_w - 1))
                        ay = float(np.clip(ay, 0, bg_h - 1))
                        final_img, bbox, scale, obj_mask_on_bg = self._paste_object_align_base(
                            aug_img, aug_mask, background, base_xy, (ax, ay)
                        )
                        used_fixed = True
                if not used_fixed:
                    final_img, bbox, scale, obj_mask_on_bg = self._paste_object_on_background(
                        aug_img, aug_mask, background, position='random'
                    )
                final_kpts = self._adjust_keypoints_for_background(aug_kpts, bbox, scale)
            else:
                final_img = aug_img
                final_kpts = aug_kpts
            
            final_img, final_kpts = resize_image_and_keypoints(
                final_img, final_kpts, self.target_size
            )

            # ---- Centroid-dot anchor ----
            # Draw the dot on the final resized canvas before RGB2GRAY: the centroid is taken from the obj mask that goes through the same
            # paste+resize pipeline as the worm, guaranteeing the dot sticks to the worm and its radius matches inference (dots drawn on the 832 image)
            # exactly. The black dot has signature = 0 after RGB2GRAY.
            if self.draw_centroid_dot:
                tgt_h, tgt_w = self.target_size[:2]
                if final_img.shape[0] == tgt_h and final_img.shape[1] == tgt_w and self.use_background:
                    final_mask = cv2.resize(obj_mask_on_bg, (tgt_w, tgt_h), interpolation=cv2.INTER_NEAREST)
                    cc = mask_centroid_xy(final_mask)
                    if cc is not None:
                        draw_centroid_dot_from_xy(
                            final_img, cc[0], cc[1],
                            radius_px=self.centroid_dot_radius, is_rgb=True,
                            marker_type=self.centroid_dot_marker
                        )

            if final_img.ndim == 3:
                final_img_gray = cv2.cvtColor(final_img, cv2.COLOR_RGB2GRAY)
            else:
                final_img_gray = final_img
            final_imgs_gray.append(final_img_gray)
            final_keypoints_list.append(final_kpts)
        
        # ---- 2. Keep only keypoints that lie inside the image in all views ----
        shapes = [im.shape for im in final_imgs_gray]   # [(H, W), ...]
        valid_per_view = [[] for _ in range(self.num_views)]
        for kps in zip(*final_keypoints_list):
            ok = True
            for v, (x, y) in enumerate(kps):
                h_v, w_v = shapes[v]
                if not (0 <= x < w_v and 0 <= y < h_v):
                    ok = False
                    break
            if ok:
                for v, kp in enumerate(kps):
                    valid_per_view[v].append(kp)
        
        # ---- 3. If not enough, pad with a set of fallback keypoints around the image center ----
        if len(valid_per_view[0]) < self.min_keypoints:
            needed = self.min_keypoints - len(valid_per_view[0])
            h, w = final_imgs_gray[0].shape
            center_kps = [
                (w//4, h//4), (w//2, h//4), (3*w//4, h//4),
                (w//4, h//2), (w//2, h//2), (3*w//4, h//2),
                (w//4, 3*h//4), (w//2, 3*h//4), (3*w//4, 3*h//4)
            ]
            for _ in range(needed):
                center_kp = random.choice(center_kps)
                for v in range(self.num_views):
                    valid_per_view[v].append(center_kp)
        
        # Still not enough: repeat randomly
        if len(valid_per_view[0]) < self.min_keypoints:
            needed = self.min_keypoints - len(valid_per_view[0])
            for _ in range(needed):
                ri = random.randint(0, len(valid_per_view[0]) - 1)
                for v in range(self.num_views):
                    valid_per_view[v].append(valid_per_view[v][ri])
        
        # Cap the maximum number of keypoints
        if len(valid_per_view[0]) > self.num_keypoints:
            for v in range(self.num_views):
                valid_per_view[v] = valid_per_view[v][:self.num_keypoints]
        
        # ---- 4. Convert to tensors and assemble the return value ----
        out = {}
        for v in range(self.num_views):
            kpts_arr = np.array(valid_per_view[v], dtype=np.float32)
            img_tensor = torch.from_numpy(final_imgs_gray[v]).unsqueeze(0).float() / 255.0
            kpts_tensor = torch.from_numpy(kpts_arr).float()
            out[f'image{v}'] = img_tensor
            out[f'keypoints{v}'] = kpts_tensor
        return out

def collate_fn(batch):
    """
    Custom batch collation function handling a variable number of keypoints
    
    Args:
        batch: list of batch data items
    
    Returns:
        collated batch data
    """
    if not batch:
        return {}
    
    # Process the image data
    image0 = torch.stack([item['image0'] for item in batch])
    image1 = torch.stack([item['image1'] for item in batch])
    
    # Keep the keypoint data as lists (since the number of keypoints may differ per sample)
    keypoints0 = [item['keypoints0'] for item in batch]
    keypoints1 = [item['keypoints1'] for item in batch]
    
    # Other metadata
    original_paths = [item.get('original_path', '') for item in batch]
    aug_ids = [item.get('aug_id', 0) for item in batch]
    
    return {
        'image0': image0,
        'image1': image1,
        'keypoints0': keypoints0,
        'keypoints1': keypoints1,
        'original_paths': original_paths,
        'aug_ids': aug_ids
    }

def main():
    """Test the dataset"""
    # Configure logging
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    
    # Define the augmentation config
    aug_config = {
        'rotate_limit': 360,  # rotation limit
        'scale_limit': 0.3,   # scaling limit
        'shear_limit': 15,    # shear limit
        'elastic_alpha': 50,  # elastic deformation parameter
        'shift_limit': 0.2,   # translation limit
        'brightness_contrast': False,  # whether to adjust brightness and contrast
        'blur_limit': 3,      # blur limit
        'grid_distortion': True,  # whether to enable grid distortion
        'grid_distortion_steps': 5,  # grid distortion steps
        'grid_distortion_limit': 0.3,  # grid distortion limit
        'color_jitter': True,  # whether to enable color jitter
        'color_jitter_brightness': 0.2,  # brightness jitter range
        'color_jitter_contrast': 0.2,    # contrast jitter range
        'color_jitter_saturation': 0.3,  # saturation jitter range
        'color_jitter_hue': 0.1,         # hue jitter range
        'noise_limit': 0.05,  # noise limit
        'cutout': True,       # use CutOut augmentation
        'cutout_max_holes': 8,  # maximum number of CutOut holes
    }
    
    # Create the dataset
    dataset = AugmentedObjectDataset(
        obj_mask_dir='data/ourdataset/material',  # change this to your data directory
        target_size=(832, 832),  # target size
        num_keypoints=10,        # sample 10 keypoints per object
        aug_config=aug_config,   # augmentation config
        min_keypoints=6,         # minimum number of keypoints
        use_background=True,    # whether to use a background (paste the object onto the background)
        background_scale=1.5    # background scale factor
    )
    
    print(f"Dataset size: {len(dataset)}")
    
    # Create the data loader
    dataloader = DataLoader(
        dataset,
        batch_size=4,
        shuffle=True,
        num_workers=2,
        collate_fn=collate_fn,
        pin_memory=True
    )
    
    # Test the data loader
    for i, batch in enumerate(dataloader):
        print(f"\nBatch {i}:")
        print(f"  image0 shape: {batch['image0'].shape}")
        print(f"  image1 shape: {batch['image1'].shape}")
        print(f"  number of keypoints0: {[len(k) for k in batch['keypoints0']]}")
        print(f"  number of keypoints1: {[len(k) for k in batch['keypoints1']]}")
        
        if i >= 2:  # only inspect the first 3 batches
            break
    
    print("\nTest finished!")

if __name__ == "__main__":
    main()