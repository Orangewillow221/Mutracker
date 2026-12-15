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
from typing import Dict, List, Tuple, Optional
from tqdm import tqdm

def load_keypoints(kpt_path: Path) -> np.ndarray:
    """Load the keypoint file"""
    keypoints = []
    with open(kpt_path, 'r') as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith('#'):
                parts = line.split()
                if len(parts) >= 2:
                    x, y = float(parts[0]), float(parts[1])
                    keypoints.append([x, y])
    return np.array(keypoints, dtype=np.float32)

class ShapePreservingAugmentation:
    """Shape-preserving data augmentation (from create_augmented_dataset_no_duplicate.py)"""

    def __init__(self, img_size: Tuple[int, int]):
        self.img_height, self.img_width = img_size

    def apply_translation_with_replicate(self, image: np.ndarray, keypoints: np.ndarray,
                                        tx: float, ty: float) -> Tuple[np.ndarray, np.ndarray]:
        """Translation transform (edge replication)"""
        h, w = image.shape[:2]

        translation_matrix = np.array([
            [1, 0, tx],
            [0, 1, ty]
        ], dtype=np.float32)

        translated_img = cv2.warpAffine(image, translation_matrix, (w, h),
                                       borderMode=cv2.BORDER_REPLICATE)

        # Transform keypoints
        transformed_kpts = keypoints.copy()
        transformed_kpts[:, 0] += tx
        transformed_kpts[:, 1] += ty

        return translated_img, transformed_kpts

    def apply_rotation(self, image: np.ndarray, keypoints: np.ndarray,
                      angle: float) -> Tuple[np.ndarray, np.ndarray]:
        """Rotation transform"""
        h, w = image.shape[:2]
        center = (w / 2, h / 2)

        rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
        rotated_img = cv2.warpAffine(image, rotation_matrix, (w, h),
                                    borderMode=cv2.BORDER_REPLICATE)

        # Transform keypoints
        ones = np.ones(shape=(len(keypoints), 1))
        points_ones = np.hstack([keypoints, ones])
        transformed_points = rotation_matrix.dot(points_ones.T).T

        return rotated_img, transformed_points

    def apply_light_distortion(self, image: np.ndarray, keypoints: np.ndarray,
                              k1: float, k2: float) -> Tuple[np.ndarray, np.ndarray]:
        """Mild radial distortion"""
        h, w = image.shape[:2]
        cx, cy = w / 2, h / 2

        y_indices, x_indices = np.indices((h, w), dtype=np.float32)
        x_centered = x_indices - cx
        y_centered = y_indices - cy
        r = np.sqrt(x_centered**2 + y_centered**2)
        r_normalized = r / max(w, h)

        distortion_factor = 1 + k1 * r_normalized**2 + k2 * r_normalized**4
        x_distorted = x_centered * distortion_factor + cx
        y_distorted = y_centered * distortion_factor + cy

        map_x = x_distorted.astype(np.float32)
        map_y = y_distorted.astype(np.float32)

        distorted_img = cv2.remap(image, map_x, map_y, cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_REPLICATE)

        # Transform keypoints
        transformed_kpts = []
        for x, y in keypoints:
            x_centered = x - cx
            y_centered = y - cy
            r = np.sqrt(x_centered**2 + y_centered**2)
            r_normalized = r / max(w, h)

            distortion_factor = 1 + k1 * r_normalized**2 + k2 * r_normalized**4
            x_new = x_centered * distortion_factor + cx
            y_new = y_centered * distortion_factor + cy

            transformed_kpts.append([x_new, y_new])

        return distorted_img, np.array(transformed_kpts, dtype=np.float32)

    def apply_random_augmentation(self, image: np.ndarray, keypoints: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Apply random augmentation (translation -> rotation -> mild distortion)"""
        current_img = image.copy()
        current_kpts = keypoints.copy()

        # Rotation: 0-360 degrees
        angle = random.uniform(0, 360)

        # Translation: 15% range
        max_translation = 0.15
        tx = random.uniform(-self.img_width * max_translation, self.img_width * max_translation)
        ty = random.uniform(-self.img_height * max_translation, self.img_height * max_translation)

        # Mild radial distortion
        k1 = random.uniform(-0.02, 0.02)#0.02
        k2 = random.uniform(-0.002, 0.002)#0.002

        # Apply transforms
        if abs(tx) > 0.5 or abs(ty) > 0.5:
            current_img, current_kpts = self.apply_translation_with_replicate(current_img, current_kpts, tx, ty)

        if abs(angle) > 0.1:
            current_img, current_kpts = self.apply_rotation(current_img, current_kpts, angle)

        if abs(k1) > 0.001 or abs(k2) > 0.001:
            current_img, current_kpts = self.apply_light_distortion(current_img, current_kpts, k1, k2)

        return current_img, current_kpts

    def apply_fixed_augmentation(self, image: np.ndarray, keypoints: np.ndarray,
                                 angle: float = 0.0,
                                 tx: float = 10.0,
                                 ty: float = 10.0,
                                 k1: float = 0.0,
                                 k2: float = 0.0) -> Tuple[np.ndarray, np.ndarray]:
        """Apply augmentation with fixed parameters (translation -> rotation -> mild distortion)

        Args:
            image: input image
            keypoints: input keypoints
            angle: rotation angle (degrees), default 45 degrees
            tx: translation in pixels along X, default 0
            ty: translation in pixels along Y, default 0
            k1: radial distortion coefficient 1, default 0.01
            k2: radial distortion coefficient 2, default 0.001

        Returns:
            augmented image and keypoints
        """
        current_img = image.copy()
        current_kpts = keypoints.copy()

        # Apply translation transform
        if abs(tx) > 0.5 or abs(ty) > 0.5:
            current_img, current_kpts = self.apply_translation_with_replicate(current_img, current_kpts, tx, ty)

        # Apply rotation transform
        if abs(angle) > 0.1:
            current_img, current_kpts = self.apply_rotation(current_img, current_kpts, angle)

        # Apply radial distortion
        if abs(k1) > 0.001 or abs(k2) > 0.001:
            current_img, current_kpts = self.apply_light_distortion(current_img, current_kpts, k1, k2)

        return current_img, current_kpts


class DynamicAugmentationDataset(Dataset):
    """PyTorch Dataset with dynamic augmentation"""

    def __init__(self, data_dir: str, target_size=(860, 1080)):
        self.data_dir = Path(data_dir)
        self.target_size = target_size

        # Load all images and keypoints
        self.image_files = sorted([f for f in self.data_dir.glob('*.jpg')])
        self.valid_samples = []

        # Preload and validate all samples
        for img_file in self.image_files:
            kpt_file = self.data_dir / f"{img_file.stem}_keypoints.txt"
            if kpt_file.exists():
                # Quick keypoint count validation
                try:
                    kpts = load_keypoints(kpt_file)
                    if len(kpts) >= 6:
                        self.valid_samples.append((img_file, kpt_file))
                except:
                    continue

        logging.info(f"Loaded {len(self.valid_samples)} valid samples from {data_dir}")

    def __len__(self):
        # If bidirectional training is enabled, the dataset size doubles
        base_length = len(self.valid_samples)
        return base_length * 2

    def __getitem__(self, idx):
        """Dynamically generate augmented sample pairs

        If bidirectional training is enabled, even indices return aug->orig and odd indices return orig->aug
        Otherwise only aug->orig is returned
        """
        # Compute the actual sample index
        actual_idx = idx // 2 
        img_file, kpt_file = self.valid_samples[actual_idx]

        # Load the original image and keypoints
        img_original = cv2.imread(str(img_file), cv2.IMREAD_GRAYSCALE)#grayscale
        kpts_original = load_keypoints(kpt_file)

        # Resize to the target size
        original_size = (img_original.shape[1], img_original.shape[0])
        img_resized = cv2.resize(img_original, self.target_size)

        scale_x = self.target_size[0] / original_size[0]
        scale_y = self.target_size[1] / original_size[1]
        kpts_resized = kpts_original.copy()
        kpts_resized[:, 0] *= scale_x
        kpts_resized[:, 1] *= scale_y

        # Apply random augmentation
        augmentor = ShapePreservingAugmentation(img_resized.shape[:2])
        img_augmented, kpts_augmented = augmentor.apply_random_augmentation(img_resized, kpts_resized)
        # img_augmented, kpts_augmented = augmentor.apply_random_augmentation(img_resized, kpts_resized)

        # Filter valid keypoints
        h, w = img_augmented.shape
        valid_mask = (
            (kpts_resized[:, 0] >= 0) & (kpts_resized[:, 0] < w) &
            (kpts_resized[:, 1] >= 0) & (kpts_resized[:, 1] < h) &
            (kpts_augmented[:, 0] >= 0) & (kpts_augmented[:, 0] < w) &
            (kpts_augmented[:, 1] >= 0) & (kpts_augmented[:, 1] < h)
        )

        kpts_resized_valid = kpts_resized[valid_mask]
        kpts_augmented_valid = kpts_augmented[valid_mask]

        # Convert to tensors (do not move to GPU; collate_fn handles that)
        img_resized_tensor = torch.from_numpy(img_resized).unsqueeze(0).float() / 255.0
        img_augmented_tensor = torch.from_numpy(img_augmented).unsqueeze(0).float() / 255.0
        kpts_resized_tensor = torch.from_numpy(kpts_resized_valid).float()
        kpts_augmented_tensor = torch.from_numpy(kpts_augmented_valid).float()
        
        # if idx % 2 == 1:
        #     # Reverse: points on the original image as input, points on the augmented image as GT
        #     return {
        #         'image0': img_resized_tensor,     # original image (already resized)
        #         'image1': img_resized_tensor,  # augmented image
        #         'keypoints0': kpts_resized_tensor,  # keypoints on the original image
        #         'keypoints1': kpts_resized_tensor  # keypoints on the augmented image (ground truth)
        #     }
        # else:
        #     # Forward: points on the augmented image as input, points on the original image as GT
        #     return {
        #         'image0': img_resized_tensor,  # augmented image
        #         'image1': img_resized_tensor,     # original image (already resized)
        #         'keypoints0': kpts_resized_tensor,  # keypoints on the augmented image
        #         'keypoints1': kpts_resized_tensor  # keypoints on the original image (ground truth)
        #     }
        
        # Bidirectional training: even indices aug->orig, odd indices orig->aug
        if idx % 2 == 1:
            # Reverse: points on the original image as input, points on the augmented image as GT
            return {
                'image0': img_resized_tensor,     # original image (already resized)
                'image1': img_augmented_tensor,  # augmented image
                'keypoints0': kpts_resized_tensor,  # keypoints on the original image
                'keypoints1': kpts_augmented_tensor  # keypoints on the augmented image (ground truth)
            }
        else:
            # Forward: points on the augmented image as input, points on the original image as GT
            return {
                'image0': img_augmented_tensor,  # augmented image
                'image1': img_resized_tensor,     # original image (already resized)
                'keypoints0': kpts_augmented_tensor,  # keypoints on the augmented image
                'keypoints1': kpts_resized_tensor  # keypoints on the original image (ground truth)
            }

#   batch = {
#       'image0': Tensor,    # shape: [B, 832, 832]
#       'image1': Tensor,    # shape: [B, 832, 832]
#       'keypoints0': List[Tensor],  # list of length B, each element has shape [N_i, 2]
#       'keypoints1': List[Tensor],  # list of length B, each element has shape [N_i, 2]
#   }