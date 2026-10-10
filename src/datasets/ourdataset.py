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
    """加载关键点文件"""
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
    """形状保持的数据增广（来自create_augmented_dataset_no_duplicate.py）"""

    def __init__(self, img_size: Tuple[int, int]):
        self.img_height, self.img_width = img_size

    def apply_translation_with_replicate(self, image: np.ndarray, keypoints: np.ndarray,
                                        tx: float, ty: float) -> Tuple[np.ndarray, np.ndarray]:
        """平移变换（边缘复制）"""
        h, w = image.shape[:2]

        translation_matrix = np.array([
            [1, 0, tx],
            [0, 1, ty]
        ], dtype=np.float32)

        translated_img = cv2.warpAffine(image, translation_matrix, (w, h),
                                       borderMode=cv2.BORDER_REPLICATE)

        # 变换关键点
        transformed_kpts = keypoints.copy()
        transformed_kpts[:, 0] += tx
        transformed_kpts[:, 1] += ty

        return translated_img, transformed_kpts

    def apply_rotation(self, image: np.ndarray, keypoints: np.ndarray,
                      angle: float) -> Tuple[np.ndarray, np.ndarray]:
        """旋转变换"""
        h, w = image.shape[:2]
        center = (w / 2, h / 2)

        rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
        rotated_img = cv2.warpAffine(image, rotation_matrix, (w, h),
                                    borderMode=cv2.BORDER_REPLICATE)

        # 变换关键点
        ones = np.ones(shape=(len(keypoints), 1))
        points_ones = np.hstack([keypoints, ones])
        transformed_points = rotation_matrix.dot(points_ones.T).T

        return rotated_img, transformed_points

    def apply_light_distortion(self, image: np.ndarray, keypoints: np.ndarray,
                              k1: float, k2: float) -> Tuple[np.ndarray, np.ndarray]:
        """轻度径向畸变"""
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

        # 变换关键点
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
        """应用随机增广（平移→旋转→轻度畸变）"""
        current_img = image.copy()
        current_kpts = keypoints.copy()

        # 旋转: 0-360度
        angle = random.uniform(0, 360)

        # 平移: 15%范围
        max_translation = 0.15
        tx = random.uniform(-self.img_width * max_translation, self.img_width * max_translation)
        ty = random.uniform(-self.img_height * max_translation, self.img_height * max_translation)

        # 轻度径向畸变
        k1 = random.uniform(-0.02, 0.02)#0.02
        k2 = random.uniform(-0.002, 0.002)#0.002

        # 应用变换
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
        """应用固定参数的增广（平移→旋转→轻度畸变）

        Args:
            image: 输入图像
            keypoints: 输入关键点
            angle: 旋转角度（度）, 默认45度
            tx: X方向平移像素, 默认0
            ty: Y方向平移像素, 默认0
            k1: 径向畸变系数1, 默认0.01
            k2: 径向畸变系数2, 默认0.001

        Returns:
            增广后的图像和关键点
        """
        current_img = image.copy()
        current_kpts = keypoints.copy()

        # 应用平移变换
        if abs(tx) > 0.5 or abs(ty) > 0.5:
            current_img, current_kpts = self.apply_translation_with_replicate(current_img, current_kpts, tx, ty)

        # 应用旋转变换
        if abs(angle) > 0.1:
            current_img, current_kpts = self.apply_rotation(current_img, current_kpts, angle)

        # 应用径向畸变
        if abs(k1) > 0.001 or abs(k2) > 0.001:
            current_img, current_kpts = self.apply_light_distortion(current_img, current_kpts, k1, k2)

        return current_img, current_kpts


class DynamicAugmentationDataset(Dataset):
    """支持动态增强的PyTorch Dataset"""

    def __init__(self, data_dir: str, target_size=(860, 1080)):
        self.data_dir = Path(data_dir)
        self.target_size = target_size

        # 加载所有图片和关键点
        self.image_files = sorted([f for f in self.data_dir.glob('*.jpg')])
        self.valid_samples = []

        # 预加载并验证所有样本
        for img_file in self.image_files:
            kpt_file = self.data_dir / f"{img_file.stem}_keypoints.txt"
            if kpt_file.exists():
                # 快速验证关键点数量
                try:
                    kpts = load_keypoints(kpt_file)
                    if len(kpts) >= 6:
                        self.valid_samples.append((img_file, kpt_file))
                except:
                    continue

        logging.info(f"Loaded {len(self.valid_samples)} valid samples from {data_dir}")

    def __len__(self):
        # 如果启用双向训练，数据集大小翻倍
        base_length = len(self.valid_samples)
        return base_length * 2

    def __getitem__(self, idx):
        """动态生成增强样本对

        如果启用双向训练，偶数索引返回 aug->orig，奇数索引返回 orig->aug
        否则只返回 aug->orig
        """
        # 计算实际的样本索引
        actual_idx = idx // 2 
        img_file, kpt_file = self.valid_samples[actual_idx]

        # 加载原始图片和关键点
        img_original = cv2.imread(str(img_file), cv2.IMREAD_GRAYSCALE)#灰度
        kpts_original = load_keypoints(kpt_file)

        # Resize到目标尺寸
        original_size = (img_original.shape[1], img_original.shape[0])
        img_resized = cv2.resize(img_original, self.target_size)

        scale_x = self.target_size[0] / original_size[0]
        scale_y = self.target_size[1] / original_size[1]
        kpts_resized = kpts_original.copy()
        kpts_resized[:, 0] *= scale_x
        kpts_resized[:, 1] *= scale_y

        # 应用随机增广
        augmentor = ShapePreservingAugmentation(img_resized.shape[:2])
        img_augmented, kpts_augmented = augmentor.apply_random_augmentation(img_resized, kpts_resized)
        # img_augmented, kpts_augmented = augmentor.apply_random_augmentation(img_resized, kpts_resized)

        # 过滤有效关键点
        h, w = img_augmented.shape
        valid_mask = (
            (kpts_resized[:, 0] >= 0) & (kpts_resized[:, 0] < w) &
            (kpts_resized[:, 1] >= 0) & (kpts_resized[:, 1] < h) &
            (kpts_augmented[:, 0] >= 0) & (kpts_augmented[:, 0] < w) &
            (kpts_augmented[:, 1] >= 0) & (kpts_augmented[:, 1] < h)
        )

        kpts_resized_valid = kpts_resized[valid_mask]
        kpts_augmented_valid = kpts_augmented[valid_mask]

        # 转换为tensor (不要放到GPU，collate_fn会处理)
        img_resized_tensor = torch.from_numpy(img_resized).unsqueeze(0).float() / 255.0
        img_augmented_tensor = torch.from_numpy(img_augmented).unsqueeze(0).float() / 255.0
        kpts_resized_tensor = torch.from_numpy(kpts_resized_valid).float()
        kpts_augmented_tensor = torch.from_numpy(kpts_augmented_valid).float()
        
        # if idx % 2 == 1:
        #     # 反向：原始图像上的点作为输入，增广图像上的点作为GT
        #     return {
        #         'image0': img_resized_tensor,     # 原始图像（已resize）
        #         'image1': img_resized_tensor,  # 增强后的图像
        #         'keypoints0': kpts_resized_tensor,  # 原始图像上的关键点
        #         'keypoints1': kpts_resized_tensor  # 增强图像上的关键点（ground truth）
        #     }
        # else:
        #     # 正向：增广图像上的点作为输入，原始图像上的点作为GT
        #     return {
        #         'image0': img_resized_tensor,  # 增强后的图像
        #         'image1': img_resized_tensor,     # 原始图像（已resize）
        #         'keypoints0': kpts_resized_tensor,  # 增强图像上的关键点
        #         'keypoints1': kpts_resized_tensor  # 原始图像上的关键点（ground truth）
        #     }
        
        # 双向训练：偶数索引 aug->orig，奇数索引 orig->aug
        if idx % 2 == 1:
            # 反向：原始图像上的点作为输入，增广图像上的点作为GT
            return {
                'image0': img_resized_tensor,     # 原始图像（已resize）
                'image1': img_augmented_tensor,  # 增强后的图像
                'keypoints0': kpts_resized_tensor,  # 原始图像上的关键点
                'keypoints1': kpts_augmented_tensor  # 增强图像上的关键点（ground truth）
            }
        else:
            # 正向：增广图像上的点作为输入，原始图像上的点作为GT
            return {
                'image0': img_augmented_tensor,  # 增强后的图像
                'image1': img_resized_tensor,     # 原始图像（已resize）
                'keypoints0': kpts_augmented_tensor,  # 增强图像上的关键点
                'keypoints1': kpts_resized_tensor  # 原始图像上的关键点（ground truth）
            }

#   batch = {
#       'image0': Tensor,    # shape: [B, 832, 832]
#       'image1': Tensor,    # shape: [B, 832, 832]
#       'keypoints0': List[Tensor],  # 长度为 B 的列表，每个元素形状 [N_i, 2]
#       'keypoints1': List[Tensor],  # 长度为 B 的列表，每个元素形状 [N_i, 2]
#   }