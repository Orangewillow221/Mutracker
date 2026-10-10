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


def _sparse_to_stem(sparse_i: int, id_mode: str) -> int:
    if id_mode == "raw_step50":
        return 1 + (sparse_i - 1) * 50
    return sparse_i


def _resize_image_keypoints(img_gray, kpts, target_size):
    original_size = (img_gray.shape[1], img_gray.shape[0])
    scale_x = target_size[0] / original_size[0]
    scale_y = target_size[1] / original_size[1]
    if max(scale_x, scale_y) < 1.0:
        interp = cv2.INTER_AREA
    elif min(scale_x, scale_y) > 1.0:
        interp = cv2.INTER_CUBIC
    else:
        interp = cv2.INTER_LINEAR
    img_resized = cv2.resize(img_gray, target_size, interpolation=interp)
    kpts_resized = kpts.copy()
    kpts_resized[:, 0] *= scale_x
    kpts_resized[:, 1] *= scale_y
    return img_resized, kpts_resized, original_size


class TestAnchorDataset(Dataset):
    """仅用 DLC 测试帧：指定帧作 anchor (img0)，各 test 帧作 img1。"""

    def __init__(
        self,
        data_dir: str,
        test_sparse_indices: List[int],
        id_mode: str = "sparse_index",
        target_size=(832, 832),
        train_style: bool = False,
        train_data_root=None,
        mask_dir=None,
        mask_pad: int = 18,
        anchor_sparse: int = None,
    ):
        self.data_dir = Path(data_dir)
        self.target_size = target_size
        self.id_mode = id_mode
        self.train_style = train_style
        self.train_data_root = Path(train_data_root) if train_data_root else None
        self.mask_dir = Path(mask_dir) if mask_dir else None
        self.mask_pad = mask_pad
        if self.train_style and self.mask_dir is None:
            raise ValueError("train_style=True requires mask_dir (SAM3 mask_full folder)")
        self.test_sparse_indices = sorted(test_sparse_indices)
        if not self.test_sparse_indices:
            raise ValueError("test_sparse_indices is empty")
        if anchor_sparse is None:
            self.anchor_sparse = self.test_sparse_indices[0]
        else:
            self.anchor_sparse = int(anchor_sparse)
            if self.anchor_sparse not in self.test_sparse_indices:
                raise ValueError(
                    f"anchor_sparse={self.anchor_sparse} not in test indices "
                    f"{self.test_sparse_indices[:5]}..."
                )

        self.anchor_sample = self._load_sparse(self.anchor_sparse)
        for si in self.test_sparse_indices:
            self._load_sparse(si)

    def _load_sparse(self, sparse_i: int) -> Tuple[Path, Path]:
        stem = _sparse_to_stem(sparse_i, self.id_mode)
        img_file = self.data_dir / f"{stem:06d}.jpg"
        kpt_file = self.data_dir / f"{stem:06d}_keypoints.txt"
        if not (img_file.is_file() and kpt_file.is_file()):
            raise FileNotFoundError(f"Missing test frame sparse={sparse_i}: {img_file}")
        kpts = load_keypoints(kpt_file)
        if len(kpts) < 1:
            raise ValueError(f"No keypoints in {kpt_file}")
        return img_file, kpt_file

    def __len__(self):
        return len(self.test_sparse_indices)

    def __getitem__(self, idx):
        target_sparse = self.test_sparse_indices[idx]
        anchor_img, anchor_kpt = self.anchor_sample
        target_img, target_kpt = self._load_sparse(target_sparse)

        img0_original = cv2.imread(str(anchor_img), cv2.IMREAD_GRAYSCALE)
        img1_original = cv2.imread(str(target_img), cv2.IMREAD_GRAYSCALE)
        kpts0_original = load_keypoints(anchor_kpt)
        kpts1_original = load_keypoints(target_kpt)

        if self.train_style:
            from src.datasets.train_style_render import render_train_style_frame

            stem0 = _sparse_to_stem(self.anchor_sparse, self.id_mode)
            stem1 = _sparse_to_stem(target_sparse, self.id_mode)
            img0_resized, kpts0_resized, original_size0 = render_train_style_frame(
                img0_original,
                kpts0_original,
                self.mask_dir,
                stem0,
                target_size=self.target_size,
            )
            img1_resized, kpts1_resized, original_size1 = render_train_style_frame(
                img1_original,
                kpts1_original,
                self.mask_dir,
                stem1,
                target_size=self.target_size,
            )
            kpts0_original = kpts0_resized
            kpts1_original = kpts1_resized
        else:
            img0_resized, kpts0_resized, original_size0 = _resize_image_keypoints(
                img0_original, kpts0_original, self.target_size
            )
            img1_resized, kpts1_resized, original_size1 = _resize_image_keypoints(
                img1_original, kpts1_original, self.target_size
            )

        return {
            "image0": torch.from_numpy(img0_resized).unsqueeze(0).float() / 255.0,
            "image1": torch.from_numpy(img1_resized).unsqueeze(0).float() / 255.0,
            "keypoints0": torch.from_numpy(kpts0_resized).float(),
            "keypoints1": torch.from_numpy(kpts1_resized).float(),
            "keypoints0_native": torch.from_numpy(kpts0_original).float(),
            "keypoints1_native": torch.from_numpy(kpts1_original).float(),
            "original_size0": original_size0,
            "original_size1": original_size1,
            "anchor_sparse": self.anchor_sparse,
            "target_sparse": target_sparse,
            "target_image": target_img.name,
        }


class TestDataset(Dataset):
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
                    if len(kpts) >= 1:
                        self.valid_samples.append((img_file, kpt_file))
                except:
                    continue

        logging.info(f"Loaded {len(self.valid_samples)} valid samples from {data_dir}")
        
        # 预加载第0帧的关键点坐标和图像尺寸
        if len(self.valid_samples) > 0:
            self.frame0_kpts = load_keypoints(self.valid_samples[0][1])
            # 加载第0帧图像以获取原始尺寸
            frame0_img = cv2.imread(str(self.valid_samples[0][0]), cv2.IMREAD_GRAYSCALE)
            if frame0_img is not None:
                self.frame0_original_size = (frame0_img.shape[1], frame0_img.shape[0])
            else:
                self.frame0_original_size = None
        else:
            self.frame0_kpts = None
            self.frame0_original_size = None

    def __len__(self):
        # 匹配模式：0-1, 2-3, 4-5, 6-7, ...
        # 每两帧匹配一次，产生250个匹配对（500帧 -> 250对）
        return len(self.valid_samples) // 2

    def __getitem__(self, idx):
        """动态生成增强样本对

        匹配模式：0-1, 2-3, 4-5, 6-7, ...
        - idx=0: 0-1匹配（第0帧与第1帧）
        - idx=1: 2-3匹配（第2帧与第3帧）
        - idx=2: 4-5匹配（第4帧与第5帧）
        - idx=3: 6-7匹配（第6帧与第7帧）
        - ...
        """
        # 每两帧匹配一次
        # frame0_idx = idx * 2, frame1_idx = idx * 2 + 1
        frame0_idx = idx * 2
        frame1_idx = idx * 2 + 1
        
        # 确保索引不越界
        if frame1_idx >= len(self.valid_samples):
            # 如果最后一对不完整，使用最后一帧与倒数第二帧匹配
            frame0_idx = len(self.valid_samples) - 2
            frame1_idx = len(self.valid_samples) - 1
        
        img0_file, kpt0_file = self.valid_samples[frame0_idx]
        img1_file, kpt1_file = self.valid_samples[frame1_idx]

        # 加载原始图片
        img0_original = cv2.imread(str(img0_file), cv2.IMREAD_GRAYSCALE)
        img1_original = cv2.imread(str(img1_file), cv2.IMREAD_GRAYSCALE)
        
        # keypoints0使用frame0_idx对应帧的关键点坐标
        kpts0_original = load_keypoints(kpt0_file)
        original_size0 = (img0_original.shape[1], img0_original.shape[0])
        
        # keypoints1使用frame1_idx对应帧的关键点坐标
        kpts1_original = load_keypoints(kpt1_file)
        original_size1 = (img1_original.shape[1], img1_original.shape[0])

        scale_x0 = self.target_size[0] / original_size0[0]
        scale_y0 = self.target_size[1] / original_size0[1]
        # 选择插值方式：纯下采样用 AREA，纯上采样用 CUBIC，混合用 LINEAR
        if max(scale_x0, scale_y0) < 1.0:
            interp0 = cv2.INTER_AREA
        elif min(scale_x0, scale_y0) > 1.0:
            interp0 = cv2.INTER_CUBIC
        else:
            interp0 = cv2.INTER_LINEAR
        # Resize到目标尺寸
        img0_resized = cv2.resize(img0_original, self.target_size, interpolation=interp0)
        kpts0_resized = kpts0_original.copy()
        kpts0_resized[:, 0] *= scale_x0
        kpts0_resized[:, 1] *= scale_y0

        scale_x1 = self.target_size[0] / original_size1[0]
        scale_y1 = self.target_size[1] / original_size1[1]
        if max(scale_x1, scale_y1) < 1.0:
            interp1 = cv2.INTER_AREA
        elif min(scale_x1, scale_y1) > 1.0:
            interp1 = cv2.INTER_CUBIC
        else:
            interp1 = cv2.INTER_LINEAR
        img1_resized = cv2.resize(img1_original, self.target_size, interpolation=interp1)
        kpts1_resized = kpts1_original.copy()
        kpts1_resized[:, 0] *= scale_x1
        kpts1_resized[:, 1] *= scale_y1

        # 转换为tensor (不要放到GPU，collate_fn会处理)
        img0_tensor = torch.from_numpy(img0_resized).unsqueeze(0).float() / 255.0
        img1_tensor = torch.from_numpy(img1_resized).unsqueeze(0).float() / 255.0
        kpts0_tensor = torch.from_numpy(kpts0_resized).float()
        kpts1_tensor = torch.from_numpy(kpts1_resized).float()

        return {
            'image0': img0_tensor,  # 增强后的图像
            'image1': img1_tensor,     # 原始图像（已resize）
            'keypoints0': kpts0_tensor,  # 增强图像上的关键点
            'keypoints1': kpts1_tensor,  # 原始图像上的关键点（ground truth）
            'keypoints0_native': torch.from_numpy(kpts0_original).float(),
            'keypoints1_native': torch.from_numpy(kpts1_original).float(),
            'original_size0': original_size0,  # (W, H) 原图 crop 尺寸
            'original_size1': original_size1,
        }