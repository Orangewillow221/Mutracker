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
    均匀弯曲变换：将直线变为均匀的弧线
    基于二次函数或正弦函数实现
    """
    def __init__(self, 
                 bend_factor=0.3,  # 弯曲程度，正值向上/向左弯曲，负值向下/向右弯曲
                 direction='horizontal',  # 'horizontal'或'vertical'，弯曲方向
                 wave_type='quadratic',  # 'quadratic'或'sine'，弯曲类型
                 always_apply=False,
                 p=0.5):
        super(UniformBend, self).__init__(always_apply=always_apply, p=p)
        self.bend_factor = bend_factor
        self.direction = direction
        self.wave_type = wave_type
        
    def get_params(self):
        # 每次调用变换时生成随机弯曲因子
        return {
            'bend_factor': random.uniform(-self.bend_factor, self.bend_factor),
        }
    
    def apply(self, img, **params):
        # 从params中获取bend_factor，如果没有则生成一个
        bend_factor = params.get('bend_factor', self.bend_factor)
        
        h, w = img.shape[:2]

        # 创建目标网格
        map_x = np.zeros((h, w), dtype=np.float32)
        map_y = np.zeros((h, w), dtype=np.float32)
        
        # 优化：使用向量化操作
        rows, cols = np.meshgrid(np.arange(h), np.arange(w), indexing='ij')
        
        # 归一化坐标到[-1, 1]
        y_norm = (rows / (h - 1)) * 2 - 1
        x_norm = (cols / (w - 1)) * 2 - 1
        
        if self.direction == 'horizontal':
            # 水平方向弯曲：x坐标随y变化
            if self.wave_type == 'quadratic':
                displacement = bend_factor * y_norm**2 * (w / 2)
            else:  # sine
                displacement = bend_factor * np.sin(np.pi * y_norm) * (w / 2)
            
            new_x = cols + displacement
            map_x = np.clip(new_x, 0, w-1).astype(np.float32)
            map_y = rows.astype(np.float32)
            
        else:  # vertical
            # 垂直方向弯曲：y坐标随x变化
            if self.wave_type == 'quadratic':
                displacement = bend_factor * x_norm**2 * (h / 2)
            else:  # sine
                displacement = bend_factor * np.sin(np.pi * x_norm) * (h / 2)
            
            new_y = rows + displacement
            map_x = cols.astype(np.float32)
            map_y = np.clip(new_y, 0, h-1).astype(np.float32)
        
        # 应用弯曲变换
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
        # 直接调用apply方法
        return self.apply(mask, **params)
    
    def apply_to_keypoint(self, keypoint, **params):
        x, y, angle, scale = keypoint
        h = params['rows']
        w = params['cols']
        
        bend_factor = params.get('bend_factor', self.bend_factor)
        
        # 归一化坐标到[-1, 1]
        y_norm = (y / (h - 1)) * 2 - 1 if h > 1 else 0
        
        if self.direction == 'horizontal':
            # 水平方向弯曲：反向映射
            # 关键点(x,y)在目标图像中的位置，对应源图像中的(x + D(y), y)
            # 所以我们要找到：源图像中的(x_src, y)在目标图像中映射到何处
            # 实际上，我们需要解方程：x_dst = x_src - D(y)
            
            if self.wave_type == 'quadratic':
                displacement = bend_factor * y_norm**2 * (w / 2)
            else:  # sine
                displacement = bend_factor * np.sin(np.pi * y_norm) * (w / 2)
            
            # 注意：这里是反向映射！
            # 源关键点(x_src, y)在目标图像中的位置是(x_src - displacement, y)
            new_x = x - displacement  # 注意是减号！
            new_y = y
            
        else:  # vertical
            x_norm = (x / (w - 1)) * 2 - 1 if w > 1 else 0
            
            if self.wave_type == 'quadratic':
                displacement = bend_factor * x_norm**2 * (h / 2)
            else:  # sine
                displacement = bend_factor * np.sin(np.pi * x_norm) * (h / 2)
            
            new_x = x
            new_y = y - displacement  # 注意是减号！
        
        # 确保不越界
        new_x = max(0, min(w-1, new_x))
        new_y = max(0, min(h-1, new_y))
        
        return (new_x, new_y, angle, scale)
    
    def apply_to_keypoints(self, keypoints, **params):
        """
        处理关键点列表 - 自己实现，不依赖父类
        返回格式：numpy数组，形状为 (N, 4)，其中4代表(x, y, angle, scale)
        """
        transformed_keypoints = []
        
        for keypoint in keypoints:
            # 对每个关键点应用变换
            transformed_kp = self.apply_to_keypoint(keypoint, **params)
            transformed_keypoints.append(transformed_kp)
        
        # 转换为numpy数组，形状为 (N, 4)
        return np.array(transformed_keypoints, dtype=np.float32)
    
    def get_transform_init_args_names(self):
        return ('bend_factor', 'direction', 'wave_type')
    
def draw_object_outline(image, mask, outline_color=(0, 0, 0), outline_thickness=2):
    """
    根据掩码在图像上绘制物体轮廓
    
    参数:
        image: 输入图像 (H, W, 3) RGB格式
        mask: 掩码图像 (H, W) 二值图像，0和255
        outline_color: 轮廓颜色，RGB格式，默认红色(255, 0, 0)
        outline_thickness: 轮廓线宽度，默认2像素
    
    返回:
        outlined_image: 绘制了轮廓的图像
    """
    if image is None or mask is None:
        return image
    
    # 确保图像是3通道的
    if len(image.shape) == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    
    # 确保掩码是二值图像
    if mask.max() > 1:
        _, binary_mask = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
    else:
        binary_mask = (mask * 255).astype(np.uint8)
    
    # 查找轮廓
    contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # 绘制轮廓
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
    加载图片和对应的掩码
    """
    # 加载图片
    if img_path.lower().endswith('.png'):
        img = cv2.imread(img_path, cv2.IMREAD_UNCHANGED)
        if img is None:
            raise ValueError(f"无法加载图片: {img_path}")
        
        # 处理PNG的透明度通道
        if img.shape[2] == 4:
            # 分离RGB和Alpha通道
            bgr = img[:, :, :3]
            alpha = img[:, :, 3]
            # 将透明部分转换为白色背景
            img = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB) if to_rgb else bgr
            # 创建白色背景，并将图像与Alpha混合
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
            raise ValueError(f"无法加载图片: {img_path}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB) if to_rgb else img
    
    # 加载掩码
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise ValueError(f"无法加载掩码: {mask_path}")
    
    # 确保掩码是二值的（0和255）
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
    从二值掩码中随机采样关键点。

    参数:
        mask: 二维 numpy 数组，值应为 0 或 255。
        num_points: 要采样的关键点数量。
        min_points: 最小关键点数量，如果不够则重复采样
        spread: 若为 True，在前景足够时用「最远点贪心」采样，使点集在几何上更分散
            （近似最大化最小两两间距，适合少量点如 12 个）。
        spread_max_pool: spread=True 时，前景点超过此数则先随机子采样再跑最远点，控耗时。
        sampling: 若设置则优先于 spread：'random' | 'spread' | 'uniform'（mask 包围盒上网格分层均匀）。
        uniform_seed: sampling='uniform' 时使用的随机种子（每格内选一个前景点）。

    返回:
        keypoints: 一个列表，每个元素是一个 (x, y, 0, 1) 元组，表示点的坐标。
                   Albumentations 期望格式：(x, y, angle, scale)
    """
    mode = (sampling or '').lower().strip() if sampling else ''
    if not mode:
        mode = 'spread' if spread else 'random'

    # 找到掩码中所有前景点（值为255）的坐标
    y_coords, x_coords = np.where(mask == 255)

    if len(x_coords) == 0:
        # 如果掩码为空，返回空列表
        return []

    # 如果点数不够，重复采样
    if len(x_coords) < num_points:
        # 如果连最小点数都不够，就返回所有点
        if len(x_coords) < min_points:
            indices = list(range(len(x_coords)))
            # 重复直到达到最小点数
            while len(indices) < min_points:
                indices.append(random.randint(0, len(x_coords) - 1))
        else:
            # 重复采样直到达到目标点数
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
        # 随机选择不重复的点
        indices = np.random.choice(len(x_coords), num_points, replace=False).tolist()

    # 生成关键点列表，格式为 (x, y, angle, scale)
    # Albumentations 期望关键点有4个值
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
    创建支持关键点同步变换的数据增强管道。
    
    参数:
        aug_config: 增强配置字典
        apply_to_mask: 是否将增强应用于掩码
    
    返回:
        pipeline: Albumentations增强管道
    """
    if aug_config is None:
        aug_config = {
            'rotate_limit': 360,  # 旋转角度限制
            'scale_limit': 0,   # 缩放限制
            'shear_limit': 0,    # 剪切限制
            'shift_limit': 0,   # 平移限制
            'brightness_contrast': False,  # 是否调整亮度和对比度
            'grid_distortion': False,  # 是否启用网格扭曲
            'grid_distortion_steps': 5,  # 网格扭曲步数
            'grid_distortion_limit': 0.3,  # 网格扭曲限制
            'color_jitter': True,  # 是否启用颜色抖动
            'color_jitter_brightness': 0.2,  # 亮度抖动范围
            'color_jitter_contrast': 0.2,    # 对比度抖动范围
            'color_jitter_saturation': 0.3,  # 饱和度抖动范围
            'color_jitter_hue': 0.1,         # 色调抖动范围
            'radial_distortion': True,  # 是否启用径向畸变
            'radial_distortion_p': 0.5,  # 径向畸变应用概率
            'radial_distortion_k1': 0.5,  # 径向畸变参数k1
            'radial_distortion_k2': 0.25,  # 径向畸变参数k2
            'uniform_bend': True,
            'bend_factor': 0.3,  # 中等弯曲程度
            'bend_direction': 'horizontal',  # 水平方向弯曲
            'bend_type': 'quadratic',  # 使用二次函数弯曲
        }
    
    transforms = []
    
    # 几何变换（会影响关键点）
    if aug_config.get('rotate_limit', 0) > 0:
        transforms.append(A.Rotate(limit=aug_config['rotate_limit'], p=1.0))
    
    if aug_config.get('scale_limit', 0) > 0:
        transforms.append(A.RandomScale(scale_limit=aug_config['scale_limit'], p=0.7))

    # 添加网格扭曲
    if aug_config.get('grid_distortion', False):
        num_steps = aug_config.get('grid_distortion_steps', 5)
        distort_limit = aug_config.get('grid_distortion_limit', 0.3)
        transforms.append(A.GridDistortion(
            num_steps=num_steps,
            distort_limit=distort_limit,
            p=0.4
        ))
    
    # 径向畸变变换（使用 Albumentations 内置的 OpticalDistortion）
    if aug_config.get('radial_distortion', False):
        transforms.append(A.OpticalDistortion(
            distort_limit=aug_config.get('radial_distortion_k1', 0.5),
            shift_limit=aug_config.get('radial_distortion_k2', 0.25),
            interpolation=cv2.INTER_LINEAR,
            border_mode=cv2.BORDER_REPLICATE,
            p=aug_config.get('radial_distortion_p', 1.0)
        ))

    # 外观变换（仅应用于图像，不影响关键点）
    if aug_config.get('brightness_contrast', False):
        transforms.append(A.RandomBrightnessContrast(
            brightness_limit=0.2,
            contrast_limit=0.2,
            p=0.5
        ))
    
    # 添加颜色抖动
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
    
    # 添加CutOut增强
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
    
    # 关键：使用 KeypointParams 指定关键点格式
    keypoint_params = A.KeypointParams(
        format='xyas',  # x, y, angle, scale
        remove_invisible=False,  # 不移除不可见的关键点
        angle_in_degrees=True,  # 角度使用度数
    )
    
    # 根据是否应用到掩码来创建管道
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
    对物体、掩码和关键点应用增强。
    
    参数:
        img: 物体图像 (H, W, 3)
        mask: 物体掩码 (H, W) 或 (H, W, 1)
        keypoints: 关键点列表，格式 [(x1, y1, angle1, scale1), ...]
        pipeline: 增强管道
    
    返回:
        aug_img: 增强后的图像
        aug_mask: 增强后的掩码
        aug_keypoints: 增强后的关键点列表（仅包含x, y坐标）
    """
    # 确保掩码是3维的（如果需要）
    if 'mask' in pipeline.additional_targets and len(mask.shape) == 2:
        mask_input = mask[:, :, np.newaxis]
    else:
        mask_input = mask
    
    # 准备数据字典
    data_to_transform = {'image': img}
    
    # 如果管道支持掩码，添加掩码
    if 'mask' in pipeline.additional_targets:
        data_to_transform['mask'] = mask_input
    
    # 添加关键点（Albumentations 期望关键点是列表）
    data_to_transform['keypoints'] = keypoints
    
    # 应用增强
    augmented = pipeline(**data_to_transform)

    
    # 提取结果
    aug_img = augmented['image']
    aug_keypoints_full = augmented['keypoints']  # 包含x, y, angle, scale
    
    # 提取掩码（如果存在）
    if 'mask' in pipeline.additional_targets:
        aug_mask = augmented['mask']
        if len(aug_mask.shape) == 3 and aug_mask.shape[2] == 1:
            aug_mask = aug_mask[:, :, 0]
        # 重新二值化掩码
        _, aug_mask = cv2.threshold(aug_mask, 127, 255, cv2.THRESH_BINARY)
    else:
        aug_mask = mask
    
    # 只返回x, y坐标，去掉angle和scale
    aug_keypoints = [(kp[0], kp[1]) for kp in aug_keypoints_full]
    
    return aug_img, aug_mask, aug_keypoints

def resize_image_and_keypoints(image, keypoints, target_size):
    """
    调整图像大小并相应调整关键点坐标
    
    参数:
        image: 输入图像 (H, W, C)
        keypoints: 关键点列表 [(x, y), ...]
        target_size: 目标尺寸 (height, width)
    
    返回:
        resized_image: 调整大小后的图像
        resized_keypoints: 调整后的关键点
    """
    if image is None:
        return None, keypoints
    
    # 获取原始尺寸
    original_h, original_w = image.shape[:2]
    target_h, target_w = target_size
    
    # 计算缩放因子
    scale_x = target_w / original_w
    scale_y = target_h / original_h
    
    # 调整图像大小
    resized_image = cv2.resize(image, (target_w, target_h))
    
    # 调整关键点坐标
    resized_keypoints = [(x * scale_x, y * scale_y) for x, y in keypoints]
    
    return resized_image, resized_keypoints

class AugmentedObjectDataset(Dataset):
    """
    从原始物体和掩码动态生成增强数据的数据集
    
    这个数据集会：
    1. 加载原始物体图像和掩码
    2. 对每个物体生成两种不同的增强版本
    3. 从掩码中采样关键点并追踪变换
    4. 返回两个增强版本的图像和关键点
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
        初始化数据集
        
        参数:
            obj_mask_dir: 包含物体图片和掩码的目录
            target_size: 目标图像大小 (height, width)
            num_keypoints: 每个物体采样的关键点数量
            aug_config: 增强配置字典
            min_keypoints: 最小关键点数量
            use_background: 是否使用背景（将物体粘贴到背景上）
            background_dir: 背景图片目录
            background_scale: 背景相对于目标尺寸的缩放因子
            num_views: 每个样本生成的增强视图数（2 或 3）。
                2 -> pair 模式（image0/image1 + keypoints0/keypoints1）
                3 -> triplet 模式（额外返回 image2/keypoints2）
            subsample_size: 若设为整数 N 且有效帧数 > N，则无放回随机抽 N 帧训练（可复现）。
            subsample_seed: 与 subsample_size 配合使用的随机种子。
            fixed_base_aug: 若 True，几何增广后把 mask 指定一端（须根）对齐到背景上的固定画布点。
            fixed_base_end: 对齐哪一端（bottom/top/left/right）。
            fixed_base_anchor_*: 画布锚点（相对背景宽高的比例）及抖动。
        """
        super().__init__()
        assert num_views in (2, 3), f"num_views must be 2 or 3, got {num_views}"
        self.outline_object = True
        # 描边宽度：与推理/遮挡检测共用 project.yaml 的 inference.edge_width，
        # 由 train/prepare 阶段注入 ELOFTR_EDGE_WIDTH（0 = 不描边）。默认 1 px，832 空间。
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
                f"[centroid_dot] 训练增广启用：画在虫 mask 质心，半径={self.centroid_dot_radius}px marker={self.centroid_dot_marker} "
                f"(颜色：RGB→BGR红，GRAY→255白)"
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
        
        # 创建增强管道
        self.aug_config = aug_config or {}
        self.aug_pipeline = create_augmentation_pipeline(self.aug_config, apply_to_mask=True)
        if self.fixed_base_aug:
            logging.info(
                f"[fixed_base] 启用须根对齐粘贴: end={self.fixed_base_end} "
                f"anchor=({self.fixed_base_anchor_x:.3f},{self.fixed_base_anchor_y:.3f}) "
                f"jitter={self.fixed_base_anchor_jitter:.3f}"
            )
        
        # 查找所有物体图片
        self.obj_files = self._find_object_files()
        n_before = len(self.obj_files)
        self.all_obj_files = list(self.obj_files)  # 全量列表，供 per-epoch 重采样
        self._subsample_size = subsample_size
        self._subsample_seed = subsample_seed
        self._subsample_per_epoch = bool(subsample_per_epoch)
        if subsample_size is not None and subsample_size > 0 and n_before > subsample_size:
            if self._subsample_per_epoch:
                # per-epoch 模式：首次也随机采样，之后每 epoch 由 resample() 刷新
                self.resample()
                logging.info(
                    f"训练集 per-epoch 子采样: 每 epoch 随机抽 {subsample_size} / {n_before} 帧"
                )
            else:
                rng = random.Random(int(subsample_seed))
                self.obj_files = rng.sample(self.obj_files, subsample_size)
                logging.info(
                    f"训练集随机子采样: 保留 {subsample_size} / {n_before} 帧 (seed={subsample_seed})"
                )
        
        # 如果需要背景，加载背景图片
        self.backgrounds = []
        self._bg_cache = []  # 预加载的背景图（RGB），避免每次 __getitem__ 磁盘 IO（对齐 mouse_fast）
        if self.use_background and self.background_dir and self.background_dir.exists():
            background_patterns = ['*.jpg', '*.jpeg', '*.png']
            for pattern in background_patterns:
                self.backgrounds.extend(list(self.background_dir.glob(pattern)))
            for bg_file in self.backgrounds:
                bg = cv2.imread(str(bg_file))
                if bg is not None:
                    self._bg_cache.append(cv2.cvtColor(bg, cv2.COLOR_BGR2RGB))

        logging.info(f"加载了 {len(self.obj_files)} 个物体文件")
        if self.use_background:
            logging.info(
                f"加载了 {len(self.backgrounds)} 个背景图片，预加载 {len(self._bg_cache)} 个到内存缓存"
            )

    
    def _find_object_files(self):
        """查找物体图片文件（支持根目录或 crop/ 子目录；支持纯数字或 frame_000123 命名）"""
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
        """查找对应的掩码文件（优先在 mask/ 子目录查找）"""
        base_name = obj_file.stem
        search_dir = self.mask_dir if self.mask_dir is not None else self.obj_mask_dir
        # 常见命名：<stem>_mask.(png/jpg/jpeg) 或 包含 mask 的变体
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
        # 宽松匹配
        any_mask = list(search_dir.glob(f"*{base_name}*mask*"))
        if any_mask:
            return any_mask[0]
        raise FileNotFoundError(f"未找到物体 {obj_file} 对应的掩码文件（在 {search_dir}）")
    
    def _get_background(self, size=None):
        """获取背景图像（从内存缓存读取，避免磁盘 IO）"""
        if not self.use_background or not self._bg_cache:
            # 创建纯色背景
            if size is None:
                size = (int(self.target_size[0] * self.background_scale),
                        int(self.target_size[1] * self.background_scale))
            bg = np.ones((size[0], size[1], 3), dtype=np.uint8) * 255
            return bg

        bg = random.choice(self._bg_cache)
        if size is not None:
            bg = cv2.resize(bg, (size[1], size[0]))
        # 返回副本，避免增广修改缓存中的原始图
        return bg.copy()
    
    def _paste_object_on_background(self, obj_img, obj_mask, background, position='random', margin=0):
        """
        将物体粘贴到背景上
        
        参数:
            obj_img: 物体图像 (RGB)
            obj_mask: 物体掩码 (二值，0和255)
            background: 背景图像
            position: 放置位置 ('random', 'center', 或 (x, y) 坐标)
            margin: 物体与背景边缘的最小固定距离（像素）
        
        返回:
            result: 合成图像
            bbox: 边界框 (x1, y1, x2, y2)
            scale_factor: 缩放因子 (如果物体被缩放)
        """
        bg_h, bg_w = background.shape[:2]
        obj_h, obj_w = obj_img.shape[:2]
        
        # 确保 margin 非负且合理（不能超过背景尺寸的一半）
        margin = max(0, int(margin))
        max_margin = min(bg_w, bg_h) // 2
        margin = min(margin, max_margin)
        
        # 计算物体可放置的有效区域（考虑边距）
        # 有效区域的左上角坐标至少为 (margin, margin)
        # 有效区域的右下角坐标至多为 (bg_w - obj_w - margin, bg_h - obj_h - margin)
        min_x = margin
        min_y = margin
        max_x = bg_w - obj_w - margin
        max_y = bg_h - obj_h - margin
        
        # 确定放置位置
        if position == 'random':
            # 检查物体是否能在满足边距要求的情况下放入背景
            if max_x < min_x or max_y < min_y:
                # 如果物体太大（包含边距），需要先缩放
                # 缩放因子需确保：obj_w * scale + 2*margin <= bg_w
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
                
                # 重新计算缩放后的有效区域
                max_x = bg_w - obj_w - margin
                max_y = bg_h - obj_h - margin
                # 此时 max_x >= min_x 和 max_y >= min_y 应成立
            else:
                scale_factor = 1.0
            # 在有效区域内随机选择位置
            pos_x = random.randint(min_x, max(max_x, min_x))
            pos_y = random.randint(min_y, max(max_y, min_y))
            
        elif position == 'center':
            # 居中放置，并确保边距
            # 如果物体太大无法居中放置并满足边距，则使用缩放
            required_width_for_margin = obj_w + 2 * margin
            required_height_for_margin = obj_h + 2 * margin
            
            if required_width_for_margin > bg_w or required_height_for_margin > bg_h:
                # 需要缩放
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
            
            # 计算居中位置
            pos_x = (bg_w - obj_w) // 2
            pos_y = (bg_h - obj_h) // 2
            
            # 调整位置以确保满足边距要求
            pos_x = max(margin, min(pos_x, bg_w - obj_w - margin))
            pos_y = max(margin, min(pos_y, bg_h - obj_h - margin))
        else:
            # position是(x, y)坐标
            pos_x, pos_y = position
            scale_factor = 1.0
            # 强制确保用户指定的位置满足边距要求
            pos_x = max(margin, min(pos_x, bg_w - obj_w - margin))
            pos_y = max(margin, min(pos_y, bg_h - obj_h - margin))
        
        # 最终的安全性检查（应该总是满足的）
        pos_x = max(0, min(pos_x, bg_w - obj_w))
        pos_y = max(0, min(pos_y, bg_h - obj_h))
        
        # 创建背景的副本
        result = background.copy()
        
        # 获取背景中要粘贴的区域
        roi = result[pos_y:pos_y+obj_h, pos_x:pos_x+obj_w]
        
        # 确保obj_mask是3通道
        if len(obj_mask.shape) == 2:
            obj_mask_3ch = np.stack([obj_mask, obj_mask, obj_mask], axis=2)
        else:
            obj_mask_3ch = obj_mask
        
        # 确保掩码与ROI形状一致
        if obj_mask_3ch.shape != roi.shape:
            obj_mask_3ch = cv2.resize(obj_mask_3ch, (roi.shape[1], roi.shape[0]))
            _, obj_mask_3ch = cv2.threshold(obj_mask_3ch[:, :, 0], 127, 255, cv2.THRESH_BINARY)
            obj_mask_3ch = np.stack([obj_mask_3ch, obj_mask_3ch, obj_mask_3ch], axis=2)
        
        # 将掩码归一化为0-1范围
        mask_normalized = obj_mask_3ch.astype(float) / 255.0
        
        # 使用掩码混合物体和背景
        blended_roi = (obj_img * mask_normalized + roi * (1 - mask_normalized)).astype(np.uint8)
        
        # 将混合后的区域放回背景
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
        调整关键点坐标以适应背景图像
        
        参数:
            keypoints: 在物体图像上的关键点列表 [(x, y), ...]
            bbox: 物体在背景上的边界框 (x1, y1, x2, y2)
            scale_factor: 物体的缩放因子
        
        返回:
            在背景图像上的关键点列表
        """
        x1, y1, x2, y2 = bbox
        adjusted_keypoints = []
        
        for x, y in keypoints:
            # 应用缩放（如果物体被缩放了）
            x_scaled = x * scale_factor
            y_scaled = y * scale_factor
            
            # 加上偏移量
            x_final = x1 + x_scaled
            y_final = y1 + y_scaled
            
            adjusted_keypoints.append((float(x_final), float(y_final)))
        
        return adjusted_keypoints
    
    def _filter_keypoints(self, keypoints, image_shape):
        """
        过滤超出图像边界的关键点
        
        参数:
            keypoints: 关键点列表 [(x, y), ...]
            image_shape: 图像形状 (height, width)
        
        返回:
            过滤后的关键点列表和有效掩码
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
        """per-epoch 重采样：从全量 obj_files 中无放回随机抽 subsample_size 个。"""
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
        生成 num_views 个增强样本，关键点一一对应。
        
        返回:
            num_views == 2 时:
                image0/image1 [1,H,W]，keypoints0/keypoints1 [N,2]
            num_views == 3 时:
                额外多出 image2 [1,H,W]，keypoints2 [N,2]
        """
        # 加载原始物体和掩码
        obj_file = self.obj_files[idx]
        mask_file = self._find_mask_file(obj_file)
        
        # 加载图像和掩码（返回RGB图像）
        obj_img, mask = load_image_and_mask(str(obj_file), str(mask_file), to_rgb=True)

        # 从原始掩码中采样关键点（使用Albumentations期望的格式）
        original_keypoints = sample_keypoints_from_mask(
            mask, 
            num_points=self.num_keypoints,
            min_points=self.min_keypoints
        )
        
        if len(original_keypoints) < self.min_keypoints:
            # 如果关键点太少，使用一些固定位置
            h, w = mask.shape
            original_keypoints = [(w//4, h//4, 0.0, 1.0), 
                                  (w//2, h//4, 0.0, 1.0), 
                                  (3*w//4, h//4, 0.0, 1.0),
                                  (w//4, h//2, 0.0, 1.0), 
                                  (w//2, h//2, 0.0, 1.0), 
                                  (3*w//4, h//2, 0.0, 1.0)]
            original_keypoints = original_keypoints[:self.min_keypoints]
        
        # ---- 1. 为每个视图分别做增强 + 粘贴到背景 + resize ----
        # 背景使用原生相机分辨率（与原帧同尺寸）：native crop 直接 paste 到该画布，
        # 最后连同背景一起 resize 到 target_size。这样虫在最终画布上的占比与原帧一致，
        # 且 resize 插值作用于虫+背景整体，与推理（整帧 resize）的成像特征相同。
        background = None
        if self.use_background:
            background = self._get_background(None)
        
        final_imgs_gray = []          # 长度 = num_views
        final_keypoints_list = []     # 长度 = num_views, 每项是 list[(x, y), ...]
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
            # 在 resize 之后的最终画布上、RGB2GRAY 之前画点：质心取自与虫走同一
            # paste+resize 管线的 obj mask，保证点贴着虫且半径与推理（832 图上画点）
            # 完全一致。黑点经 RGB2GRAY 后签名 = 0。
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
        
        # ---- 2. 只保留所有视图都在图内的关键点 ----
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
        
        # ---- 3. 不足时用图像中心一组备用关键点补齐 ----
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
        
        # 仍然不足，则随机重复
        if len(valid_per_view[0]) < self.min_keypoints:
            needed = self.min_keypoints - len(valid_per_view[0])
            for _ in range(needed):
                ri = random.randint(0, len(valid_per_view[0]) - 1)
                for v in range(self.num_views):
                    valid_per_view[v].append(valid_per_view[v][ri])
        
        # 限制最大关键点数量
        if len(valid_per_view[0]) > self.num_keypoints:
            for v in range(self.num_views):
                valid_per_view[v] = valid_per_view[v][:self.num_keypoints]
        
        # ---- 4. 转 tensor 并组装返回 ----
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
    自定义批处理函数，处理不同数量的关键点
    
    参数:
        batch: 批次数据列表
    
    返回:
        整理后的批次数据
    """
    if not batch:
        return {}
    
    # 处理图像数据
    image0 = torch.stack([item['image0'] for item in batch])
    image1 = torch.stack([item['image1'] for item in batch])
    
    # 关键点数据保持为列表（因为每个样本的关键点数量可能不同）
    keypoints0 = [item['keypoints0'] for item in batch]
    keypoints1 = [item['keypoints1'] for item in batch]
    
    # 其他元数据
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
    """测试数据集"""
    # 配置日志
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    
    # 定义增强配置
    aug_config = {
        'rotate_limit': 360,  # 旋转角度限制
        'scale_limit': 0.3,   # 缩放限制
        'shear_limit': 15,    # 剪切限制
        'elastic_alpha': 50,  # 弹性变形参数
        'shift_limit': 0.2,   # 平移限制
        'brightness_contrast': False,  # 是否调整亮度和对比度
        'blur_limit': 3,      # 模糊限制
        'grid_distortion': True,  # 是否启用网格扭曲
        'grid_distortion_steps': 5,  # 网格扭曲步数
        'grid_distortion_limit': 0.3,  # 网格扭曲限制
        'color_jitter': True,  # 是否启用颜色抖动
        'color_jitter_brightness': 0.2,  # 亮度抖动范围
        'color_jitter_contrast': 0.2,    # 对比度抖动范围
        'color_jitter_saturation': 0.3,  # 饱和度抖动范围
        'color_jitter_hue': 0.1,         # 色调抖动范围
        'noise_limit': 0.05,  # 噪声限制
        'cutout': True,       # 使用CutOut增强
        'cutout_max_holes': 8,  # CutOut最大孔洞数
    }
    
    # 创建数据集
    dataset = AugmentedObjectDataset(
        obj_mask_dir='data/ourdataset/material',  # 修改为你的数据目录
        target_size=(832, 832),  # 目标尺寸
        num_keypoints=10,        # 每个物体采样10个关键点
        aug_config=aug_config,   # 增强配置
        min_keypoints=6,         # 最小关键点数量
        use_background=True,    # 是否使用背景（将物体粘贴到背景上）
        background_scale=1.5    # 背景缩放因子
    )
    
    print(f"数据集大小: {len(dataset)}")
    
    # 创建数据加载器
    dataloader = DataLoader(
        dataset,
        batch_size=4,
        shuffle=True,
        num_workers=2,
        collate_fn=collate_fn,
        pin_memory=True
    )
    
    # 测试数据加载器
    for i, batch in enumerate(dataloader):
        print(f"\n批次 {i}:")
        print(f"  image0 形状: {batch['image0'].shape}")
        print(f"  image1 形状: {batch['image1'].shape}")
        print(f"  keypoints0 数量: {[len(k) for k in batch['keypoints0']]}")
        print(f"  keypoints1 数量: {[len(k) for k in batch['keypoints1']]}")
        
        if i >= 2:  # 只查看前3个批次
            break
    
    print("\n测试完成!")

if __name__ == "__main__":
    main()