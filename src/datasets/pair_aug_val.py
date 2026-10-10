"""Offline-generated pair validation dataset.

The dataset is produced by `scripts/generate_val_set.py`, which runs the same
augmentation pipeline as training (see `AugmentedObjectDataset`) on a held-out
folder of objects/masks/backgrounds.  Each pre-generated sample stores two
augmented gray images and the keypoint correspondences between them, so the
augmentation itself is the "ground truth" used to score val_loss.

Layout written by the generator (one folder per pair)::

    <data_dir>/
        000000/
            img0.png            # uint8 grayscale, target_size
            img1.png
            keypoints.txt       # one line per kp:  "x0 y0 x1 y1"
        000001/
            ...
"""

from pathlib import Path
import logging

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


class PairAugValDataset(Dataset):
    """Loads pre-generated (image0, image1, keypoints0<->keypoints1) pairs."""

    def __init__(self, data_dir: str, target_size=(832, 832)):
        self.data_dir = Path(data_dir)
        self.target_size = target_size  # (H, W)

        # Each pair is stored in its own subdirectory
        self.pair_dirs = []
        if self.data_dir.exists():
            for p in sorted(self.data_dir.iterdir()):
                if not p.is_dir():
                    continue
                if (p / 'img0.png').exists() and (p / 'img1.png').exists() \
                        and (p / 'keypoints.txt').exists():
                    self.pair_dirs.append(p)
        logging.info(f'[PairAugValDataset] {len(self.pair_dirs)} pairs from {self.data_dir}')

    def __len__(self):
        return len(self.pair_dirs)

    def _load_kpts(self, kpt_file: Path):
        kpts = []
        with open(kpt_file, 'r') as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith('#'):
                    continue
                parts = line.split()
                if len(parts) < 4:
                    continue
                x0, y0, x1, y1 = (float(parts[0]), float(parts[1]),
                                  float(parts[2]), float(parts[3]))
                kpts.append([x0, y0, x1, y1])
        if len(kpts) == 0:
            return np.zeros((0, 4), dtype=np.float32)
        return np.asarray(kpts, dtype=np.float32)

    def __getitem__(self, idx):
        pair_dir = self.pair_dirs[idx]
        img0 = cv2.imread(str(pair_dir / 'img0.png'), cv2.IMREAD_GRAYSCALE)
        img1 = cv2.imread(str(pair_dir / 'img1.png'), cv2.IMREAD_GRAYSCALE)

        h_t, w_t = self.target_size
        # Defensive resize (generator already writes target_size, but protect users)
        if img0.shape != (h_t, w_t):
            sx = w_t / img0.shape[1]
            sy = h_t / img0.shape[0]
            img0 = cv2.resize(img0, (w_t, h_t))
        else:
            sx, sy = 1.0, 1.0
        if img1.shape != (h_t, w_t):
            sx1 = w_t / img1.shape[1]
            sy1 = h_t / img1.shape[0]
            img1 = cv2.resize(img1, (w_t, h_t))
        else:
            sx1, sy1 = 1.0, 1.0

        kpts = self._load_kpts(pair_dir / 'keypoints.txt')
        kpts0 = kpts[:, :2].copy()
        kpts1 = kpts[:, 2:].copy()
        # Apply per-image scaling if a defensive resize happened
        if (sx, sy) != (1.0, 1.0):
            kpts0[:, 0] *= sx
            kpts0[:, 1] *= sy
        if (sx1, sy1) != (1.0, 1.0):
            kpts1[:, 0] *= sx1
            kpts1[:, 1] *= sy1

        return {
            'image0': torch.from_numpy(img0).unsqueeze(0).float() / 255.0,
            'image1': torch.from_numpy(img1).unsqueeze(0).float() / 255.0,
            'keypoints0': torch.from_numpy(kpts0).float(),
            'keypoints1': torch.from_numpy(kpts1).float(),
            'pair_id': pair_dir.name,
        }
