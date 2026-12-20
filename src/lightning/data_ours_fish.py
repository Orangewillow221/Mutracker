"""
Lightning DataModule for fish / multimouse training with fish-specific augmentation.

Val uses simulated pair set (PairAugValDataset) so ModelCheckpoint can monitor val_loss,
same protocol as single-mouse Eloftrnewcopy_valloss.
"""

from __future__ import annotations

import pytorch_lightning as pl
import torch
from loguru import logger
from torch import distributed as dist
from torch.utils.data import DataLoader, DistributedSampler

from src.datasets.background_fish_aug import AugmentedFishObjectDataset, get_fish_aug_config
from src.datasets.pair_aug_val import PairAugValDataset
from src.lightning.data_ours import custom_collate_fn


class OurFishDataModule(pl.LightningDataModule):
    """OurDataModule with AugmentedFishObjectDataset and FISH_AUG_CONFIG."""

    def __init__(self, args, config):
        super().__init__()
        self.cfg = config
        self.trainval_data_source = config.DATASET.TRAINVAL_DATA_SOURCE
        self.test_data_source = config.DATASET.TEST_DATA_SOURCE
        self.train_data_root = config.DATASET.TRAIN_DATA_ROOT
        self.val_data_root = config.DATASET.VAL_DATA_ROOT
        self.test_data_root = config.DATASET.TEST_DATA_ROOT

        self.mgdpt_img_resize = config.DATASET.MGDPT_IMG_RESIZE
        _nw = int(args.num_workers)
        _loader_extra = {}
        if _nw > 0:
            _loader_extra = {
                "persistent_workers": True,
                "prefetch_factor": 2,
            }
        self.train_loader_params = {
            "batch_size": args.batch_size,
            "num_workers": _nw,
            "pin_memory": getattr(args, "pin_memory", True),
            **_loader_extra,
        }
        self.val_loader_params = {
            "batch_size": 1,
            "shuffle": False,
            "num_workers": _nw,
            "pin_memory": getattr(args, "pin_memory", True),
            **_loader_extra,
        }
        self.test_loader_params = {
            "batch_size": 1,
            "shuffle": False,
            "num_workers": _nw,
            "pin_memory": True,
            **_loader_extra,
        }
        self.disable_val = float(getattr(args, "limit_val_batches", 1.0)) == 0.0
        preset = getattr(args, "fish_aug_preset", "mild")
        self.fish_aug_config = get_fish_aug_config(preset)
        self.fish_num_keypoints = int(getattr(config.DATASET, "FISH_NUM_KEYPOINTS", 200))
        self.fish_min_keypoints = int(getattr(config.DATASET, "FISH_MIN_KEYPOINTS", 6))
        logger.info(f"Fish aug preset: {preset}")

    def setup(self, stage=None):
        assert stage in ["fit", "validate", "test"]
        try:
            self.world_size = dist.get_world_size()
            self.rank = dist.get_rank()
        except (AssertionError, RuntimeError, ValueError) as e:
            self.world_size = 1
            self.rank = 0
            logger.warning(f"{e} (world_size=1, rank=0)")

        if stage == "fit":
            self.train_dataset = self._setup_dataset(self.train_data_root, mode="train")
            if self.disable_val:
                self.val_dataset = None
            else:
                self.val_dataset = self._setup_dataset(self.val_data_root, mode="val")
            logger.info(f"[rank:{self.rank}] Fish train/val datasets ready")
        elif stage == "validate":
            self.val_dataset = self._setup_dataset(self.val_data_root, mode="val")
        else:
            # Optional: if TEST looks like pair dirs, still use PairAugValDataset
            self.test_dataset = self._setup_dataset(self.test_data_root, mode="val")

    def _setup_dataset(self, data_root, mode="train"):
        size = (self.mgdpt_img_resize, self.mgdpt_img_resize)
        if mode == "train":
            sub_n = getattr(self.cfg.DATASET, "TRAIN_SUBSAMPLE_SIZE", None)
            sub_seed = getattr(self.cfg.DATASET, "TRAIN_SUBSAMPLE_SEED", 66)
            return AugmentedFishObjectDataset(
                obj_mask_dir=data_root,
                target_size=size,
                num_keypoints=self.fish_num_keypoints,
                aug_config=dict(self.fish_aug_config),
                min_keypoints=self.fish_min_keypoints,
                use_background=True,
                subsample_size=sub_n,
                subsample_seed=sub_seed,
            )
        # Simulated val pairs: <root>/000000/{img0.png,img1.png,keypoints.txt}
        return PairAugValDataset(data_dir=data_root, target_size=size)

    def train_dataloader(self):
        sampler = (
            DistributedSampler(self.train_dataset, shuffle=True)
            if self.world_size > 1
            else None
        )
        return DataLoader(
            self.train_dataset,
            sampler=sampler,
            shuffle=(sampler is None),
            collate_fn=custom_collate_fn,
            **self.train_loader_params,
        )

    def val_dataloader(self):
        if self.disable_val or self.val_dataset is None:
            return []
        sampler = (
            DistributedSampler(self.val_dataset, shuffle=False)
            if self.world_size > 1
            else None
        )
        return DataLoader(
            self.val_dataset,
            sampler=sampler,
            collate_fn=custom_collate_fn,
            **self.val_loader_params,
        )

    def test_dataloader(self, *args, **kwargs):
        sampler = (
            DistributedSampler(self.test_dataset, shuffle=False)
            if self.world_size > 1
            else None
        )
        return DataLoader(
            self.test_dataset,
            sampler=sampler,
            collate_fn=custom_collate_fn,
            **self.test_loader_params,
        )
