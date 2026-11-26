import os
import math
from collections import abc
from loguru import logger
from torch.utils.data.dataset import Dataset
from tqdm import tqdm
from os import path as osp
from pathlib import Path
from joblib import Parallel, delayed

import pytorch_lightning as pl
from torch import distributed as dist
from torch.utils.data import (
    Dataset,
    DataLoader,
    ConcatDataset,
    DistributedSampler,
    RandomSampler,
    dataloader
)

from src.utils.augment import build_augmentor
from src.utils.dataloader import get_local_split
from src.utils.misc import tqdm_joblib
from src.utils import comm
from src.datasets.megadepth import MegaDepthDataset
from src.datasets.scannet import ScanNetDataset
from src.datasets.sampler import RandomConcatSampler
from src.datasets.ourdataset import DynamicAugmentationDataset
from src.datasets.background import AugmentedObjectDataset
from src.datasets.dlc_split import build_test_anchor_dataset
from src.datasets.pair_aug_val import PairAugValDataset
import torch

def custom_collate_fn(batch):
    """Custom collate function that handles varying number of keypoints and optional 3rd image."""
    result = {
        'image0': torch.stack([item['image0'] for item in batch]),
        'image1': torch.stack([item['image1'] for item in batch]),
        'keypoints0': [item['keypoints0'] for item in batch],  # keep as list
        'keypoints1': [item['keypoints1'] for item in batch],  # keep as list
    }
    # Support 3-image training: add image2 and keypoints2 if present
    if 'image2' in batch[0]:
        result['image2'] = torch.stack([item['image2'] for item in batch])
        result['keypoints2'] = [item['keypoints2'] for item in batch]
    # Forward pair_id (val) for debugging / logging if available
    if 'pair_id' in batch[0]:
        result['pair_id'] = [item['pair_id'] for item in batch]
    if 'original_size0' in batch[0]:
        result['original_size0'] = [item['original_size0'] for item in batch]
        result['original_size1'] = [item['original_size1'] for item in batch]
        result['keypoints0_native'] = [item['keypoints0_native'] for item in batch]
        result['keypoints1_native'] = [item['keypoints1_native'] for item in batch]
    for key in ('anchor_sparse', 'target_sparse', 'target_image'):
        if key in batch[0]:
            result[key] = [item[key] for item in batch]
    return result

class OurDataModule(pl.LightningDataModule):
    """ 
    For distributed training, each training process is assgined
    only a part of the training scenes to reduce memory overhead.
    """
    def __init__(self, args, config):
        super().__init__()
        self.cfg = config

        # 1. data config
        # Train and Val should from the same data source
        self.trainval_data_source = config.DATASET.TRAINVAL_DATA_SOURCE
        self.test_data_source = config.DATASET.TEST_DATA_SOURCE
        # training and validating
        self.train_data_root = config.DATASET.TRAIN_DATA_ROOT
        self.train_pose_root = config.DATASET.TRAIN_POSE_ROOT  # (optional)
        self.train_npz_root = config.DATASET.TRAIN_NPZ_ROOT
        self.train_list_path = config.DATASET.TRAIN_LIST_PATH
        self.train_intrinsic_path = config.DATASET.TRAIN_INTRINSIC_PATH
        self.val_data_root = config.DATASET.VAL_DATA_ROOT
        self.val_pose_root = config.DATASET.VAL_POSE_ROOT  # (optional)
        self.val_npz_root = config.DATASET.VAL_NPZ_ROOT
        self.val_list_path = config.DATASET.VAL_LIST_PATH
        self.val_intrinsic_path = config.DATASET.VAL_INTRINSIC_PATH
        # testing
        self.test_data_root = config.DATASET.TEST_DATA_ROOT
        self.test_pose_root = config.DATASET.TEST_POSE_ROOT  # (optional)
        self.test_npz_root = config.DATASET.TEST_NPZ_ROOT
        self.test_list_path = config.DATASET.TEST_LIST_PATH
        self.test_intrinsic_path = config.DATASET.TEST_INTRINSIC_PATH

        # 2. dataset config
        # general options
        self.min_overlap_score_test = config.DATASET.MIN_OVERLAP_SCORE_TEST  # 0.4, omit data with overlap_score < min_overlap_score
        self.min_overlap_score_train = config.DATASET.MIN_OVERLAP_SCORE_TRAIN
        self.augment_fn = build_augmentor(config.DATASET.AUGMENTATION_TYPE)  # None, options: [None, 'dark', 'mobile']

        # ScanNet options
        self.scan_img_resizeX = config.DATASET.SCAN_IMG_RESIZEX  # 640
        self.scan_img_resizeY = config.DATASET.SCAN_IMG_RESIZEY  # 480


        # MegaDepth options
        self.mgdpt_img_resize = config.DATASET.MGDPT_IMG_RESIZE  # 832
        self.mgdpt_img_pad = config.DATASET.MGDPT_IMG_PAD   # True
        self.mgdpt_depth_pad = config.DATASET.MGDPT_DEPTH_PAD   # True
        self.mgdpt_df = config.DATASET.MGDPT_DF  # 8
        self.coarse_scale = 1 / config.LOFTR.RESOLUTION[0]  # 0.125. for training loftr.

        self.fp16 = config.DATASET.FP16

        # 3.loader parameters（num_workers>0 时开 persistent_workers / prefetch，对齐 mouse_fast 加速习惯）
        _nw = int(args.num_workers)
        _loader_extra = {}
        if _nw > 0:
            _loader_extra = {
                'persistent_workers': True,
                'prefetch_factor': 2,
            }
        self.train_loader_params = {
            'batch_size': args.batch_size,
            'num_workers': _nw,
            'pin_memory': getattr(args, 'pin_memory', True),
            **_loader_extra,
        }
        self.val_loader_params = {
            'batch_size': 1,
            'shuffle': False,
            'num_workers': _nw,
            'pin_memory': getattr(args, 'pin_memory', True),
            **_loader_extra,
        }
        self.test_loader_params = {
            'batch_size': 1,
            'shuffle': False,
            'num_workers': _nw,
            'pin_memory': True,
            **_loader_extra,
        }
        
        # 4. sampler
        self.data_sampler = config.TRAINER.DATA_SAMPLER
        self.n_samples_per_subset = config.TRAINER.N_SAMPLES_PER_SUBSET
        self.subset_replacement = config.TRAINER.SB_SUBSET_SAMPLE_REPLACEMENT
        self.shuffle = config.TRAINER.SB_SUBSET_SHUFFLE
        self.repeat = config.TRAINER.SB_REPEAT
        
        # (optional) RandomSampler for debugging

        # misc configurations
        self.parallel_load_data = getattr(args, 'parallel_load_data', False)
        self.seed = config.TRAINER.SEED  # 66
    
    def setup(self,stage=None):
        """
        setup train/val/test dataset
        """
        assert stage in ['fit', 'validate', 'test'], "stage must be either fit or test"
        try:
            self.world_size = dist.get_world_size()
            self.rank = dist.get_rank()
            logger.info(f"[rank:{self.rank}] world_size: {self.world_size}")
        except (AssertionError, RuntimeError,ValueError) as e:
            self.world_size = 1
            self.rank = 0
            # logger.warning(" (set wolrd_size=1 and rank=0)")
            logger.warning(str(e) + " (set world_size=1 and rank=0)")
        if stage == 'fit':
            self.train_dataset = self._setup_dataset(
                self.train_data_root,
                mode='train')#进行简化，现在我们只需要root
            # setup multiple (optional) validation subsets
            self.val_dataset = self._setup_dataset(
                self.val_data_root,
                mode='val')
            # Real labeled validation (optional): needs dlc_split_meta.txt under TEST_DATA_ROOT.
            # Multimouse often has no DLC-aligned test yet -> skip second loader; ckpt still uses val_loss.
            self.val_real_dataset = self._try_setup_real_test(self.test_data_root)
            logger.info(f'[rank:{self.rank}] Train & Val Dataset loaded!')
        elif stage == 'validate':
            self.val_dataset = self._setup_dataset(
                self.val_data_root,
                mode='val')
            self.val_real_dataset = self._try_setup_real_test(self.test_data_root)
            logger.info(f'[rank:{self.rank}] Val Dataset loaded!')
        else:  # stage == 'test
            self.test_dataset = self._setup_dataset(
                self.test_data_root,
                mode='test')
            logger.info(f'[rank:{self.rank}]: Test Dataset loaded!')

    def _try_setup_real_test(self, data_root):
        """Return TestAnchorDataset if DLC meta exists; else None (multimouse-friendly)."""
        if not data_root:
            return None
        meta = Path(data_root) / 'dlc_split_meta.txt'
        if not meta.is_file():
            logger.warning(
                f'[val_real] skip real test loader (no {meta}); '
                f'ckpt selection uses simulated VAL_DATA_ROOT only.'
            )
            return None
        try:
            return self._setup_dataset(data_root, mode='test')
        except Exception as e:
            logger.warning(f'[val_real] skip real test loader: {e}')
            return None

    def _setup_dataset(self,
                       data_root,
                       mode='train'):
        """ Setup train / val / test set"""

        fixed_base = bool(getattr(self.cfg.DATASET, 'FIXED_BASE_AUG', False))
        if fixed_base:
            # 固定须根：小角度旋转 + 弯曲；关闭会大幅挪动须根的 grid/radial
            rot_lim = int(getattr(self.cfg.DATASET, 'FIXED_BASE_ROTATE_LIMIT', 50))
            bend = float(getattr(self.cfg.DATASET, 'FIXED_BASE_BEND_FACTOR', 0.3))
            aug_config = {
                'rotate_limit': rot_lim,
                'scale_limit': 0,
                'shear_limit': 0.0,
                'shift_limit': 0,
                'radial_distortion': False,
                'brightness_contrast': False,
                'blur_limit': 0,
                'grid_distortion': False,
                'color_jitter': True,
                'color_jitter_brightness': 0.3,
                'color_jitter_contrast': 0.3,
                'color_jitter_saturation': 0.4,
                'color_jitter_hue': 0.3,
                'noise_limit': 0.02,
                'cutout': False,
                'cutout_max_holes': 8,
                'uniform_bend': True,
                'bend_factor': bend,
                'bend_direction': 'horizontal',
                'bend_type': 'quadratic',
            }
        else:
            # 与以往 multimouse 增广一致：全角度旋转 + 随机粘贴 + grid/radial/bend
            aug_config = {
                'rotate_limit': 360,  # 旋转角度限制
                'scale_limit': 0,   # 缩放限制
                'shear_limit': 0.0,    # 剪切限制
                'shift_limit': 0,   # 平移限制
                'radial_distortion': True,
                'radial_distortion_p': 0.5,  # 总是应用径向畸变
                'radial_distortion_k1': 0.5,  # 径向畸变强度
                'radial_distortion_k2': 0.25,  # 切向畸变强度
                'brightness_contrast': False,  # 是否调整亮度和对比度
                'blur_limit': 0,      # 模糊限制
                'grid_distortion': True,  # 是否启用网格扭曲
                'grid_distortion_steps': 5,  # 网格扭曲步数
                'grid_distortion_limit': 0.3,  # 网格扭曲限制
                'color_jitter': True,  # 是否启用颜色抖动
                'color_jitter_brightness': 0.3,  # 亮度抖动范围
                'color_jitter_contrast': 0.3,    # 对比度抖动范围
                'color_jitter_saturation': 0.4,  # 饱和度抖动范围
                'color_jitter_hue': 0.3,         # 色调抖动范围
                'noise_limit': 0.02,  # 噪声限制
                'cutout': False,       # 使用CutOut增强
                'cutout_max_holes': 8,  # CutOut最大孔洞数
                'uniform_bend':True,
            }
        
        if mode == 'train':
            sub_n = getattr(self.cfg.DATASET, 'TRAIN_SUBSAMPLE_SIZE', None)
            sub_seed = getattr(self.cfg.DATASET, 'TRAIN_SUBSAMPLE_SEED', 66)
            sub_per_epoch = getattr(self.cfg.DATASET, 'TRAIN_SUBSAMPLE_PER_EPOCH', False)
            return AugmentedObjectDataset(
                obj_mask_dir=data_root,  # 修改为你的数据目录
                target_size=(832, 832),  # 目标尺寸
                num_keypoints=200,        # 每个物体采样10个关键点
                aug_config=aug_config,   # 增强配置
                min_keypoints=6,         # 最小关键点数量
                use_background=True,    # 是否使用背景（将物体粘贴到背景上）
                num_views=2,             # pair 模式：每个样本只产生两张增强图
                subsample_size=sub_n,
                subsample_seed=sub_seed,
                subsample_per_epoch=sub_per_epoch,
                fixed_base_aug=fixed_base,
                fixed_base_end=str(getattr(self.cfg.DATASET, 'FIXED_BASE_END', 'bottom')),
                fixed_base_anchor_x=float(getattr(self.cfg.DATASET, 'FIXED_BASE_ANCHOR_X', 0.55)),
                fixed_base_anchor_y=float(getattr(self.cfg.DATASET, 'FIXED_BASE_ANCHOR_Y', 0.65)),
                fixed_base_anchor_jitter=float(getattr(self.cfg.DATASET, 'FIXED_BASE_ANCHOR_JITTER', 0.04)),
            )
        elif mode == 'val':
            # val 集由 scripts/generate_val_set.py 离线生成。
            # 期望 data_root 下包含若干形如 000000/{img0.png,img1.png,keypoints.txt} 的子目录。
            return PairAugValDataset(data_dir=data_root, target_size=(832, 832))
        else:
            ds, split = build_test_anchor_dataset(data_root, target_size=(832, 832))
            logger.info(
                f'[test-anchor] data_root={data_root} segment={split.segment} '
                f'anchor_sparse={split.sparse_test_indices[0]} n_test={len(split.sparse_test_indices)}'
            )
            return ds

    
    def _setup_dataset_old(self,
                       data_root,
                       split_npz_root,
                       scene_list_path,
                       intri_path,
                       mode='train',
                       min_overlap_score=0.,
                       pose_dir=None):
        """ Setup train / val / test set"""
        with open(scene_list_path, 'r') as f:
            npz_names = [name.split()[0] for name in f.readlines()]

        if mode == 'train':
            local_npz_names = get_local_split(npz_names, self.world_size, self.rank, self.seed)
        else:
            local_npz_names = npz_names
        logger.info(f'[rank {self.rank}]: {len(local_npz_names)} scene(s) assigned.')
        
        dataset_builder = self._build_concat_dataset_parallel \
                            if self.parallel_load_data \
                            else self._build_concat_dataset
        return dataset_builder(data_root, local_npz_names, split_npz_root, intri_path,
                                mode=mode, min_overlap_score=min_overlap_score, pose_dir=pose_dir)
    

    def train_dataloader(self):
        """ Build training dataloader for our mouse dataset. """
        assert self.data_sampler in ['scene_balance']
        logger.info(f'[rank:{self.rank}/{self.world_size}]: Train Sampler and DataLoader re-init (should not re-init between epochs!).')
        sampler = (
            DistributedSampler(self.train_dataset, shuffle=True)
            if self.world_size > 1
            else None
        )
        # 每 epoch 重新抽样依赖 worker 在 epoch 间重新 fork：persistent_workers 会让
        # worker 一直持有首次 fork 时的 obj_files 副本，主进程 resample() 对它无效。
        _train_params = dict(self.train_loader_params)
        if getattr(self.train_dataset, '_subsample_per_epoch', False):
            _train_params.pop('persistent_workers', None)
        dataloader = DataLoader(
            self.train_dataset,
            sampler=sampler,
            shuffle=(sampler is None),
            collate_fn=custom_collate_fn,
            **_train_params,
        )
        return dataloader
    
    def train_dataloader_old(self):
        """ Build training dataloader for ScanNet / MegaDepth. """
        assert self.data_sampler in ['scene_balance']
        logger.info(f'[rank:{self.rank}/{self.world_size}]: Train Sampler and DataLoader re-init (should not re-init between epochs!).')
        if self.data_sampler == 'scene_balance':
            sampler = RandomConcatSampler(self.train_dataset,
                                          self.n_samples_per_subset,
                                          self.subset_replacement,
                                          self.shuffle, self.repeat, self.seed)
        else:
            sampler = None
        dataloader = DataLoader(self.train_dataset, sampler=sampler, **self.train_loader_params)
        return dataloader
    
    def val_dataloader(self):
        """ Build validation dataloader for ScanNet / MegaDepth. """
        logger.info(f'[rank:{self.rank}/{self.world_size}]: Val Sampler and DataLoader re-init.')
        sampler0 = DistributedSampler(self.val_dataset, shuffle=False) if self.world_size > 1 else None
        val0 = DataLoader(
            self.val_dataset, sampler=sampler0, collate_fn=custom_collate_fn, **self.val_loader_params
        )
        # Optional second validation loader: real labeled validation set.
        if hasattr(self, 'val_real_dataset') and self.val_real_dataset is not None:
            sampler1 = (
                DistributedSampler(self.val_real_dataset, shuffle=False) if self.world_size > 1 else None
            )
            val1 = DataLoader(
                self.val_real_dataset, sampler=sampler1, collate_fn=custom_collate_fn, **self.val_loader_params
            )
            return [val0, val1]
        return val0
    
    def val_dataloader_old(self):
        """ Build validation dataloader for ScanNet / MegaDepth. """
        logger.info(f'[rank:{self.rank}/{self.world_size}]: Val Sampler and DataLoader re-init.')
        if not isinstance(self.val_dataset, abc.Sequence):
            sampler = DistributedSampler(self.val_dataset, shuffle=False)
            return DataLoader(self.val_dataset, sampler=sampler, **self.val_loader_params)
        else:
            dataloaders = []
            for dataset in self.val_dataset:
                sampler = DistributedSampler(dataset, shuffle=False)
                dataloaders.append(DataLoader(dataset, sampler=sampler, **self.val_loader_params))
            return dataloaders

    def test_dataloader(self, *args, **kwargs):
        logger.info(f'[rank:{self.rank}/{self.world_size}]: Test Sampler and DataLoader re-init.')
        # Only use DistributedSampler if distributed training is initialized
        if self.world_size > 1:
            sampler = DistributedSampler(self.test_dataset, shuffle=False)
        else:
            sampler = None  # Use default sequential sampler for single GPU
        return DataLoader(self.test_dataset, sampler=sampler, collate_fn=custom_collate_fn, **self.test_loader_params)


def _build_dataset(dataset: Dataset, *args, **kwargs):
    return dataset(*args, **kwargs)
