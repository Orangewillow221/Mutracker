"""Configuration inside the whisker_elife training data pack -- paths point to this trainpack."""

from configs.data.base import cfg

cfg.DATASET.TRAINVAL_DATA_SOURCE = "MegaDepth"
from pathlib import Path as _Path
_PACK = _Path(__file__).resolve().parents[1]

cfg.DATASET.TRAIN_DATA_ROOT = str(_PACK / "material")
cfg.DATASET.TRAIN_SUBSAMPLE_SIZE = 500
cfg.DATASET.TRAIN_SUBSAMPLE_PER_EPOCH = True
cfg.DATASET.TRAIN_NPZ_ROOT = ""
cfg.DATASET.TRAIN_LIST_PATH = ""
cfg.DATASET.MIN_OVERLAP_SCORE_TRAIN = 0.0

cfg.DATASET.TEST_DATA_SOURCE = "MegaDepth"
cfg.DATASET.VAL_DATA_ROOT = str(_PACK / "val_pairs")
cfg.DATASET.TEST_DATA_ROOT = ""
cfg.DATASET.VAL_NPZ_ROOT = ""
cfg.DATASET.TEST_NPZ_ROOT = ""
cfg.DATASET.VAL_LIST_PATH = ""
cfg.DATASET.TEST_LIST_PATH = ""
cfg.DATASET.MIN_OVERLAP_SCORE_TEST = 0.0

cfg.TRAINER.N_SAMPLES_PER_SUBSET = 100
cfg.DATASET.MGDPT_IMG_RESIZE = 832
cfg.DATASET.NPE_NAME = "megadepth"

# Fixed whisker-root augmentation + paste aligned to a fixed canvas point
cfg.DATASET.FIXED_BASE_AUG = True
cfg.DATASET.FIXED_BASE_END = "bottom"
cfg.DATASET.FIXED_BASE_ROTATE_LIMIT = 50
cfg.DATASET.FIXED_BASE_BEND_FACTOR = 0.3
cfg.DATASET.FIXED_BASE_ANCHOR_X = 0.55
cfg.DATASET.FIXED_BASE_ANCHOR_Y = 0.65
cfg.DATASET.FIXED_BASE_ANCHOR_JITTER = 0.04
