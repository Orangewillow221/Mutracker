"""3mice 420-433s + simulated val pairs (val_loss selects ckpt).

Train still reads id_XX material via AugmentedFishObjectDataset (train_fish.py).
Val must be flat pair dirs from generate_val_set.py.
"""

from configs.data.base import cfg

TRAIN_BASE_PATH = "data/megadepth/index"
cfg.DATASET.TRAINVAL_DATA_SOURCE = "MegaDepth"
cfg.DATASET.TRAIN_DATA_ROOT = "data/ourdataset/3mice420433_material"
# Speed-up: match mouse_fast sampled500 (about 500x3=1500 for 3 IDs; adjust for VRAM)
cfg.DATASET.TRAIN_SUBSAMPLE_SIZE = 1500
cfg.DATASET.TRAIN_SUBSAMPLE_SEED = 66
cfg.DATASET.TRAIN_NPZ_ROOT = f"{TRAIN_BASE_PATH}/scene_info_0.1_0.7"
cfg.DATASET.TRAIN_LIST_PATH = f"{TRAIN_BASE_PATH}/trainvaltest_list/train_list.txt"
cfg.DATASET.MIN_OVERLAP_SCORE_TRAIN = 0.0

TEST_BASE_PATH = "data/megadepth/index"
cfg.DATASET.TEST_DATA_SOURCE = "MegaDepth"
# Built by: flatten holdout -> generate_val_set -> data/our_val_pairs_3mice420433
cfg.DATASET.VAL_DATA_ROOT = "data/our_val_pairs_3mice420433"
# Keep a second path for offline real eval if available; training monitors simulated val_loss.
cfg.DATASET.TEST_DATA_ROOT = "data/ourdataset/3mice420433_val_material"
cfg.DATASET.VAL_NPZ_ROOT = cfg.DATASET.TEST_NPZ_ROOT = f"{TEST_BASE_PATH}/scene_info_val_1500"
cfg.DATASET.VAL_LIST_PATH = cfg.DATASET.TEST_LIST_PATH = (
    f"{TEST_BASE_PATH}/trainvaltest_list/val_list.txt"
)
cfg.DATASET.MIN_OVERLAP_SCORE_TEST = 0.0

cfg.TRAINER.N_SAMPLES_PER_SUBSET = 100
cfg.DATASET.MGDPT_IMG_RESIZE = 832
cfg.DATASET.NPE_NAME = "megadepth"
