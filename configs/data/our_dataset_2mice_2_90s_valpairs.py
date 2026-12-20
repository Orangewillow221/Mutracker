"""2mice segment 2_90s: independent per-segment training (matching the per-segment mouse_fast scripts).

Uses the existing flat material by default; TRAIN_SUBSAMPLE_SIZE=1000 is roughly single-mouse sampled500 x 2 IDs, for faster training.
"""

from configs.data.base import cfg

TRAIN_BASE_PATH = "data/megadepth/index"
cfg.DATASET.TRAINVAL_DATA_SOURCE = "MegaDepth"
cfg.DATASET.TRAIN_DATA_ROOT = "data/ourdataset/multi_mouse_material_2mice_fixed"
# Speed-up: randomly sample 1000 of the 1988 crops (~500/ID), same idea as mouse_fast sampled500
cfg.DATASET.TRAIN_SUBSAMPLE_SIZE = 1000
cfg.DATASET.TRAIN_SUBSAMPLE_SEED = 66
cfg.DATASET.TRAIN_NPZ_ROOT = f"{TRAIN_BASE_PATH}/scene_info_0.1_0.7"
cfg.DATASET.TRAIN_LIST_PATH = f"{TRAIN_BASE_PATH}/trainvaltest_list/train_list.txt"
cfg.DATASET.MIN_OVERLAP_SCORE_TRAIN = 0.0

TEST_BASE_PATH = "data/megadepth/index"
cfg.DATASET.TEST_DATA_SOURCE = "MegaDepth"
cfg.DATASET.VAL_DATA_ROOT = "data/our_val_pairs_2mice"
cfg.DATASET.TEST_DATA_ROOT = "data/ourdataset/2mice_id2_anchor007_testset_line_black"
cfg.DATASET.VAL_NPZ_ROOT = cfg.DATASET.TEST_NPZ_ROOT = f"{TEST_BASE_PATH}/scene_info_val_1500"
cfg.DATASET.VAL_LIST_PATH = cfg.DATASET.TEST_LIST_PATH = (
    f"{TEST_BASE_PATH}/trainvaltest_list/val_list.txt"
)
cfg.DATASET.MIN_OVERLAP_SCORE_TEST = 0.0

cfg.TRAINER.N_SAMPLES_PER_SUBSET = 100
cfg.DATASET.MGDPT_IMG_RESIZE = 832
cfg.DATASET.NPE_NAME = "megadepth"
