from configs.data.base import cfg

TRAIN_BASE_PATH = "data/megadepth/index"
cfg.DATASET.TRAINVAL_DATA_SOURCE = "MegaDepth"
# NOTE: change this to the training data path on your machine, or use a relative path under the project
# Example: cfg.DATASET.TRAIN_DATA_ROOT = "data/ourdataset/1mouse_0_60s_lockfps_frames_line_black"
cfg.DATASET.TRAIN_DATA_ROOT = "data/ourdataset/1mouse_0_60s_lockfps_frames_line_black"
# The training set randomly uses only some frames (without replacement, reproducible). Set to None to use all crops in the directory.
cfg.DATASET.TRAIN_SUBSAMPLE_SIZE = 500
cfg.DATASET.TRAIN_SUBSAMPLE_SEED = 66  # recommended to keep equal to TRAINER.SEED
cfg.DATASET.TRAIN_NPZ_ROOT = f"{TRAIN_BASE_PATH}/scene_info_0.1_0.7"
cfg.DATASET.TRAIN_LIST_PATH = f"{TRAIN_BASE_PATH}/trainvaltest_list/train_list.txt"
cfg.DATASET.MIN_OVERLAP_SCORE_TRAIN = 0.0

TEST_BASE_PATH = "data/megadepth/index"
cfg.DATASET.TEST_DATA_SOURCE = "MegaDepth"
# ---------------------------------------------------------------------------
# VAL_DATA_ROOT -- virtual/synthetic validation set (not real annotations)
#   - Generated offline by scripts/generate_val_set.py: the augmentation pipeline produces pseudo GT;
#     each entry in the directory is <VAL_DATA_ROOT>/000000/{img0.png, img1.png, keypoints.txt}
#   - During training the val_dataloader uses PairAugValDataset; val_loss / val/rmse_px and
#     ModelCheckpoint(save_top_k=10, monitor=val_loss) are all based on this set, which is used to select ckpts.
# Generation example:
#   python scripts/generate_val_set.py \
#       --source_dir .../1mouse_0_60s_lockfps_frames_line_black \
#       --output_dir data/our_val_pairs --num_samples 200 --seed 12345
#
# TEST_DATA_ROOT -- real validation set (human/annotated GT, *_keypoints.txt per frame)
#   - The test_dataloader uses TestDataset; used by trainer.test or offline real evaluation scripts.
#   - Its distribution differs from the synthetic val above; to check whether the "synthetic val ranking" is reliable,
#     compute RMSE on this directory as well (see scripts/measure_val_test_rmse_correlation.py).
# ---------------------------------------------------------------------------
cfg.DATASET.VAL_DATA_ROOT = "data/our_val_pairs"
# NOTE: change this to the test data path on your machine, or use a relative path under the project
# Example: cfg.DATASET.TEST_DATA_ROOT = "data/ourdataset/1mouse0_60s_test_832_like"
cfg.DATASET.TEST_DATA_ROOT = "data/ourdataset/1mouse0_60s_test_832_like"
cfg.DATASET.VAL_NPZ_ROOT = cfg.DATASET.TEST_NPZ_ROOT = f"{TEST_BASE_PATH}/scene_info_val_1500"
cfg.DATASET.VAL_LIST_PATH = cfg.DATASET.TEST_LIST_PATH = f"{TEST_BASE_PATH}/trainvaltest_list/val_list.txt"
cfg.DATASET.MIN_OVERLAP_SCORE_TEST = 0.0   # for both test and val

# 368 scenes in total for MegaDepth
# (with difficulty balanced (further split each scene to 3 sub-scenes))
cfg.TRAINER.N_SAMPLES_PER_SUBSET = 100

cfg.DATASET.MGDPT_IMG_RESIZE = 832  # for training on 32GB meme GPUs

cfg.DATASET.NPE_NAME = 'megadepth'