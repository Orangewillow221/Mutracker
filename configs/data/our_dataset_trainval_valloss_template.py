from configs.data.base import cfg

TRAIN_BASE_PATH = "data/megadepth/index"
cfg.DATASET.TRAINVAL_DATA_SOURCE = "MegaDepth"
# 注意：请修改为你本机的训练数据路径，或放在项目下使用相对路径
# 示例：cfg.DATASET.TRAIN_DATA_ROOT = "data/ourdataset/1mouse_0_60s_lockfps_frames_line_black"
cfg.DATASET.TRAIN_DATA_ROOT = "data/ourdataset/1mouse_0_60s_lockfps_frames_line_black"
# 训练集仅随机使用若干帧（无放回，可复现）。改为 None 则使用目录下全部 crop。
cfg.DATASET.TRAIN_SUBSAMPLE_SIZE = 500
cfg.DATASET.TRAIN_SUBSAMPLE_SEED = 66  # 建议与 TRAINER.SEED 保持一致
cfg.DATASET.TRAIN_NPZ_ROOT = f"{TRAIN_BASE_PATH}/scene_info_0.1_0.7"
cfg.DATASET.TRAIN_LIST_PATH = f"{TRAIN_BASE_PATH}/trainvaltest_list/train_list.txt"
cfg.DATASET.MIN_OVERLAP_SCORE_TRAIN = 0.0

TEST_BASE_PATH = "data/megadepth/index"
cfg.DATASET.TEST_DATA_SOURCE = "MegaDepth"
# ---------------------------------------------------------------------------
# VAL_DATA_ROOT — 虚拟/合成验证集（非真实标注）
#   - 由 scripts/generate_val_set.py 离线生成：增强管道得到伪 GT，目录内为
#     <VAL_DATA_ROOT>/000000/{img0.png, img1.png, keypoints.txt}
#   - 训练时 val_dataloader 走 PairAugValDataset；val_loss / val/rmse_px 与
#     ModelCheckpoint(save_top_k=10, monitor=val_loss) 都基于该集，用于筛 ckpt。
# 生成示例：
#   python scripts/generate_val_set.py \
#       --source_dir .../1mouse_0_60s_lockfps_frames_line_black \
#       --output_dir data/our_val_pairs --num_samples 200 --seed 12345
#
# TEST_DATA_ROOT — 真实验证集（人工/标注 GT，每帧 *_keypoints.txt）
#   - test_dataloader 走 TestDataset；用于 trainer.test 或脚本线下真实评估。
#   - 与上面合成 val 分布不同；要检验「合成 val 排序」是否靠谱，应对照本目录
#     上再算一遍 RMSE（见 scripts/measure_val_test_rmse_correlation.py）。
# ---------------------------------------------------------------------------
cfg.DATASET.VAL_DATA_ROOT = "data/our_val_pairs"
# 注意：请修改为你本机的测试数据路径，或放在项目下使用相对路径
# 示例：cfg.DATASET.TEST_DATA_ROOT = "data/ourdataset/1mouse0_60s_test_832_like"
cfg.DATASET.TEST_DATA_ROOT = "data/ourdataset/1mouse0_60s_test_832_like"
cfg.DATASET.VAL_NPZ_ROOT = cfg.DATASET.TEST_NPZ_ROOT = f"{TEST_BASE_PATH}/scene_info_val_1500"
cfg.DATASET.VAL_LIST_PATH = cfg.DATASET.TEST_LIST_PATH = f"{TEST_BASE_PATH}/trainvaltest_list/val_list.txt"
cfg.DATASET.MIN_OVERLAP_SCORE_TEST = 0.0   # for both test and val

# 368 scenes in total for MegaDepth
# (with difficulty balanced (further split each scene to 3 sub-scenes))
cfg.TRAINER.N_SAMPLES_PER_SUBSET = 100

cfg.DATASET.MGDPT_IMG_RESIZE = 832  # for training on 32GB meme GPUs

cfg.DATASET.NPE_NAME = 'megadepth'