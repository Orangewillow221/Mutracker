"""zzzworm material + simulated val pairs (val_loss selects ckpt) — CENTROID-DOT 变体。

质心红点流程专用：VAL_DATA_ROOT 指向带 _centroiddot 后缀的 val 对目录，
保证训练时读取的 val 图像是 generate_val_set.py --draw_centroid_dot 生成的，
与 background.py 的训练增广开关（ELOFTR_DRAW_CENTROID_DOT=1）一致。
"""

from configs.data.base import cfg

TRAIN_BASE_PATH = "data/megadepth/index"
cfg.DATASET.TRAINVAL_DATA_SOURCE = "MegaDepth"
# Flat jpg+_mask material（prepare_multimouse_from_sam3.py --draw_centroid_dot 也会在同一路径写入红点版 jpg）
cfg.DATASET.TRAIN_DATA_ROOT = "data/ourdataset/multi_mouse_material_zzzworm"
cfg.DATASET.TRAIN_SUBSAMPLE_SIZE = None
cfg.DATASET.TRAIN_NPZ_ROOT = f"{TRAIN_BASE_PATH}/scene_info_0.1_0.7"
cfg.DATASET.TRAIN_LIST_PATH = f"{TRAIN_BASE_PATH}/trainvaltest_list/train_list.txt"
cfg.DATASET.MIN_OVERLAP_SCORE_TRAIN = 0.0

TEST_BASE_PATH = "data/megadepth/index"
cfg.DATASET.TEST_DATA_SOURCE = "MegaDepth"
# 红点版模拟 val 对
cfg.DATASET.VAL_DATA_ROOT = "data/our_val_pairs_zzzworm_centroiddot"
cfg.DATASET.TEST_DATA_ROOT = ""
cfg.DATASET.VAL_NPZ_ROOT = cfg.DATASET.TEST_NPZ_ROOT = f"{TEST_BASE_PATH}/scene_info_val_1500"
cfg.DATASET.VAL_LIST_PATH = cfg.DATASET.TEST_LIST_PATH = (
    f"{TEST_BASE_PATH}/trainvaltest_list/val_list.txt"
)
cfg.DATASET.MIN_OVERLAP_SCORE_TEST = 0.0

cfg.TRAINER.N_SAMPLES_PER_SUBSET = 100
cfg.DATASET.MGDPT_IMG_RESIZE = 832
cfg.DATASET.NPE_NAME = "megadepth"
