"""EloFTR with ImageNet-pretrained HRNet-W32 backbone (variant of eloftr_full).

Weight resolution (see src/loftr/backbone/hrnet_pretrained.py):
  ELOFTR_HRNET_CKPT env var > PRETRAINED_PATH below > HF cache > timm auto-download
"""
from src.config.default import _CN as cfg

cfg.TRAINER.CANONICAL_LR = 8e-3
cfg.TRAINER.WARMUP_STEP = 1875
cfg.TRAINER.WARMUP_RATIO = 0.1
cfg.TRAINER.MSLR_MILESTONES = [8, 12, 16, 20, 24]
cfg.TRAINER.RANSAC_PIXEL_THR = 0.5
cfg.TRAINER.OPTIMIZER = "adamw"
cfg.TRAINER.ADAMW_DECAY = 0.1
cfg.TRAINER.EPI_ERR_THR = 5e-4
cfg.TRAINER.GRADIENT_CLIPPING = 0.0
cfg.LOFTR.LOSS.FINE_TYPE = 'l2'
cfg.LOFTR.LOSS.COARSE_OVERLAP_WEIGHT = False
cfg.LOFTR.LOSS.FINE_OVERLAP_WEIGHT = False
cfg.LOFTR.LOSS.LOCAL_WEIGHT = 0.25
cfg.LOFTR.MATCH_COARSE.TRAIN_COARSE_PERCENT = 0.3
cfg.LOFTR.MATCH_COARSE.SPARSE_SPVS = True

# HRNet-W32 architecture + ImageNet init (a variant on par with eloftr_full's RepVGG)
cfg.LOFTR.BACKBONE_TYPE = 'HRNetPretrained'
cfg.LOFTR.BACKBONE.PRETRAINED = True
cfg.LOFTR.BACKBONE.PRETRAINED_PATH = ""   # empty: env / HF cache / timm download
cfg.LOFTR.RESOLUTION = (8, 1)
cfg.LOFTR.FINE_WINDOW_SIZE = 8
cfg.LOFTR.ALIGN_CORNER = False
cfg.LOFTR.MP = False
cfg.LOFTR.REPLACE_NAN = True
cfg.LOFTR.EVAL_TIMES = 5
cfg.LOFTR.COARSE.NO_FLASH = True
cfg.LOFTR.MATCH_COARSE.THR = 0.2
cfg.LOFTR.MATCH_FINE.LOCAL_REGRESS_TEMPERATURE = 10.0
cfg.LOFTR.MATCH_FINE.LOCAL_REGRESS_SLICEDIM = 8

cfg.DATASET.FP16 = False
cfg.LOFTR.MATCH_COARSE.FP16MATMUL = False
