# Accelerated training/inference config: enables sparse-query coarse matching on top of eloftr_full.
# The optimized version only computes the K query rows that have GT (the column softmax denominator still covers all L rows),
# semantically equivalent to the dense version; weights are interchangeable, and the switch can also be overridden by YAML at inference.
import configs.loftr.eloftr_full  # noqa: F401  # run the base config first (modifies the same _CN)
from src.config.default import _CN as cfg

cfg.LOFTR.COARSE.SPARSE_QUERY = True
