# Accelerated version + HRNet backbone: sparse-query coarse matching combined orthogonally with the backbone.
# Load the HRNet base config first (same matching parameters as eloftr_full), then enable sparse query.
import configs.loftr.eloftr_hrnet_pretrained  # noqa: F401  # run the base config first (modifies the same _CN)
from src.config.default import _CN as cfg

cfg.LOFTR.COARSE.SPARSE_QUERY = True
