# 加速版 + HRNet backbone：稀疏 query coarse matching 与 backbone 正交组合。
# 先加载 HRNet 基础配置（同为 eloftr_full 的匹配参数），再打开稀疏 query。
import configs.loftr.eloftr_hrnet_pretrained  # noqa: F401  # 先执行基础配置（修改同一个 _CN）
from src.config.default import _CN as cfg

cfg.LOFTR.COARSE.SPARSE_QUERY = True
