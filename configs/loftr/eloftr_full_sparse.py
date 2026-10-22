# 加速版训练/推理配置：在 eloftr_full 基础上打开稀疏 query coarse matching。
# 优化版仅计算有 GT 的 K 个 query 行（列 softmax 分母仍覆盖全部 L 行），
# 与稠密版语义等价；权重可互通，推理时也可用 YAML 覆盖此开关。
import configs.loftr.eloftr_full  # noqa: F401  # 先执行基础配置（修改同一个 _CN）
from src.config.default import _CN as cfg

cfg.LOFTR.COARSE.SPARSE_QUERY = True
