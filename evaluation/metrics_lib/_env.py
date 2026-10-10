"""历史评估模块的路径常量桩。

通用流程不使用 DLC/SLEAP 路径；这些常量只在原文件的命令行 main() 里用到，
给占位值即可保证模块导入成功。
"""
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DATA_WORM = Path("/nonexistent")
DLC_SPLIT_ROOT = Path("/nonexistent")
DLC_PROJECTS = Path("/nonexistent")
DLC_FULLSEQ_OUT = Path("/nonexistent")
SLEAP_GUI_PRED = Path("/nonexistent")
ELOFTR_MATCH_ROOT = Path("/nonexistent")
METRICS_OUT = Path("/nonexistent")
