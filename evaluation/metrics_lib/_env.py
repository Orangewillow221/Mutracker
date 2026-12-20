"""Path constant stubs for the legacy evaluation modules.

The generic flow does not use DLC/SLEAP paths; these constants are only used by main() in the
original files, so placeholder values are enough to keep the modules importable.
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
