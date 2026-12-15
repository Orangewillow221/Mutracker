#!/bin/bash
# Example: 7fish-1min (7 IDs, 1812 frames) -- SAM3 auto-calibrated segmentation + offline ID swap repair
# Usage: nohup bash run_7fish.sh > run_7fish.log 2>&1 &

# ===== Variables (adjust to your environment) =====
GPU_ID=0
PYTHON=python                                  # interpreter with torch/cv2/sam3 dependencies
export SAM3_CHECKPOINT=/path/to/sam3.pt        # SAM3 checkpoint (about 3.4GB)
KIT_DIR=$(cd "$(dirname "$0")/.." && pwd)      # kit directory (auto-located, usually no need to change)
DATA_ROOT=$KIT_DIR/data                        # data root directory
FRAMES_DIR=$DATA_ROOT/7fish-1min               # frame images directory (*.jpg)
POINTS_JSON=$FRAMES_DIR/initial_points.json    # first-frame seed points
MASKS_DIR=$FRAMES_DIR/sam3_masks_out           # mask output directory
RECOVER_COOLDOWN=5                             # recovery cooldown (frames); budget auto clip(n//(2*cd),6,120)
# ==================================

export SAM3_GPU_ID=$GPU_ID
export SAM3_RECOVER_COOLDOWN=$RECOVER_COOLDOWN

cd "$KIT_DIR" || exit 1

echo "=== [1/2] SAM3 tracking segmentation ==="
$PYTHON sam3_track_fused_v3.py "$FRAMES_DIR" "$MASKS_DIR" "$POINTS_JSON" || {
    echo "Segmentation failed; skipping ID repair"; exit 1;
}

echo "=== [2/2] Offline ID swap detection and repair -> ${MASKS_DIR}_swapfix ==="
$PYTHON fix_id_swaps.py "$MASKS_DIR"
