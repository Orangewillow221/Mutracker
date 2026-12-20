#!/bin/bash
# Example: celegans (6 worms, 1250 frames) -- SAM3 auto-calibrated segmentation + offline ID swap repair
# Usage: nohup bash run_celegans.sh > run_celegans.log 2>&1 &

# ===== Variables (adjust to your environment) =====
GPU_ID=0
PYTHON=python
export SAM3_CHECKPOINT=/path/to/sam3.pt
KIT_DIR=$(cd "$(dirname "$0")/.." && pwd)
DATA_ROOT=$KIT_DIR/data
FRAMES_DIR=$DATA_ROOT/celegans_6_part2_frames
POINTS_JSON=$FRAMES_DIR/initial_points.json
MASKS_DIR=$FRAMES_DIR/sam3_masks_out
RECOVER_COOLDOWN=5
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
