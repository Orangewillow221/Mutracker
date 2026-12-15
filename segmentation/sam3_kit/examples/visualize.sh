#!/bin/bash
# Example: generate an overlay visualization video + 5 analysis figures
#   Outputs: $OUT/overlay.mp4, overlay_frames/, area_trajectory.png,
#         centroid_map.png, max_iou.png, presence_timeline.png, step_trajectory.png
# Usage: bash visualize.sh

# ===== Variables =====
PYTHON=python
KIT_DIR=$(cd "$(dirname "$0")/.." && pwd)
FRAMES_DIR=$KIT_DIR/data/7fish-1min                              # frame images directory
MASKS_DIR=$FRAMES_DIR/sam3_masks_out_swapfix                     # mask directory (prefer the post-swapfix one)
OUT=$KIT_DIR/viz_output                                          # output directory
LOG=$KIT_DIR/run_7fish.log                                       # segmentation log (marks recovery frames, may be empty)
FPS=30
NAME=fish
# ==================

cd "$KIT_DIR" || exit 1
$PYTHON visualize_tracking.py "$FRAMES_DIR" "$MASKS_DIR" \
    --out "$OUT" --log "$LOG" --fps "$FPS" --name "$NAME"
