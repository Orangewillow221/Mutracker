#!/bin/bash
# 示例: 生成 overlay 可视化视频 + 5 张分析图
#   产物: $OUT/overlay.mp4, overlay_frames/, area_trajectory.png,
#         centroid_map.png, max_iou.png, presence_timeline.png, step_trajectory.png
# 用法: bash visualize.sh

# ===== 变量区 =====
PYTHON=python
KIT_DIR=$(cd "$(dirname "$0")/.." && pwd)
FRAMES_DIR=$KIT_DIR/data/7fish-1min                              # 帧图目录
MASKS_DIR=$FRAMES_DIR/sam3_masks_out_swapfix                     # mask 目录 (建议用 swapfix 后)
OUT=$KIT_DIR/viz_output                                          # 输出目录
LOG=$KIT_DIR/run_7fish.log                                       # 分割日志 (标注恢复帧, 可留空)
FPS=30
NAME=fish
# ==================

cd "$KIT_DIR" || exit 1
$PYTHON visualize_tracking.py "$FRAMES_DIR" "$MASKS_DIR" \
    --out "$OUT" --log "$LOG" --fps "$FPS" --name "$NAME"
