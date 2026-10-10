#!/bin/bash
# 示例: celegans (6 worms, 1250 帧) — SAM3 自动标定分割 + 离线 ID 交换修复
# 用法: nohup bash run_celegans.sh > run_celegans.log 2>&1 &

# ===== 变量区（按实际环境修改）=====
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

echo "=== [1/2] SAM3 跟踪分割 ==="
$PYTHON sam3_track_fused_v3.py "$FRAMES_DIR" "$MASKS_DIR" "$POINTS_JSON" || {
    echo "分割失败，不执行 ID 修复"; exit 1;
}

echo "=== [2/2] 离线 ID 交换检测与修复 -> ${MASKS_DIR}_swapfix ==="
$PYTHON fix_id_swaps.py "$MASKS_DIR"
