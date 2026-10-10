#!/bin/bash
# 示例: 7fish-1min (7 ID, 1812 帧) — SAM3 自动标定分割 + 离线 ID 交换修复
# 用法: nohup bash run_7fish.sh > run_7fish.log 2>&1 &

# ===== 变量区（按实际环境修改）=====
GPU_ID=0
PYTHON=python                                  # 含 torch/cv2/sam3 依赖的解释器
export SAM3_CHECKPOINT=/path/to/sam3.pt        # SAM3 权重 (约 3.4GB)
KIT_DIR=$(cd "$(dirname "$0")/.." && pwd)      # 工具包目录 (自动定位, 一般不用改)
DATA_ROOT=$KIT_DIR/data                        # 数据根目录
FRAMES_DIR=$DATA_ROOT/7fish-1min               # 帧图目录 (*.jpg)
POINTS_JSON=$FRAMES_DIR/initial_points.json    # 首帧播种点
MASKS_DIR=$FRAMES_DIR/sam3_masks_out           # mask 输出目录
RECOVER_COOLDOWN=5                             # 恢复冷却(帧); 预算自动 clip(n//(2*cd),6,120)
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
