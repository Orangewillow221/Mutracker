#!/bin/bash
# 示例: 2mice 完整流程 (2 mice, 30fps, 全帧)
#   [0] 视频抽帧 -> [1] 从 DLC CSV 首帧关键点生成 points.json
#   -> [2] SAM3 分割 -> [3] 离线 ID 交换修复
# 若帧图与 points.json 已存在, [0][1] 自动跳过
# 用法: nohup bash run_2mice.sh > run_2mice.log 2>&1 &

# ===== 变量区（按实际环境修改）=====
GPU_ID=0
PYTHON=python
export SAM3_CHECKPOINT=/path/to/sam3.pt
KIT_DIR=$(cd "$(dirname "$0")/.." && pwd)
DATA_ROOT=$KIT_DIR/data
VIDEO=$DATA_ROOT/2mice.mp4                 # 源视频
CSV=$DATA_ROOT/gt_average.csv              # DLC 关键点 CSV (提供首帧播种点)
FRAMES_DIR=$DATA_ROOT/2mice_frames
POINTS_JSON=$FRAMES_DIR/initial_points.json
MASKS_DIR=$FRAMES_DIR/sam3_masks_out
RECOVER_COOLDOWN=5
# ==================================

export SAM3_GPU_ID=$GPU_ID
export SAM3_RECOVER_COOLDOWN=$RECOVER_COOLDOWN

cd "$KIT_DIR" || exit 1

# === [0] 全量提取视频帧 ===
if [ ! -d "$FRAMES_DIR" ] || [ -z "$(ls -A "$FRAMES_DIR" 2>/dev/null | grep '.jpg')" ]; then
    echo "=== [0] 全量提取视频帧 -> $FRAMES_DIR ==="
    mkdir -p "$FRAMES_DIR"
    $PYTHON - "$VIDEO" "$FRAMES_DIR" <<'PYEOF'
import sys, cv2, os
video, out_dir = sys.argv[1], sys.argv[2]
cap = cv2.VideoCapture(video)
src_fps, total = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
idx = 0
while True:
    ret, frame = cap.read()
    if not ret:
        break
    cv2.imwrite(os.path.join(out_dir, f"{idx:05d}.jpg"), frame,
                [cv2.IMWRITE_JPEG_QUALITY, 95])
    idx += 1
cap.release()
print(f"  源 {src_fps:.1f}fps {total}帧 -> 提取 {idx}帧")
PYEOF
else
    echo "=== [0] 帧图已存在, 跳过提取 ==="
fi

# === [1] 从 DLC CSV 首帧关键点生成 initial_points.json (每 ID 取 shoulder/spine3/tailbase) ===
if [ ! -f "$POINTS_JSON" ]; then
    echo "=== [1] 生成 $POINTS_JSON ==="
    $PYTHON - "$CSV" "$POINTS_JSON" "$FRAMES_DIR" <<'PYEOF'
import sys, json, csv
csv_path, out_path, frames_dir = sys.argv[1], sys.argv[2], sys.argv[3]
with open(csv_path) as f:
    rows = list(csv.reader(f))
bodyparts, data = rows[1], rows[3]
mice = {}
for i in range(1, len(bodyparts), 2):
    bp = bodyparts[i]
    if '-' not in bp:
        continue
    suffix = int(bp.split('-')[-1])
    if data[i] and data[i+1]:
        mice.setdefault(suffix, {})[bp] = (float(data[i]), float(data[i+1]))
# 每个 ID 取 3 个播种点; 按实际 DLC 列名修改
sel = {1: ['shoulder-1', 'spine3-1', 'tailbase-1'],
       2: ['shoulder-2', 'spine3-2', 'tailbase-2']}
pts = {}
for mid, bps in sel.items():
    coords = [[int(round(x)), int(round(y))]
              for bp in bps if bp in mice.get(mid, {})
              for x, y in [mice[mid][bp]]]
    if coords:
        pts[str(mid)] = coords
json.dump({"description": "SAM3 seed points from DLC CSV first frame (3 points/ID)",
           "ann_frame_idx": 0, "frames_dir": frames_dir,
           "sam3_mouse_points": pts},
          open(out_path, 'w'), indent=2)
print("  ", pts)
PYEOF
else
    echo "=== [1] points.json 已存在, 跳过 ==="
fi

# === [2] 分割 ===
echo "=== [2] SAM3 跟踪分割 (cooldown=$RECOVER_COOLDOWN) ==="
$PYTHON sam3_track_fused_v3.py "$FRAMES_DIR" "$MASKS_DIR" "$POINTS_JSON" || {
    echo "分割失败，不执行 ID 修复"; exit 1;
}

# === [3] ID 交换修复 ===
echo "=== [3] 离线 ID 交换检测与修复 -> ${MASKS_DIR}_swapfix ==="
$PYTHON fix_id_swaps.py "$MASKS_DIR"
echo "=== 全部完成 ==="
