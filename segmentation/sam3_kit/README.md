# SAM3 多目标视频分割与自动校正工具包（BIDIR 版）

本工具包是 `sam3_tracking_kit` 的独立副本，主推**中间帧播种 + 双向完整矫正**方法
（bidirectional fused recovery）。旧工具包保留未动，两者可并存使用。

相对旧版（`sam3_tracking_kit`）的核心差异：prompt 不再强制帧0——在 `points.json`
中指定 `"ann_frame_idx": K` 即可在任意中间帧播种（每 ID 若干正点），播种帧执行
近邻负点修复后，**反向（K-1→0）与正向（K→末帧）各跑一遍与旧版逐帧逻辑完全一致的
fused 矫正传播**（EARLY/ANOMALY/REL_COLLAPSE/joint/collapse/vanish 全链路，
settle/cooldown/缓存清理已按传播方向适配）。播种帧的面积/灰度标定也改为基于第 K 帧
图像（旧版写死帧0，中间播种时灰度锚点会错）。

适用场景：帧0 多个目标粘连（IoU 高）导致播种/修复质量差时，改选一个目标彼此分开的
中间帧（可用 `midseed_pick_frame.py` 自动挑选）播种，反向传播补齐帧0；实测在线虫
seq1 上把帧0 的 ID3/4 IoU 从 0.934（帧0播种）降到 0.033，全程矫正次数 2→1。

基于 SAM3 video predictor 的多目标（多只动物）逐帧分割工具，**只需提供播种帧每个
ID 的若干正点**，其余阈值全部由播种帧自动标定；内置多层漂移/塌缩/消失自动恢复、
`last_good` 面积门防护、以及离线 ID 交换修复。不依赖任何物种专属参数，已在鱼
（7 ID）、线虫（6 ID）、小鼠（2 ID）视频上验证。

## 目录结构

```
sam3_tracking_kit_bidir/
├── sam3_track_fused_v3_bidir.py # 主入口：中间帧播种 + 双向完整矫正（推荐）
├── midseed_pick_frame.py        # 播种帧自动挑选（健康度→maxIoU→质心间距排序 + 拼图）
├── midseed_annotate_points.py   # 播种帧 prompt 点标注（交互式 / 网格读数两种模式）
├── sam3_track_fused_v3.py       # 旧版单向往返（帧0播种，仅正向矫正），作对照保留
├── sam3_track_auto_recover.py   # 播种帧自动标定 / SAM3 predictor 封装 / 单 ID 恢复
├── sam3_fused_recovery.py       # 联合恢复层（重叠 k-means 拆分、团块分配）
├── sam3_overlap_recovery.py     # 基础几何工具（IoU、质心、采点、连通域等）
├── fix_id_swaps.py              # 离线 ID 交换检测与修复（速度门控链）
├── visualize_tracking.py        # overlay 视频 + 5 张分析图
├── assets/                      # BPE 词表（自包含）
├── sam3/                        # SAM3 官方模型代码（已随包提供）
└── examples/                    # 可直接改路径运行的示例脚本
    ├── run_7fish.sh             #   鱼：帧图+points.json 已有时的最短流程
    ├── run_celegans.sh          #   线虫：同上
    ├── run_2mice.sh             #   小鼠：含视频抽帧 + 从 DLC CSV 生成 points.json 全流程
    └── visualize.sh             #   可视化
```

## 0. BIDIR 快速上手（三步）

```bash
# ① 挑播种帧：基于一版已有 mask（或任意分割结果）排序，输出 top-K 拼图
python midseed_pick_frame.py --frames-dir FRAMES --masks-dir MASKS \
  --out-prefix PREFIX --fmin 0 --fmax N-1 --stride 5 --top-k 9

# ② 标注 prompt 点：每 ID 3 个正点；无显示器用 --grid-only 生成网格图读数，
#    手写 JSON 后加 --validate 校验；有显示器直接鼠标点选
python midseed_annotate_points.py --frames-dir FRAMES --frame-idx K \
  --out points_k.json --grid-only          # 或去掉 --grid-only 进入交互模式

# ③ 双向分割（GPU）
python sam3_track_fused_v3_bidir.py FRAMES OUT_MASKS points_k.json
```

points.json 格式：`{"ann_frame_idx": K, "id_points": {"1": [[x,y]x3], ...}}`
（`ann_frame_idx` 缺省为 0，等价旧版行为）。

## 1. 环境与权重

依赖：Python 3.9+、torch（含 CUDA）、opencv-python、numpy、matplotlib，
以及 `sam3/` 所需的 hydra-core、omegaconf、timm、einops、huggingface_hub 等。

SAM3 权重 `sam3.pt`（约 3.4GB）不随包分发，来源为 HuggingFace 官方仓库 `facebook/sam3`：

```bash
hf download facebook/sam3 sam3.pt --local-dir checkpoints
# 或
python -c "from huggingface_hub import hf_hub_download as d; print(d('facebook/sam3', 'sam3.pt'))"
```

解析顺序：环境变量 `SAM3_CHECKPOINT` > `<repo>/checkpoints/sam3.pt` > modelscope 缓存
`~/.cache/modelscope/hub/models/facebook/sam3/sam3.pt`；均未命中时由 `huggingface_hub` 自动下载。

## 2. 输入格式

- **帧图目录**：`00000.jpg, 00001.jpg, ...`（按文件名中的数字排序，`.jpg/.png` 均可）
- **points.json**：首帧播种点，每个 ID 至少 1 个正点（建议 3 个：头/躯干/尾根）

```json
{
  "ann_frame_idx": 0,
  "id_points": {
    "1": [[53, 209], [51, 187], [52, 162]],
    "2": [[59, 146], [79, 163], [105, 187]]
  }
}
```

键名也接受 `sam3_mouse_points` / `mouse_points` / `worm_points`；坐标为像素 `[x, y]`。

## 3. 快速开始

```bash
export SAM3_CHECKPOINT=/path/to/sam3.pt
python sam3_track_fused_v3.py <frames_dir> <masks_out_dir> <points.json>
# 分割完成后修复 ID 交换（产物在 <masks_out_dir>_swapfix，原目录不动）
python fix_id_swaps.py <masks_out_dir>
# 可视化
python visualize_tracking.py <frames_dir> <masks_out_dir>_swapfix --out viz_out \
    --log <分割日志> --fps 30 --name animal
```

输出：每帧每 ID 一个二值 PNG（`frame_000123_id_1.png`）；控制台打印自动标定结果、
逐帧健康状态（maxIoU / vanish / oversize / 异常标记）和所有恢复事件。

关键环境变量：`SAM3_GPU_ID`、`SAM3_RECOVER_COOLDOWN`（默认 5 帧）、
`SAM3_MAX_FRAMES`（0/不设=全序列）、`SAM3_MAX_RECOVERIES`（不设则自动
`clip(n_frames//(2*cooldown), 6, 120)`）、`SAM3_FPS`。

## 4. 自动校正机制（全部基于 frame-0 标定，无物种硬编码）

frame-0 从各 ID 成功 mask 自动标定：面积中位数、体长、mask 间距、IoU 阈值、
**明暗极性**（mask 灰度中位数 < 背景 → 深色动物，反之浅色）、灰度阈值等。

传播过程中的校正层（按优先级）：

1. **early-warning**：两 ID IoU 开始升高的上升沿，用 `last_good` + 负点提前重分割
2. **相对塌缩恢复（v3 新增）**：面积 < 0.4× 健康基准、且与其他 mask 不相邻、连续 3 帧时：
   以该 ID 自身记录的在体灰度为锚（深色：anchor+20；浅色：anchor−20），
   在残留 mask 附近找动物体色的身体团块，扣除其他 ID 后取连通域，
   `full = 团块 ∪ 残留`，采正点 + 其他 ID 负点重新分割。全程不修改 SAM3 传播记忆。
3. **anomaly 恢复**：面积突增 / 质心位移异常时用 `last_good` 重提示
4. **joint 联合恢复**：两 mask 重叠塌缩时 k-means 拆分 + 团块联合分配
5. **vanish 恢复**：单 ID 消失后在运动预测位置找候选团块重播种

`last_good` 防护：只有面积落在 `[0.5, 1.5]× 健康基准` 内的 mask 才能更新
参考 mask / 面积基准 / 运动状态（防止小尾巴或大泄漏污染参考）；灰度历史始终记录，
供颜色团块锚定使用。

**离线 ID 交换修复**：重叠期重播种可能造成两个 ID 身份对调（结构性问题，增加恢复预算无法消除）。
`fix_id_swaps.py` 用门控链检测：邻近事件 → 相交锚点 → 相交前速度 → 相交后双向速度违例 →
代价比对；确认后交换两侧 mask 文件与运动状态，输出独立 `_swapfix` 目录。

## 5. 已验证结果（v3，cooldown=5，自动预算）

| 视频 | 帧×ID | 恢复次数 | ID 消失段 | ID 交换 |
|---|---|---|---|---|
| 7fish-1min | 1812×7 | 48 | 无 | 检测到并已修复 |
| celegans (6 worms) | 1250×6 | 14 | 无 | 无 |
| 2mice | 2700×2 | 3 | 无 | 无 |
| 2micenew（开发集） | 2701×2 | 15 | 无 | 无 |

## 6. 注意事项

- 不要频繁调用 SAM3 记忆清除/重生类操作（v2 方案因此导致 CUDA 上下文卡死）；
  v3 的所有恢复均通过常规 add-new-points 路径完成。
- 颜色团块恢复要求动物与背景存在灰度差；当动物灰度与背景接近且无残留锚点时会跳过
  （日志 `skip rel-collapse ...`），交由其他恢复层处理。
- 新增数据集只需准备帧图和 points.json，先跑短序列（`SAM3_MAX_FRAMES=200`）确认标定打印合理。
