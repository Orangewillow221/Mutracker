# trackanypoint

配置驱动的「任意视频」多目标关键点追踪全流程：SAM3 分割 → EloFTR 训练 → 测试集传播推理 → RMSE/HOTA 指标。
一个 project YAML 完整描述一个数据集，五个阶段既可串联也可单独执行。

## 流程概览

| 阶段 | 作用 | 关键输入 | 产物 |
|---|---|---|---|
| `segment` | SAM3 fused（播种帧近邻修复 + 双向传播）+ ID 交换修复 | 每个视频的帧目录 + 某帧 prompt 点 | 每帧每 ID 的 PNG mask（含 `masks_swapfix/`） |
| `prepare` | mask → 方形裁剪 material → 模拟验证对 → 动态生成 dataset config | 训练视频 mask | `preparation/material`、`val_pairs`、`configs/data/generated_<name>.py` |
| `train` | EloFTR 训练（质心点增广默认关闭），自动选最低 val_loss ckpt | generated dataset config | `logs/tb_logs/<name>/version_*/checkpoints/` |
| `infer` | 从某帧锚点向全视频传播关键点（距离限制/他虫遮挡/描边全部 config 化） | 测试视频 mask + 锚点 JSON + ckpt | `outputs/<name>/match/<video>/id_*/...pred.txt` |
| `eval` | 稀疏 GT 上的 RMSE（全部点/首尾点）与 HOTA | 标准 GT CSV + 预测 | `outputs/<name>/metrics/{per_video.csv,summary.json}` |

训练集/测试集由用户在 YAML 中直接给定，**项目不做任何数据划分**；标注通常只有 1 帧有关键点。

## 安装

需要两个环境：

1. **eloftr_sam3**（分割 / 训练 / 推理；CUDA + torch）
   ```bash
   conda env create -f environments/eloftr_sam3.yml
   ```
2. **sleap**（评估；sleap-io / sleap-nn / HOTA）
   ```bash
   conda create -n sleap python=3.11 -y
   conda run -n sleap pip install -r <(grep -A200 '  - pip:' environments/sleap.yml | sed 's/^      - //')
   # 或直接按 environments/sleap.yml 的 pip 清单安装
   ```

SAM3 权重 `sam3.pt` 放到 YAML 中 `segmentation.sam3_ckpt` 指向的位置
（默认 `checkpoints/sam3.pt`，约 3.4GB；从内部模型发布处下载）。

## 快速开始

```bash
# 1. 复制模板填写自己的视频
cp configs/project_template.yaml configs/my_video.yaml

# 2. 全流程
python run_pipeline.py --config configs/my_video.yaml --stage all --gpus 0

# 3. 也可分阶段执行 / 只跑某个视频
python run_pipeline.py --config configs/my_video.yaml --stage segment --gpus 0,1
python run_pipeline.py --config configs/my_video.yaml --stage infer --only test1 --gpus 0

# 评估环境解释器（默认用当前 python；sleap 独立环境时）
TAP_PYTHON_SLEAP=/path/to/envs/sleap/bin/python \
  python run_pipeline.py --config configs/my_video.yaml --stage eval
```

已完成的分割/推理目录自动跳过；阶段断点在 `outputs/<name>/.markers/`，删除对应 `.done` 可重跑该阶段。

## 输入文件格式

路径可写绝对路径；`./`、`../` 开头相对 YAML 目录解析，其余相对仓库根。

**训练视频**需要：帧目录（图片按文件名排序）+ SAM3 prompt JSON：

```json
{
  "ann_frame_idx": 40,
  "id_points": {"1": [[x, y], [x, y], [x, y]], "2": [[...]]}
}
```

**测试视频**需要：帧目录 + 锚点 JSON（预测起始帧与点）+ GT CSV：

锚点 JSON：
```json
{"frame": 0, "id_points": {"1": [[x, y], [x, y], [x, y]]}}
```

GT CSV（稀疏：只在有标注的帧出现；缺失关键点直接缺席；`kp` 为 0-based）：
```csv
frame,id,kp,x,y
0,1,0,176.12,105.54
0,1,1,172.90,138.72
10,1,0,178.01,106.10
```

历史格式转换工具：

```bash
# 历史锚点串 "1:(x,y),..;2:.." -> 标准锚点 JSON
python scripts/convert_inputs.py anchor anchor_seq1.txt seq1_anchor.json

# DLC 多动物 csv（pointK/ID 列名，10× 采样） -> 标准 GT CSV
python scripts/convert_inputs.py gt 1.csv seq1_gt.csv --frame-step 10 --only-even

# DLC csv 的某标注帧 -> SAM3 prompt JSON
python scripts/convert_inputs.py prompt 1.csv seq2_prompt.json --dlc-frame 0
```

## 关键配置（inference 段）

| 字段 | 默认 | 说明 |
|---|---|---|
| `search_radius_px` | `auto` | 距离限制（像素）。`auto`（默认/缺省）= 相邻帧质心位移 p99.9 × 乘数，换算到 832 推理空间并缓存于 `outputs/<name>/auto_search_radius.json`；数值 = 固定像素；`0`/`null` = 不限制。约束同时替换 coarse 与 fine matching |
| `search_radius_auto_multiplier` | `2` | auto 半径乘数；环境变量 `TAP_AUTO_RADIUS_MULT` 优先（便于扫描实验） |
| `blackout_other_ids` | `true` | 是否遮挡其他目标 |
| `other_id_fill` | `bg_mean` | 遮挡填充：`bg_mean`/`zero` |
| `draw_edge` | `true` | 是否绘制 mask 轮廓描边 |
| `edge_width` | `1` | 描边宽度（px） |
| `maskB_dilate` | `6` | maskB 膨胀半径 |
| `thr` / `step` | `0.1` / `1` | 匹配阈值 / 帧步长 |
| `always_return` | `true` | 无匹配也返回最近候选 |
| `ckpt` | `best` | `best`（自动最低 val_loss）或 `.ckpt` 路径 |
| `centroid_dot.enabled` | `false` | 质心点增广分支，代码保留，发布方法默认关闭 |

`segmentation.near_iou`（播种帧近邻修复阈值，`null` 关闭）、`segmentation.bidir`（双向传播）、
`preparation.pad`、`training.epochs/batch_size/seed`、`evaluation.keypoints_per_id` 等均在 YAML 中配置。

## 目录

```
run_pipeline.py            唯一入口
tap/                       配置加载、格式转换、五阶段编排
configs/                   project YAML（project_template.yaml 模板、project_zzzworm.yaml 示例）
segmentation/sam3_kit/     SAM3 fused 双向追踪（vendored）
preparation/               mask→material、模拟 val 对脚本（vendored）
inference/                 EloFTR 锚点传播脚本（vendored）
evaluation/                标准 GT 适配层 + RMSE/HOTA 指标库
src/ configs/loftr/        EloFTR 模型代码与训练配置（vendored）
scripts/convert_inputs.py  历史格式转换器
environments/              两个环境的依赖规格
outputs/<name>/            所有运行产物（git 忽略）
```

## 内置示例

`configs/project_zzzworm.yaml` 为 6 目标线虫数据集的复现配置（5 个视频，帧0锚点，
GT 为偶数 10× 采样帧）；其标准输入在 `configs/zzzworm_inputs/`，帧/权重路径按本机环境修改。
