# Mutracker

> [English](README.md) | **中文**

配置驱动的「任意视频」多目标关键点追踪全流程：SAM3 分割 → EloFTR 训练 → 测试集传播推理 → RMSE/HOTA 指标。
一个 project YAML 完整描述一个数据集，五个阶段既可串联也可单独执行。

**首推用法是网页 GUI**，详见 [WEB_GUIDE.md](WEB_GUIDE.md)（英文）/ [WEB_GUIDE_CN.md](WEB_GUIDE_CN.md)（中文）；
命令行流程（`run_pipeline.py`）作为高级/脚本化用法保留，见末尾[附录](#附录命令行用法高级)。

## 目录

1. [流程概览](#流程概览)
2. [环境安装](#环境安装)
3. [输入文件格式](#输入文件格式)
4. [用法：网页 GUI（推荐）](#用法网页-gui推荐)
5. [训练完成后如何推理不同视频](#训练完成后如何推理不同视频)
6. [加速开关：稀疏 coarse matching](#加速开关稀疏-coarse-matching)
7. [关键配置（inference 段）](#关键配置inference-段)
8. [断点、重跑与排错](#断点重跑与排错)
9. [GPU 与多卡用法](#gpu-与多卡用法)
10. [目录结构](#目录结构)
11. [内置示例](#内置示例)
12. [附录：命令行用法（高级）](#附录命令行用法高级)

## 流程概览

| 阶段 | 命令 | 作用 | 关键输入 | 主要产物 |
|---|---|---|---|---|
| `segment` | `--stage segment` | SAM3 fused（播种帧近邻修复 + 双向传播）+ ID 交换修复 | 每个视频的帧目录 + prompt JSON | `outputs/<name>/segmentation/<video>/masks*/` |
| `prepare` | `--stage prepare` | mask → 方形裁剪 material → 模拟验证对 → 生成 dataset config | 训练视频 mask | `outputs/<name>/preparation/`、`configs/data/generated_<name>.py` |
| `train` | `--stage train` | EloFTR 训练（质心点增广默认关闭），每 epoch 存 ckpt | generated dataset config | `logs/tb_logs/<exp_name>/version_*/checkpoints/` |
| `infer` | `--stage infer` | 从锚点帧向全视频双向传播关键点（前后两个方向；距离限制/他虫遮挡/描边全部 config 化） | 测试视频 mask + anchor JSON + ckpt | `outputs/<name>/match*/<video>/id_*/...pred.txt` |
| `eval` | `--stage eval` | 稀疏 GT 上的 RMSE 与 HOTA | GT CSV + 预测 | `outputs/<name>/metrics*/{per_video.csv,summary.json}` |
| `cycle` | `--stage cycle` | 循环一致性遮挡检测：反向匹配回锚点，回投距离 > `inference.cycle_thr` 判为遮挡 | 预测 + mask + ckpt | 同目录 `*_cycle.txt` sidecar（不改 pred） |
| `smooth` | `--stage smooth` | 轨迹平滑：despike 去尖峰 + 自适应高斯（身体 σ=5、尾部 σ=2.5）（链式空间平滑默认关闭，可在设置页勾选开启）；推理结束后自动执行 | 预测 | `outputs/<name>/match*/<video>_smooth/`（不改 pred） |

训练集/测试集由用户在 YAML 中直接给定，**项目不做任何数据划分**；标注通常只有 1 帧有关键点。

产物按变体隔离：默认「原版 + RepVGG」（`model_config: eloftr_full` + `backbone: repvgg`）用 `match/`、`metrics/`、实验名 `<name>`；
其余组合（加速版 `eloftr_full_sparse`、HRNet `backbone: hrnet`）追加后缀，用 `match_<变体>/`、`metrics_<变体>/`、实验名 `<name>_<变体>`。

## 环境安装

### 获取代码

只克隆代码分支（约 3–6MB；站点源码与演示视频在独立的 `gh-pages` 分支，默认 `git clone` 会一并拉取，运行本项目不需要）：

```bash
git clone --single-branch --branch main https://github.com/Orangewillow221/Mutracker.git
cd Mutracker
```

需要两个 conda 环境（评估另需一个 `sleap`），**按阶段分工**：

| 环境 | Python | 用途 | 阶段 |
|---|---|---|---|
| `mutracker` | 3.8 | SAM3 分割 / EloFTR 训练 / 传播推理 / 遮挡检测（CUDA + torch） | segment、prepare、train、infer、correct、cycle |
| `mutracker_web` | 3.12 | Web 服务（FastAPI + uvicorn + cv2，**不含 torch**） | GUI 服务进程与分割预览渲染 |
| `sleap` | 3.11 | 指标评估（sleap-io / sleap-nn / HOTA） | eval |

```bash
# 1) 主环境：Python 3.8 + torch 2.4.1/cu121 + SAM3
conda env create -f environments/mutracker.yml

# 2) Web 服务环境：不需要 torch；服务进程内用 cv2 渲染叠加图，必须安装 cv2
conda env create -f environments/mutracker_web.yml

# 3) 评估环境
conda create -n sleap python=3.11 -y
conda run -n sleap pip install -r <(grep -A200 '  - pip:' environments/sleap.yml | sed 's/^      - //')
# 或直接按 environments/sleap.yml 的 pip 清单安装
```

Web 服务必须先激活 `mutracker_web` 环境再启动（换成没有 cv2 的环境，分割预览会 500）。
**不要用绝对路径的 python 直接启动**：服务要靠 conda 注入的环境变量才能发现流水线环境 `mutracker`：

```bash
cd /path/to/Mutracker
conda activate mutracker_web
python -m tap_web --host 0.0.0.0 --port 8899
```

评估阶段以子进程调用 `evaluation/run_eval.py`，解释器由环境变量 `TAP_PYTHON_SLEAP` 指定（默认 = 当前 python）。
因此**最省事的做法**：用 `mutracker` 跑前四阶段，并在跑 eval 时指定 sleap 环境：

```bash
TAP_PYTHON_SLEAP=/path/to/envs/sleap/bin/python \
  python run_pipeline.py --config configs/my_video.yaml --stage eval
```

权重：
- SAM3 权重（`sam3.pt`，约 3.4GB）**不随仓库分发**，从 HuggingFace 官方仓库 `facebook/sam3` 获取：

  ```bash
  # 方式 A：官方 CLI（新版为 hf，旧版为 huggingface-cli）
  hf download facebook/sam3 sam3.pt --local-dir checkpoints

  # 方式 B：直接用 Python（不依赖 CLI 版本）
  python -c "from huggingface_hub import hf_hub_download as d; print(d('facebook/sam3', 'sam3.pt'))"
  ```

  放到 `checkpoints/sam3.pt`（即 YAML 中 `segmentation.sam3_ckpt` 的默认值）。
  加载顺序：`SAM3_CHECKPOINT` 环境变量 > `<repo>/checkpoints/sam3.pt` > `~/.cache/modelscope/hub/models/facebook/sam3/sam3.pt`；
  三者都没有且调用处未指定路径时，会自动通过 `huggingface_hub` 下载到 HF 缓存。GUI 可在设置页直接填权重路径。
- HRNet backbone（`training.backbone: hrnet`）的 ImageNet 预训练权重按此顺序查找：
  环境变量 `ELOFTR_HRNET_CKPT` > HuggingFace 缓存 > timm 自动下载。

## 输入文件格式

路径可写绝对路径；`./`、`../` 开头相对 YAML 目录解析，其余相对仓库根。

**训练视频**需要：帧目录（图片按文件名排序）+ SAM3 prompt JSON：

```json
{
  "ann_frame_idx": 40,
  "id_points": {"1": [[x, y], [x, y], [x, y]], "2": [[...]]}
}
```

**测试视频**需要：帧目录 + 锚点 JSON +（评估用的）GT CSV；
**若要为测试视频生成 mask，还需要它自己的 prompt JSON**（见「训练完成后如何推理不同视频」）：

锚点 JSON：
```json
{"frame": 0, "id_points": {"1": [[x, y], [x, y], [x, y]]}}
```

GT CSV（稀疏：只在有标注的帧出现；缺失关键点直接缺席——留空或整行不写；`kp` 为 0-based）：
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

## 用法：网页 GUI（推荐）

μTracker 的首推用法是**网页 GUI**：它把五阶段流程（分割 → 准备 → 训练 → 推理 → 评估）封装在浏览器界面里，
导入视频、标注 prompt 点、启动各阶段、查看实时进度、检查轨迹、渲染视频——都无需手改配置或敲命令。

**完整分步教程 → [WEB_GUIDE.md](WEB_GUIDE.md)**（中文：[WEB_GUIDE_CN.md](WEB_GUIDE_CN.md)）。

最快上手：
1. 安装环境并下载 SAM3 权重（见[环境安装](#环境安装)）。
2. 启动服务：
   ```bash
   conda activate mutracker_web
   python -m tap_web --host 0.0.0.0 --port 8899
   ```
3. 打开页面，创建项目，按界面提示操作即可。

网页后端运行的就是[流程概览](#流程概览)中列出的同一套 `run_pipeline.py` 阶段；
需要脚本化、批量运行或调试时，可使用末尾[附录](#附录命令行用法高级)中的命令行接口。

## 训练完成后如何推理不同视频

关键点：**推理与训练解耦**——权重按「数据集名 `dataset.name` + `training.model_config`」定位，
推理时只要把新视频加进**同一个 project YAML** 的 `test_videos`，就会自动复用这套权重，无需重训。

### 场景 A：给训练好的项目加一个新测试视频

1. **把新视频写进 `test_videos`**（`dataset.name` 不变）。测试视频除 `frames` / `anchor_points` / `anchor_frame`
   外，**还要给它 `prompt_points`**，因为 segment 要给它生成 mask：

   ```yaml
   test_videos:
     - name: newvid
       frames: /data/newvid/frames
       prompt_points: ./inputs/newvid_prompt.json   # 给它做 mask（必需）
       anchor_points: ./inputs/newvid_anchor.json   # EloFTR 传播起始点
       anchor_frame: 0
       gt: ./inputs/newvid_gt.csv                   # 评估用；想先看轨迹可省略
   ```
   这三个文件可用 `scripts/convert_inputs.py` 准备（见「输入文件格式」）。

2. **只给这个新视频分割**（不会重跑已有视频）：
   ```bash
   python run_pipeline.py --config configs/my_video.yaml --stage segment --only newvid --gpus 3
   ```
   带 `--only` 时不会写阶段级 `.done` 标记，不影响项目整体状态。

3. **推理这个新视频**（自动用已训练的 best ckpt）：
   ```bash
   python run_pipeline.py --config configs/my_video.yaml --stage infer --only newvid --gpus 3
   ```

4. **评估**（如果给了 gt）：
   ```bash
   TAP_PYTHON_SLEAP=/path/to/envs/sleap/bin/python \
     python run_pipeline.py --config configs/my_video.yaml --stage eval --only newvid
   ```

### 场景 B：用另一个项目训练出的权重推理

把推理权重显式指过去，并保证模型结构一致：

```yaml
inference:
  ckpt: /abs/path/to/logs/tb_logs/<other_exp>/version_0/checkpoints/epoch=..._val_loss=....ckpt
  model_config: eloftr_full        # 必须与产出该 ckpt 的训练结构一致
```

然后照常 `--stage segment/infer --only <video>`。若新视频属于一个全新数据集，建议**另建一个 YAML**
（新的 `dataset.name`，只放该视频为 `test_videos`，`train_videos` 至少放一个真实视频占位），
并把 `ckpt` / `model_config` 指向上面的路径，避免与旧数据集产物互相覆盖。

### 场景 C：换 backbone 变体推理（同一项目跑两套结构）

```yaml
training:
  backbone: hrnet            # repvgg（默认）| hrnet；训练才用，已训练则不必改
inference: {}                # model_config 留空 = 继承训练
```

backbone 会自动把产物分到 `match_eloftr_hrnet_pretrained/`、`metrics_eloftr_hrnet_pretrained/`，
不会覆盖默认 RepVGG 的结果。它和匹配方式（`model_config`）正交，可任意组合：
`hrnet` + `eloftr_full_sparse` 对应 `configs/loftr/eloftr_full_sparse_hrnet.py`。

## 加速开关：稀疏 coarse matching

`LOFTR.COARSE.SPARSE_QUERY` 控制 coarse matching 实现，两套代码共存、按配置选择：

| 取值 | 实现 | 行为 |
|---|---|---|
| `false`（默认） | `coarse_matching.py` | 原版稠密 `[N, L, S]` dual-softmax |
| `true` | `coarse_matching_sparse.py` | 只算 GT query 行的 `[K, S]`，列 softmax 分母仍覆盖全部 L 行（与稠密版数学等价） |

切换方式（二选一）：

```yaml
# 推荐：项目 YAML 中把模型配置换成加速版
training:
  model_config: eloftr_full_sparse     # = configs/loftr/eloftr_full_sparse.py
inference:
  model_config: eloftr_full_sparse     # 缺省继承 training.model_config
```

```python
# 或在任意 model config 里直接打开
cfg.LOFTR.COARSE.SPARSE_QUERY = True
```

要点：

- **训练与推理保持同一套**：`inference.model_config` 缺省继承 `training.model_config`，所以训练选了加速版，推理会自动用加速版（反之亦然）。建议两边始终一致：虽然两版数学等价、ckpt 可互载（见下条），混用时数值路径不同，会在 conf 与最终指标上引入微小差异，影响实验对比口径。
- **权重互通**：两版只差匹配计算路径，没有可学习参数差异，ckpt 可直接互用；推理时也可用加速版加载原版训练的权重。
- 加速版推理只对给定锚点关键点（query 行）计算相似度，与追踪任务需求的输出完全一致，不会丢失信息。
- 同步生效的模块：coarse/fine matcher、coarse/fine supervision、loss 的稀疏切片；`SPARSE_QUERY` 是唯一开关，不要只改其中一处。
- 稀疏版在 `K` 远小于 `L` 时收益最大（6worm：K≈18–168 vs L=10816），实测同显存预算下吞吐约 2×。
- 空间约束推理会自动选用配套实现（`*_constrained_sparse.py`），无需额外配置。

## 关键配置（inference 段）

| 字段 | 默认 | 说明 |
|---|---|---|
| `search_radius_px` | `0` | 距离限制（像素）。默认 `0`/`null` = 不限制；`auto` = 相邻帧质心位移 p99.9 × 乘数，换算到 832 推理空间并缓存于 `outputs/<name>/auto_search_radius.json`；数值 = 固定像素。约束同时替换 coarse 与 fine matching |
| `search_radius_auto_multiplier` | `2` | auto 半径乘数；环境变量 `TAP_AUTO_RADIUS_MULT` 优先（便于扫描实验） |
| `blackout_other_ids` | `true` | 是否遮挡其他目标 |
| `other_id_fill` | `bg_image` | 遮挡填充：`bg_image`（用 prepare 提取的纯净背景逐像素填充，与训练一致，缺失自动回退 `bg_mean`）/`bg_mean`/`black` |
| `draw_edge` | `true` | 是否绘制 mask 轮廓描边（训练、推理、遮挡检测共用） |
| `edge_width` | `2` | 描边宽度（px，832 空间；训练/推理/评估渲染共用此参数） |
| `maskB_dilate` | `6` | maskB 膨胀半径 |
| `thr` / `step` | `0.1` / `1` | 匹配阈值 / 帧步长 |
| `always_return` | `true` | 无匹配也返回最近候选 |
| `ckpt` | `best` | `best`（自动最低 val_loss）或 `.ckpt` 路径 |
| `model_config` | 继承 `training` | 推理模型结构，必须与 ckpt 一致 |
| `centroid_dot.enabled` | `false` | 质心点增广分支，代码保留，发布方法默认关闭 |

其他在 YAML 中配置：`segmentation.near_iou`（播种帧近邻修复阈值，`null` 关闭）、`segmentation.bidir`（双向传播）、
`preparation.pad` / `workers` / `val_pairs` / `val_seed`、`training.epochs` / `batch_size` / `seed` / `model_config`、
`evaluation.keypoints_per_id` / `keypoint_names` / `metrics`。

## 断点、重跑与排错

**断点机制**：`outputs/<name>/.markers/` 下的 `<stage>_<fingerprint>.done`。fingerprint 是对该阶段相关配置段
（`segment`→`segmentation`、`prepare`→`preparation`、`train`→`training`，外加 `ids` 与 `name`）算出的 8 位 hash；
**改了配置，指纹变化，旧标记自动失效**，阶段会重跑。

**重跑某阶段**：

| 目的 | 做法 |
|---|---|
| 只重跑某阶段 | 删 `outputs/<name>/.markers/<stage>_<fp>.done` |
| 只重跑某视频的分割 | 删 `outputs/<name>/segmentation/<video>/` |
| 只重跑某视频的推理 | 删 `outputs/<name>/match*/<video>/` |
| 连素材一起重建 | 删 `outputs/<name>/preparation/` 与 `.markers/prepare_*.done` |

**常见问题**：

- 启动即打印 `[INPUT] ...` 并退出 2 → 按提示补齐缺失的 `frames`/JSON/CSV/SAM3 权重。
- `train` 报「缺少 generated_<name>.py」→ 先跑 `prepare`。
- `infer` 报 ckpt 找不到 → 该实验还没训练，或 `exp_name`/`model_config` 不匹配；用 `ckpt: <具体路径>` 兜底。
- `infer` 报模型配置不存在 → `model_config` 拼错，或 `configs/loftr/<name>.py` 没有该变体。
- `eval` 报缺 sleap 依赖 → 设 `TAP_PYTHON_SLEAP` 指向 sleap 环境。
- `eval` 报「缺少预测目录」→ 先跑对应视频的 `infer`。

## GPU 与多卡用法

| 阶段 | `--gpus` 语义 |
|---|---|
| `segment` | 取**第一个**值设为 `CUDA_VISIBLE_DEVICES`，`SAM3_GPU_ID=0`（逻辑卡）。如 `--gpus 3` 用物理卡 3 |
| `train` | 全部分配给 `CUDA_VISIBLE_DEVICES`，卡数即 `--gpus` 个数，走 DDP（如 `--gpus 0,1` 双卡） |
| `infer` | 逐个作为**物理卡号**传给推理脚本（`--gpu_id`），多个测试视频按顺序轮询分配（如 `--gpus 4,5,6,7`） |
| `eval` | CPU 侧计算；用哪个 python 由 `TAP_PYTHON_SLEAP` 决定 |

**推理排坑**：推理脚本内部会按 `--gpu_id` 自行设置 `CUDA_VISIBLE_DEVICES`。若你在 shell 里已经预设了
`CUDA_VISIBLE_DEVICES`，会与脚本内部设置冲突、导致所有进程挤到同一张卡。**请直接用 `--gpus` 指定物理卡，
不要在 shell 里预设 `CUDA_VISIBLE_DEVICES` 跑 infer**（`segment`/`train` 由阶段脚本自己设置，同样不要重复预设）。

## 目录结构

```
run_pipeline.py            唯一入口
tap/                       配置加载、格式转换、五阶段编排
  config.py                ProjectConfig（YAML 解析、路径解析、变体/目录命名）
  formats.py               稀疏格式（prompt/anchor JSON、GT CSV）读写与历史格式转换
  stages/                  segment / prepare / train / infer / eval 五个阶段实现
configs/                   project YAML（project_template.yaml 模板、project_zzzworm.yaml 示例）
  loftr/                   模型配置（eloftr_full=原版, eloftr_full_sparse=加速版, *_hrnet=HRNet backbone）
  data/                    数据集索引配置（generated_<name>.py 由 prepare 自动生成）
segmentation/sam3_kit/     SAM3 fused 双向追踪 + ID 交换修复（vendored）
preparation/               mask→material、背景提取、val 对生成（vendored）
inference/                 EloFTR 锚点传播脚本（vendored）
evaluation/                标准 GT 适配层 + RMSE/HOTA 指标库（metrics_lib/）
  run_eval.py              评估 CLI（在 sleap 环境运行）
src/                       EloFTR 模型代码（vendored）
train.py                   EloFTR 训练入口
scripts/convert_inputs.py  历史格式转换器
environments/              两个环境的依赖规格
outputs/<name>/            运行产物（git 忽略）：segmentation/、preparation/、match*/、metrics*/、.markers/
logs/tb_logs/              训练 ckpt 与 TensorBoard 日志（git 忽略）
```

## 内置示例

仓库自带若干模板配置，展示真实数据集的完整写法：

- `configs/project_zzzworm.yaml`：6 目标线虫数据集（5 个视频，帧 0 锚点，GT 为偶数 10× 采样帧）
- `configs/project_7worm.yaml` / `project_7worm_hrnet.yaml`：7 目标数据集，含 HRNet backbone 变体
- `videos/demo_3mice_raw_32.79-46.73s.mp4`：官方 demo 素材（3 只小鼠视频），可直接在 GUI 第 1 步「从视频文件导入」中使用

除官方 demo 视频外，**输入文件（帧目录、prompt/anchor JSON、GT CSV）与模型权重不随仓库分发**，请按「输入文件格式」自行准备，
再把 YAML 里的路径改成自己的；首次使用建议从 `configs/project_template.yaml` 复制起步（GUI 用法见[用法](#用法网页-gui推荐)，命令行见[附录](#附录命令行用法高级)）。
## 附录：命令行用法（高级）

网页 GUI 是推荐用法，但每个阶段也都可以通过命令行 `run_pipeline.py` 驱动——这正是 GUI 内部调用的入口，
适合脚本化、批量运行或调试。正常流程请见[用法：网页 GUI](#用法网页-gui推荐)和 [WEB_GUIDE.md](WEB_GUIDE.md)。

### 快速开始

```bash
# 1. 复制模板填写自己的视频
cp configs/project_template.yaml configs/my_video.yaml

# 2. 全流程（单卡）
python run_pipeline.py --config configs/my_video.yaml --stage all --gpus 0

# 3. 也可分阶段执行 / 只跑某个视频
python run_pipeline.py --config configs/my_video.yaml --stage segment --gpus 0,1
python run_pipeline.py --config configs/my_video.yaml --stage infer --only test1 --gpus 0

# 4. 评估环境解释器（默认用当前 python；sleap 独立环境时）
TAP_PYTHON_SLEAP=/path/to/envs/sleap/bin/python \
  python run_pipeline.py --config configs/my_video.yaml --stage eval
```

`--stage all` 会按 `segment → prepare → train → infer → eval` 顺序执行。已完成的分割/推理目录自动跳过；
`infer` 结束后会先做轨迹平滑（`smooth`，另写 `<video>_smooth`、原始预测不动），再做遮挡检测（`cycle`）；
需要单独重跑时显式 `--stage cycle` / `--stage smooth`。
阶段断点在 `outputs/<name>/.markers/`，删除对应 `.done` 可重跑该阶段（详见「断点、重跑与排错」）。

### 分阶段详解

前置：`run_pipeline.py` 启动时会先跑 `validate_inputs(stage)`——**按阶段**检查真正需要的输入，
缺失会打印 `[INPUT] ...` 并以退出码 2 结束。对应关系：`segment` 要 `frames` + `prompt_points` + SAM3 权重；
`prepare` 要 `frames`；`infer` 要 `frames` + `anchor_points`；`eval` 要 `gt`；
`correct` 要 `frames`（以及已存在的 masks）；`train` 不额外检查。
所以可以先跑完分割、之后再标注 anchor 做推理；`--stage all` 才会要求全部输入齐备。
下面每节给出：**命令 → 内部做了什么 → 产物 → 如何检查 → 跳过/重跑**。

#### 1) `segment` —— SAM3 分割

```bash
python run_pipeline.py --config configs/my_video.yaml --stage segment --gpus 0
```

- **内部**：对 `train_videos + test_videos` 中**每个**视频，用它的 prompt JSON（`ann_frame_idx` 播种帧 + `id_points` 正点）
  运行 `segmentation/sam3_kit/sam3_track_fused_v3_bidir.py`（`bidir=true` 时播种帧向两侧传播），
  产出每帧每 ID 的 PNG mask；随后运行 `fix_id_swaps.py` 做身份交换修复。
  阶段脚本拼装的环境变量：`SAM3_CHECKPOINT`、`CUDA_VISIBLE_DEVICES=<--gpus 第一个>`、`SAM3_GPU_ID=0`；
  近邻修复阈值走 `segmentation.near_iou`（`null` 关闭）。
- **产物**：
  - `outputs/<name>/segmentation/<video>/masks/frame_<FRAME>_id_<ID>.png`
  - `outputs/<name>/segmentation/<video>/masks_swapfix/`（修复后；后续阶段优先用它）
  - 日志：`.../<video>/segment.log`、`.../<video>/swapfix.log`
- **检查**：`ls outputs/<name>/segmentation/<video>/masks | wc -l` 应≈该视频帧数×ID 数；抽几帧叠 mask 肉眼核对。
- **跳过/重跑**：目录已有 `*.png` 即跳过该视频；删除该目录重跑。
  **每个视频（含测试视频）都必须提供 prompt JSON**——否则 SAM3 无法播种。
  （zzzworm 里测试视频没写 prompt 也能跑，是因为它与训练视频同名、共用同一份 `masks`，直接命中了跳过逻辑。）

#### 2) `prepare` —— 造训练素材

```bash
python run_pipeline.py --config configs/my_video.yaml --stage prepare
```

- **内部**（只用训练视频）：
  1. `prepare_multimouse_from_sam3.py` 把「帧 + mask」裁成方形素材对 → `preparation/material/`
     （帧级并行，`preparation.workers` 控制进程数，**默认/0 = 自动**（CPU 核数一半，最多 8）；每帧只解码一次整帧图供所有 ID 复用）；
  2. `extract_background.py` 跨全部训练视频提取一张纯净背景 `material/background/background.jpg`（同一背景假设）；
  3. `flatten_multimouse_material.py` 做 holdout（`--holdout_per_id 8`）→ `preparation/valsrc/`；
  4. `generate_val_set.py` 按 `val_seed` 生成 `val_pairs` 个模拟验证对 → `preparation/val_pairs/`；
  5. 写 `configs/data/generated_<name>.py`（MegaDepth 风格，指向 material 与 val_pairs 的**绝对路径**）。
- **产物**：`outputs/<name>/preparation/{material,valsrc,val_pairs}/`、`configs/data/generated_<name>.py`，
  日志 `prepare_<video>.log`、`extract_background.log`、`flatten.log`、`genval.log`。
- **检查**：`ls outputs/<name>/preparation/material | wc -l` 有素材对；`val_pairs/` 有 200 个样本；
  `cat configs/data/generated_<name>.py` 路径正确。
- **跳过/重跑**：指纹 `.done` 存在即跳过；删除 `outputs/<name>/preparation/` 与 `.markers/prepare_*.done` 重跑。
  改 `preparation.pad` / `val_pairs` / `val_seed` 会触发指纹变化自动重跑（`workers` 只影响速度，不触发）。
  （`--only <video>` 只重做该视频素材，不重新生成 val/config。）

#### 3) `train` —— EloFTR 训练

```bash
python run_pipeline.py --config configs/my_video.yaml --stage train --gpus 0,1
```

- **内部**：`train.py <generated_config> configs/loftr/<model_config>.py --exp_name=<exp_name> ...`；
  多卡时通过 `CUDA_VISIBLE_DEVICES=<--gpus>` 走 DDP；`ELOFTR_DRAW_CENTROID_DOT=0`（发布方法不含质心点增广）；
  epochs/batch/seed 来自 `training` 段。每 epoch 存 ckpt（文件名内含 `val_loss=`）。
- **产物**：`logs/tb_logs/<exp_name>/version_*/checkpoints/epoch=*-val_loss=*.ckpt`，日志 `outputs/<name>/train.log`。
  `exp_name` = `<name>`（RepVGG）或 `<name>_<model_config>`（其他变体）。
- **检查**：看训练日志 / TensorBoard 的 val_loss 曲线；确认 ckpt 目录在增长。
- **跳过/重跑**：指纹 `.done` 存在即跳过。`--only` 对 train 无效（会被忽略并提示）。
  重训：删 `.markers/train_*.done`，或改 `training` 段触发指纹变化。
- 不用 `--stage all` 时，train 要求 `configs/data/generated_<name>.py` 已存在，否则报「缺少 ...，请先运行 prepare 阶段」。

#### 4) `infer` —— 传播推理

```bash
python run_pipeline.py --config configs/my_video.yaml --stage infer --gpus 0
python run_pipeline.py --config configs/my_video.yaml --stage infer --only test1 --gpus 2
```

- **内部**：对每个测试视频，从它的 `anchor_points`（`anchor_frame` + `id_points`）出发，
  用 `inference/multimouse_match_anchor_to_all_frames.py` 逐帧链式匹配，把关键点传播到全视频：
  锚点帧之后按正序、之前按倒序各跑一趟（反向日志为 `<video>.backward.log`），锚点帧本身不写 frameB；
  已有预测会按方向检测，只补跑缺失的方向；
  依赖该测试视频的 mask（描边 + 他虫遮挡）。**ckpt 由 `inference.ckpt` 决定**：
  `best` = 在 `logs/tb_logs/<exp_name>` 下自动选 val_loss 最低的 ckpt；也可填具体 `.ckpt` 路径（绝对路径或相对仓库根）。
  模型结构取 `inference.model_config`（缺省继承 `training.model_config`），两者必须一致。
  距离限制由 `search_radius_px` 控制，默认 `0`（关闭；`auto` 会依据测试视频 mask 质心相邻帧位移
  p99.9 × 乘数自动算，结果缓存于 `outputs/<name>/auto_search_radius.json`）。
- **产物**：`outputs/<name>/match[variant]/<video>/id_<KK>/frameB_<FRAME>_id_<KK>_pred.txt`
  （每个文件 K 行为该 ID 的 K 个关键点坐标），日志 `.../<video>.log`。
- **检查**：`ls .../<video>/id_01 | wc -l` 应≈该视频帧数；抽帧叠图看轨迹是否连续。
- **跳过/重跑**：目录内已有 `id_*/frameB_*_pred.txt` 即跳过该视频；删除该视频目录重跑。
  多个测试视频会按 `--gpus` 轮询分配到不同卡。

#### 5) `eval` —— 指标

```bash
TAP_PYTHON_SLEAP=/path/to/envs/sleap/bin/python \
  python run_pipeline.py --config configs/my_video.yaml --stage eval
# 也可单独调 CLI：
TAP_PYTHON_SLEAP=... python evaluation/run_eval.py --config configs/my_video.yaml --stddev 0.1
```

- **内部**：`evaluation/run_eval.py` 读 project config，对每个**提供了 gt** 的测试视频：
  把稀疏 GT CSV 与预测（锚点帧取 anchor JSON 给定点，其余帧读 `pred.txt`）转成 sleap `Labels`，
  匈牙利重匹配后计算：
  - `rmse_all`：全部关键点 RMSE
  - `rmse_endpoints`：首/尾关键点 RMSE
  - `hota_all` / `hota_endpoints`：keypoint-HOTA（`--stddev` 为 OKS 的 σ，默认 0.1）
  汇总给出等权均值、帧加权均值，以及把所有视频合起来重匹配的 combined HOTA。
- **产物**：`outputs/<name>/metrics[variant]/{per_video.csv,summary.json}`，日志 `outputs/<name>/eval.log`。
- **检查**：终端逐视频打印 RMSE/HOTA，末尾打印 `SUMMARY`。
- 未提供 `gt` 的测试视频会被跳过（`[skip] <video> 未提供 gt`）；没有可评估视频时退出码 1。
