# trackanypoint Web 使用说明

## 一、前置环境

### 硬件

| 项目 | 要求 |
|---|---|
| GPU | 分割 / 训练 / 推理都需要 NVIDIA GPU（CUDA 12.1+）；显存 ≥ 24GB 可跑完整训练 |
| CPU | 4 核以上（分割是逐帧串行，训练 DDP 多卡需要更高带宽） |
| 内存 | ≥ 32GB 可跑短序列；万帧级长视频分割会涨到 **~180GB**（帧缓存 fp16 约 6MB/帧，mem 增长是线性的，务必确认机器余量） |
| 存储 | 建议放数据盘。**不要往根分区 `/` 写任何东西**，Chromium 临时文件、pip 缓存等一律落到数据盘 |

### 软件

- Python ≥ 3.10
- CUDA Toolkit 12.1+ / PyTorch 带 CUDA 轮子
- ffmpeg（可选，视频导入抽帧用）：`apt install ffmpeg`
- 浏览器：Chrome / Edge / Firefox（最近版即可）

### Python 依赖

Web 服务自身依赖很轻，流水线阶段另外需要 torch + SAM3：

| 模块 | 用途 | 属于 |
|---|---|---|
| fastapi / uvicorn | Web 后端 | Web |
| pyyaml | project.yaml 读写 | Web |
| numpy | 数值计算 | Web |
| opencv-python-headless | 分割预览叠加图渲染（在服务进程内跑，必须有） | Web |
| requests | 健康检查等 | Web |
| torch (≥2.1, CUDA) | 分割 / 训练 / 推理 | **流水线 env** |
| sam3 | SAM3 分割 | **流水线 env** |
| opencv-python | 分割 / 推理 / 轨迹视频渲染 | **流水线 env** |
| tensorboard / tensorboardX | 训练日志 + 曲线读取 | **流水线 env** |

推荐两个 conda env（分开更干净：Web 环境不需要 torch，流水线环境不装 Web 依赖）。权威安装方式见仓库 `README.md` 的「环境安装」小节，两个环境的依赖都固化在 `environments/*.yml`：

```bash
# 1) 流水线 env（Python 3.8 + torch 2.4.1/cu121 + SAM3）——分割/训练/推理/遮挡全流程都跑在这里
conda env create -f environments/eloftr_sam3.yml

# 2) Web 服务 env（Python 3.12，无 torch；自带 cv2，服务进程内直接渲染叠加图）
conda env create -f environments/eloftr_web.yml
```

> 注意：预览渲染已改为**进程内**执行（`tap_web/backend/overlay_render.py`），
> 服务环境必须有 cv2。若用没有 cv2 的解释器启动，分割预览会返回 500 并提示
> 「请用 eloftr_web 环境启动服务」。cv2 版本建议与流水线 `eloftr_sam3` 对齐（4.12）。
> `tensorboard` 只需装在流水线 env（Web 通过子进程读取 events 文件）。

### SAM3 权重

`sam3.pt`（约 3.4GB）不随仓库分发，从 HuggingFace 官方仓库 `facebook/sam3` 下载：

```bash
# 方式 A：官方 CLI（新版为 hf，旧版为 huggingface-cli）
hf download facebook/sam3 sam3.pt --local-dir checkpoints

# 方式 B：直接用 Python（不依赖 CLI 版本）
python -c "from huggingface_hub import hf_hub_download as d; print(d('facebook/sam3', 'sam3.pt'))"
```

放到 `checkpoints/sam3.pt`，或在设置页填「分割 SAM3 权重」（对应 `segmentation.sam3_ckpt`），也可用 `SAM3_CHECKPOINT` 环境变量。
加载顺序：`SAM3_CHECKPOINT` > `<repo>/checkpoints/sam3.pt` > `~/.cache/modelscope/hub/models/facebook/sam3/sam3.pt`。

## 二、启动 Web 服务

```bash
cd /path/to/trackanypoint

# 先激活 Web 服务环境（必须是 eloftr_web：它自带 cv2，换成没有 cv2 的环境分割预览会 500）
conda activate eloftr_web

# 前台跑（推荐，能实时看日志，Ctrl+C 停止）
python -m tap_web --host 0.0.0.0 --port 8899

# 后台跑
nohup python -m tap_web --host 0.0.0.0 --port 8899 \
    > /path/to/logs/tap_web.log 2>&1 &
```

> 若终端提示 `conda: command not found` 或 `activate` 不可用，先执行
> `source "$(conda info --base)/etc/profile.d/conda.sh"`（或 `conda init bash` 后重开终端），再 `conda activate eloftr_web`。
> 不要把解释器写死成 `.../envs/eloftr_web/bin/python`：先激活环境、再用 `python` 启动，才能保证子进程和依赖都来自同一环境。

启动后打开：http://127.0.0.1:8899

### 停止 Web 服务

```bash
# 前台跑：直接 Ctrl+C

# 后台跑：按端口找 PID 再杀（推荐，不会误杀别的 python）
ss -ltnp | grep ':8899'

# 一行版：杀掉监听 8899 的进程
kill $(ss -ltnp 2>/dev/null | grep ':8899' | grep -o 'pid=[0-9]*' | head -1 | cut -d= -f2)

# 兜底：按命令行特征匹配
pkill -f "tap_web --host 0.0.0.0 --port 8899"

# 确认端口已释放（无输出即已停）
ss -ltnp | grep ':8899'
```

改完后端代码需要重启服务（`tap_web/backend/` 下的改动不会热加载）；只改前端 `frontend/dist/index.html` 时刷新浏览器即可。

### 任务与服务的生命周期

- **任务进程与 Web 服务解耦**：每个流水线任务（segment/prepare/train/infer）都以独立进程启动，并脱离 Web 服务的进程组/会话。你 `Ctrl+C` 或 `kill` 掉 Web 服务，**不会中断正在跑的 GPU 任务**——任务继续在 GPU 上跑，日志与产物照常落盘。
- **重启后自动恢复**：任务启动时会在 `<项目>/logs/running/<job_id>.json` 写一份运行标记（pid、日志路径、日志起始偏移）。Web 服务启动时会扫描这些标记：仍在跑的任务会被重新「认领」回 GUI，恢复它的进度条与日志监视；已结束的任务标记会被自动清理。
- **进度可恢复**：分割/准备/推理的进度基于磁盘产物计数，重启后能正确重算显示，不依赖服务内存。
- 想看任务细节：日志在 `<项目>/logs/job_<job_id>_<stage>.log`，历史记录在 `<项目>/logs/jobs_history.jsonl`。

> 注意：只有**重启服务之后新提交的任务**才具备这套解耦 + 恢复能力；重启前仍在跑、且是用旧版代码启动的任务，不会跨重启恢复。

### 日志与进度显示

- **tqdm 进度条行按 5% 采样保留**：分割/修正的 `propagate in video: N/M` 每帧刷一条（每秒十几条），全部回显会把浏览器主线程压垮。现在只保留整 5% 的节点（200/2000、400/2000 …），精确进度看卡片上的进度条，日志里不再有逐帧刷屏。
- **ANSI 控制字符已清洗**：tqdm 重绘用的 `\x1b[A`、隐藏光标等序列会被剥掉，不会再变成一行行乱码。
- **只保留日志尾部最近 2000 行**：长任务不会让内存和 SSE 无界增长，前端也只需渲染最近的日志。
- **进度按磁盘产物统计**：segment = masks 覆盖帧数、prepare = 素材对数、train = 已完成 epoch、infer = 预测文件数、correct = `masks_corrected` 帧数。

### 配置流水线解释器

GUI 会自动选择带 torch 的解释器：先看当前解释器，再在 conda 的 `envs/` 下找 `eloftr_sam3` 等环境。**通常无需任何配置**。需要指定时：

- 环境变量（重启 Web 服务后生效）：`export TAP_PYTHON=/path/to/eloftr_sam3/python`
- 或在 `project.yaml` 写 `web.python: /path/to/python`，优先级高于环境变量

### 远程访问

如果服务跑在远程机器上，本机浏览器无法直接打开 127.0.0.1:8899，需要建端口转发：

```bash
# SSH 隧道（最稳）
ssh -NL 8899:127.0.0.1:8899 <服务器地址>

# 或 VSCode：Cmd/Ctrl+Shift+P → Ports: Focus on Ports View → Forward a Port → 8899
```

## 三、快速上手

### 1. 新建项目

左侧边栏 → **+ 新建项目**，只需填项目名。项目创建后默认有一个 ID，**个体数量在标注页按需增删**（保存时自动写回 `dataset.ids`），设置页不再单独维护 ID 列表。

### 2. 添加视频

进入项目 → **设置** 页：

- **方式 A — 从视频文件导入（自动抽帧）**：视频区域点 **➕ 从视频导入**，选 mp4/mov，填帧间隔（默认每 2 帧抽 1 帧）。ffmpeg 会把帧落到项目的 `data/<video_name>/frames/` 目录，并自动写入 project.yaml
  长视频（> 5 秒）会自动按时间切成 N 段并行编码再顺序重排，帧编号与顺序和单进程完全一致；
  **并行数** 留空 = 自动（CPU 核数的一半，最多 8）。实测 2048×1536 视频 8 路约 **4.5×** 提速（600 帧 7.9s → 1.7s）
- **方式 B — 手动指定帧目录**：如果帧已经抽好，直接在设置页填 `frames` 路径（目录下是 `00000.png`、`00001.png` … 这样的顺序文件）

至少添加一个视频（训练和推理用同一批——本项目是自监督训练范式）。

### 3. 标注

**标注** 页：

- 顶部下拉选视频 → 切 **提示点分割**（分割用）或 **标注全部动物**（推理用）模式
- 右侧栏点 ID 选中 → 在画布上点击加关键点，右键可删最后一个点
- ➕ 新增 ID：点按钮自动追加下一个数字（8 → 9 → 10…），随时可以加，不限数量
- ✏️ 重命名：选中 ID → 改名（已做的标注 key 自动跟着改，不丢）
- 每帧标完点 💾 **保存**；提示点分割 和 标注全部动物 模式各自独立保存

**标注快捷键**：`←`/`→` 前后翻帧 · `1–9` 切换 ID · `Ctrl+S` 保存当前帧 · `Ctrl+Z` 撤销 / `Ctrl+Y` 重做（撤销重做只作用于当前帧，切帧/切模式即清空）

**最少标注量**：分割只需要 **提示点分割** 的点；**标注全部动物** 的点只在**推理**阶段用到，可以等分割结果确认满意后再补。
（流水线按阶段校验输入：`segment` 不会因为缺 anchor 被拦住，缺 anchor 只会在 `infer` 时提示。）

标注文件统一存在 `<项目目录>/annotations/` 下，例如 `train_<视频>_prompt_points.json`、`train_<视频>_anchor_points.json`，
保存时会同步把路径回写到 `project.yaml` 对应视频条目，保证流水线读到的就是刚保存的那份。

**修正分割**：分割跑完后如果发现某几帧 mask 不对，可以在标注页切到 **修正分割** 模式：

- 先选「正点（目标身上）」或「负点（误检区域）」，再在画布上点击；正点画成实心彩点，负点画成红色叉
- 同一帧可以给多个 ID 加不同点（点右侧栏 ID 切换），标完按 💾 **保存**（写入 `<项目>/annotations/video_<视频>_correct_points.json`）
- **一键保存全部**：工具条上的 **💾 保存全部（N 帧未保存）** 会把内存里所有改过的帧一次写入，不用逐帧保存；没有待保存内容时显示「✔ 修正点已全部保存」
- 顶部工具条会列出所有已修正帧（点数字跳帧，点 ✕ 删除该帧修正）
- 点 ⚡ **用修正点重跑分割**（提交前会**自动先把未保存的帧落盘**）提交 `stage=correct` 任务，语义是「重放 + 修正」：
  先用原始 mask 从片头播种、正向传播到第一个修正帧（把跟踪轨迹建起来，这一遍不落盘），
  再在修正帧上按点提示对**已跟踪的 mask** 做 correction，随后继续往后传播。
  也就是修正帧的 mask 建立在自己原有的轨迹上，不是拿点从零重割。
  **第一个修正帧之前的 mask 保持原样**（不做反向重跟踪：实测反向重写会让前半段
  IoU 掉到约 0.76、面积缩水约 19%）；有多个修正帧时按帧号顺序逐个修正。
  旧 masks 备份为 `masks.bak_<时间戳>`，并自动重建 `masks_swapfix`
- 分割预览弹窗里也能直接 **🔧 修正此帧**（跳到标注页对应帧）或 **⚡ 用修正点重跑**
- 1–3 个正点即可做微调（点在目标身上）；有误割就补负点。因为是在原 mask 上修正，
  单点也不会把整条虫割成一大片背景
- 重跑完成后 **准备数据集 / 训练 / 推理都需要重跑**（mask 变了，旧产物不再对应）

**修正预测**：推理会为每一帧、每个 ID 写一个预测文件。如果个别帧明显不准，可以在标注页切到 **修正预测**：

- 自动载入当前帧所有 ID 的 `frameB_<帧>_id_<ID>_pred.txt`，画在原始帧上（锚点/模板帧本身没有 frameB，需回到 **标注全部动物** / **标注单只动物** 模式修改）
- **先点预测点选中，再点正确位置**即可把该点移过去；也可以直接拖动点，右键取消选中
- 💾 **保存修正** 直接改写预测文件。行数固定（每个 anchor 关键点一行），不能增删点，只能移动
- 某个文件第一次被改时会留下 `<文件>.orig`；↺ **还原预测** 把该帧恢复到修改前（含遮挡 sidecar）
- 被改写的行同时把遮挡 cycle 置 0，手工放正的点会画成实心而不是空心
- 修正写在预测文件里，轨迹视频、单帧下载和评估都直接读它，不需要额外合并步骤
- 重新跑推理会覆盖修正（`.orig` 备份也会一并被覆盖）

**标注辅助功能**：

- **选择模式**（右侧栏开关）：开启后点击只选中已有标注点，不新增；关闭时每次点击都新增（允许同位置叠点）。点密集时建议开启。
- **删除 ID**：会同时清掉该 ID 在 提示点分割 / 标注全部动物 / 标注单只动物 / 修正分割 里的点，剩余 ID 自动重新编号。
- **ID 的增删与改名只在这里做**：每次保存会写回 `project.yaml` 的 `dataset.ids`，新建项目和设置页都不再维护 ID 列表。
- **标注单只动物**（单模板）：顶部模式栏切到「**标注单只动物**」，只需在任意一个 ID 上标出这只动物。推理时用这份模板与每帧的每个实例分别匹配，输出按实例 mask ID 命名。标注写入 `annotations/train_<视频>_shared_template_points.json`，与 标注全部动物 的标注互不覆盖；推理需在设置里勾选「单模板」（等价 CLI `--shared_template`）。
- **自动发现同类**：**提示点分割** 模式下点 **自动发现同类**。后端先用当前 ID 的分割 mask（没有则用已标注点的外接框）生成样例框，再让 SAM3 找出当前帧所有同类实例，候选以青色空心圈 + 编号显示。候选只是建议，点选后按 **采纳选中** 才会写入当前帧；也可 **全选 / 清空**。后端常驻一个 SAM3 worker，首次调用约 13 秒加载模型，之后亚秒级。
- **推荐锚帧（🎯）**：**标注全部动物** 模式下点 🎯，二选一：
  - **几何（秒级）**：只用 mask 形状特征打分，不占 GPU；
  - **几何 + Dense（GPU）**：先几何粗筛 30 个候选，再用 EloFTR 与 10 个均匀抽取的参考帧逐一匹配（mask 主轴采 12 个查询点、对齐阈值 8px，`score = z(命中数) + 0.5 × z(mean conf)`）。需要带 torch 的流水线环境，长视频较慢。
  两种方法都要求该视频已有分割 mask；点候选会跳到该帧。
- **按视频清空**：分割 / 推理 / 遮挡检测可按视频单独清空，只删选中视频的产物；准备数据集与训练仍是项目级整体清空。

**标注校验（出错即停，不做静默兜底）**：

- 提示点 / 标注全部动物 / 单模板都只允许**一帧播种**。如果在多帧上都点了点，保存会被拒绝并列出帧号，点旁边的 **清空其它帧** 可一键去掉其它帧的点。
- 保存时还会拒绝：帧号越界、所有 ID 都没有点、坐标非有限值。
- 分割、推理、遮挡检测在读标注文件前会再校验一次：多帧结构（`frames` / `frame_points`）、坐标落在画面外、点结构不是 `[x, y]` 都会直接报错并指出文件与具体位置，不会带着错误标注继续跑。
- 不要求每个配置 ID 都标注：某个 ID 晚出现或本次不追踪是合法用法；但**一个点都没有**的文件会被拒绝。
- 历史文件若没有帧字段（例如 manyfly 20 段的 anchor），按第 0 帧处理，保持兼容。

### 4. 分割

**运行** 页 → **分割实例** 卡片 → 点 ▶ **运行**。

跑完卡片变绿，点紫色 🔍 **查看分割预览** 按钮可看 mask 叠加效果（可调透明度、翻帧）。**这是质量把关环节**，如果 mask 粘连/漏割，回到标注页换 prompt 重新跑。

预览特性（只读，不影响标注）：

- 预览图走 `/seg_thumb`，按 **1280 宽**渲染，单帧约 0.5MB（原尺寸约 2MB），翻帧/拖动更轻。要按原分辨率看边界细节，请到标注页的修正视图（那边始终用原尺寸）。
- 预览图用 `masks/` 目录 mtime 作 ETag + `no-cache`：**分割或修正重跑完成后，打开/翻到该帧就是新结果，不需要硬刷新**；重复访问同一帧走 304，几乎瞬时。

### 5. 准备数据集

**运行** 页 → **准备数据集**。自动裁剪素材、抽背景、生成数据集配置。素材裁剪按帧多进程并行，并行度由 `preparation.workers` 控制（设置页「准备数据集并行进程」，**0 或缺省 = 自动**，最多 8 路）。

### 6. 训练

**运行** 页 → **训练匹配器**。GPU 多卡可用：在训练卡片的 GPU 下拉里勾选多张卡（DDP），或留空走顶栏全局 GPU。

曲线页 📈 可直接看 train/loss、val/mae_px（训练完成后 tfevents 才完整落盘）。

### 7. 推理

**运行** 页 → **传播关键点**。推理从锚点帧/模板帧同时向**后**（正序）和向**前**（倒序）逐帧链式匹配，整段视频（锚点帧本身除外）都会有预测。设置页与模型相关的选项：

- **model_config（训练时）**：`eloftr_full`（原版稠密粗匹配） / `eloftr_full_sparse`（加速版稀疏粗匹配）
- **backbone（训练时）**：`RepVGG`（默认） / `HRNet-W32`（ImageNet 预训练）。与 model_config 正交，四种组合各自使用独立的产物目录后缀，互不覆盖
- **model_config（推理时）**：空 = 继承训练配置，也可以单独切换（方便 A/B）。注意下拉里只有「继承 / 原版 / 加速版」，**backbone 始终继承训练配置**
- **距离限制**：默认关闭（`search_radius_px: 0`）；开启时自动用相邻帧质心位移 p99.9 × 2 作为搜索半径，只有两个选项 —— 开启 / 关闭

**遮挡检测（cycle）**：运行页的 **遮挡检测** 卡片可按视频单独运行。做法是循环一致性——把预测点反向匹配回锚点帧，回投距离超过 `cycle_thr` 的点判为遮挡（阈值在结果页可调，单位是 832 像素空间）。结果写成 `*_cycle.txt` sidecar，**不修改** pred；结果页勾选「遮挡空心」后，被遮挡的点画成空心。

### 8. 结果

**结果** 页：

- **预测轨迹**：所有测试视频的预测帧号列表 + 单帧逐 ID 点下载（zip）
- **轨迹视频**：选视频 + 轨迹保留长度 + fps → **生成视频**，下方直接 HTML5 播放器 + 下载 mp4 链接

### 流水线一键跑

运行页顶部 **▶ 运行全部（segment→infer）**，已完成阶段自动跳过。

## 四、项目目录约定

```
<repo>/                          ← 本仓库（代码）
├── tap_web/                     ← Web 后端 + 前端
│   ├── backend/                 ← FastAPI 路由
│   └── frontend/dist/           ← 前端静态文件（单文件 index.html）
├── tap/                         ← 流水线核心（segment/prepare/train/infer）
├── checkpoints/sam3.pt          ← SAM3 权重（设置页可改路径）
└── workspace/                   ← GUI 项目 workspace（默认；可用 TAP_WORKSPACE / --workspace 覆盖）
    └── <project_name>/
        ├── project.yaml         ← 项目配置
        ├── data/<video>/frames/ ← 视频帧（由视频导入自动生成，或手动指定）
        ├── annotations/         ← 标注文件（*_prompt_points.json / *_anchor_points.json / *_gt.csv）
        ├── outputs/<dataset>/   ← 流水线产物（segmentation / preparation / logs 等）
        └── logs/
            ├── tb_logs/<dataset>/   ← TensorBoard 训练日志
            └── jobs_history.jsonl   ← 任务历史（自动落盘）
```

conda 环境路径因机器而异：`eloftr_sam3`（分割/训练/推理）与 `eloftr_web`（Web 服务，fastapi + cv2，见第二章）。

## 五、FAQ

**Q: 跑任务时报 `CUDA OOM`？**
A: 运行页顶栏/各阶段卡片上的 **GPU 下拉框** 会实时显示每张卡状态（绿色「空闲」/ 红色「占用」，附显存与利用率）。挑一张绿色空闲卡，或点下拉里的「选空闲卡」自动全选空闲卡；训练多卡可勾选多张（如 `0,1,2,3`）。也可以在设置页把 `training.batch_size` 调小（默认 4，单卡 48GB 可跑；更小显存请减到 2 或 1）。

**Q: VSCode 端口转发突然断了？**
A: 已知问题。最稳方案用 SSH 隧道 `ssh -NL 8899:127.0.0.1:8899 <server>`，或把 VSCode 转发删掉重加一次。

**Q: 断网/离线能打开界面吗？**
A: 可以。前端已把 Vue / Tailwind / Chart.js 本地化到 `frontend/dist/vendor/`，不再依赖公网 CDN，离线也能正常打开与标注。但分割/训练/推理仍要在服务器 GPU 上跑，离线只影响「界面能显示」，不影响「计算要联网」这层。

**Q: 根分区 `/` 被 Chromium / pip 缓存撑爆？**
A: 请把浏览器、缓存一律落到数据盘：
```bash
export PLAYWRIGHT_BROWSERS_PATH=/path/to/data_disk/.cache/ms-playwright
export PIP_CACHE_DIR=/path/to/data_disk/.cache/pip
```

**Q: 推理速度很慢？**
A: 设置页把 model_config 切到 `eloftr_full_sparse`（加速版稀疏粗匹配），同精度下约快 2–3×。

**Q: 万帧长视频分割把整机内存吃满 / OOM？**
A: 长序列分割的主机内存随帧数线性增长：帧缓存约 6MB/帧（15000 帧 ≈ 90GB），加上传播状态与中间张量，整机占用会到 180GB 量级。当前代码已做三件事：传播状态 offload 到 CPU、跟踪记忆只保留最近 1024 帧、帧缓存以 fp16 存储。如果仍然不够，按段拆分视频（每段 1500–2000 帧）比继续加内存更实际。

**Q: 训练完成了但曲线页没数据？**
A: EloFTR 训练日志在训练进程退出后才完整 flush 到磁盘。手动点一下「刷新」按钮重新拉取即可。

**Q: 分割产物复用——换了 prompt 重新跑会覆盖吗？**
A: 会。segment 阶段检测到目标视频已有 masks 时默认跳过；想重跑请先手动删掉 `outputs/<dataset>/segmentation/<video>/` 目录，或在运行页点击"强制重跑"按钮（如果出现）。

**Q: 预览里 mask 的边缘和标注页看到的不一样？**
A: 分割预览弹窗走缩略图（1280 宽），标注/修正视图是原尺寸，前者有缩放带来的轻微模糊，属于预期。判断边界准不准请以标注页为准。

**Q: 日志里看不到逐帧进度了？**
A: tqdm 的逐帧进度行现在按 5% 采样保留（避免刷屏拖死浏览器），要看精确进度请看卡片上的进度条；日志里仍会保留真实内容行（如 `frame N: mem=...`）。

**Q: 启动服务后分割预览报 500「请用 eloftr_web 环境启动服务」？**
A: 当前解释器没有 cv2。请先 `conda activate eloftr_web` 再启动服务（见第二章）。
