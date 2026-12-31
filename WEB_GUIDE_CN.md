# Mutracker Web 使用说明

> [English](WEB_GUIDE.md) | **中文**

## 一、前置环境

### 硬件

| 项目 | 要求 |
|---|---|
| GPU | 分割 / 训练 / 推理都需要 NVIDIA GPU（CUDA 12.1+）；显存 ≥ 24GB 可跑完整训练 |
| CPU | 4 核以上（分割是逐帧串行，训练 DDP 多卡需要更高带宽） |
| 内存 | ≥ 32GB 可跑短序列；万帧级长视频分割会涨到 **~180GB**（帧缓存 fp16 约 6MB/帧，mem 增长是线性的，务必确认机器余量） |
| 存储 | 建议放数据盘（如 `/path/to/data_disk`）。**不要往根分区 `/` 写任何东西**，Chromium 临时文件、pip 缓存等一律落到数据盘 |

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

推荐两个 conda env（分开更干净：Web 环境不需要 torch，流水线环境不装 Web 依赖）：

```bash
# 1) 流水线 env——分割/训练/推理全流程都跑在这里
conda create -n mutracker python=3.11 -y
conda activate mutracker
pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cu121
pip install sam3 opencv-python tensorboard tensorboardX pyyaml numpy pillow

# 2) Web 服务 env：mutracker_web（独立环境，自带 cv2，服务进程内直接渲染叠加图）
conda create -y -n mutracker_web python=3.12
conda run -n mutracker_web python -m pip install \
    fastapi "uvicorn[standard]" pyyaml numpy opencv-python-headless==4.12.0.88 tensorboard httpx
```

> 注意：预览渲染已改为**进程内**执行（`tap_web/backend/overlay_render.py`），
> 服务环境必须有 cv2。若用没有 cv2 的解释器启动，分割预览会返回 500 并提示
> 「请用 mutracker_web 环境启动服务」。cv2 版本建议与流水线 `mutracker` 对齐（4.12）。

## 二、启动 Web 服务

> **必须先 `conda activate`，不要用绝对路径的 python 直接启动。**
> 服务进程要靠 conda 注入的 `CONDA_EXE` / `CONDA_PREFIX` 找到流水线环境 `mutracker`（CUDA + torch）。
> 直接写 `/…/envs/mutracker_web/bin/python` 启动时这些变量不存在，服务会退回不带 torch 的
> `mutracker_web` 去跑 segment / train / infer，表现为「找不到 mutracker」或 `ModuleNotFoundError: torch`。

```bash
cd /path/to/Mutracker

# 1) 先激活 Web 服务环境（mutracker_web 自带 cv2；同时让流水线能发现 mutracker）
conda activate mutracker_web

# 2) 再启动（必须前台运行，实时看日志，Ctrl+C 停止）
python -m tap_web --host 0.0.0.0 --port 8899
```

> **IDE 端口转发模式下不支持 `nohup` / 后台启动**：服务本身用 `nohup ... &` 也能起来并监听端口，但本项目的浏览器访问依赖
> **IDE 的端口转发**——脱离终端的后台进程，IDE 通常不会把它的 8899 转发到你的本地浏览器，页面会打不开。
> 请保持前台运行。若确实需要常驻后台，请自己把端口转发出来再访问：
> `ssh -NL 8899:127.0.0.1:8899 <服务器地址>`，或在 IDE 的 Ports 面板手动 Forward 8899。

如果终端里 `conda` 不可用，先执行：

```bash
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate mutracker_web
```

只有在无法使用 conda 的场景（如 systemd / 容器入口）才显式指定流水线解释器：

```bash
export TAP_PYTHON=~/miniconda3/envs/mutracker/bin/python
```

> 注意：预览渲染已改为**进程内**执行（`tap_web/backend/overlay_render.py`），
> 服务环境必须有 cv2。若用没有 cv2 的解释器启动，分割预览会返回 500 并提示
> 「请用 mutracker_web 环境启动服务」。cv2 版本建议与流水线 `mutracker` 对齐（4.12）。

启动后打开：http://127.0.0.1:8899

### 停止 Web 服务

```bash
# 前台跑：直接 Ctrl+C

# 若已手动后台/隧道方式启动：按端口找 PID 再杀（推荐，不会误杀别的 python）
ss -ltnp | grep ':8899'

# 一行版：杀掉监听 8899 的进程
kill $(ss -ltnp 2>/dev/null | grep ':8899' | grep -o 'pid=[0-9]*' | head -1 | cut -d= -f2)

# 兜底：按命令行特征匹配
pkill -f "python -m tap_web --host 0.0.0.0 --port 8899"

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

GUI 会自动探测带 torch 的解释器（通常是 `~/miniconda3/envs/mutracker/bin/python`）。如果你的 env 路径不同，有两种方式覆盖：

- **项目级**：设置页 → "流水线解释器" 字段填入实际路径（如 `~/miniconda3/envs/mutracker/bin/python`），保存配置
- **全局环境变量**（重启 Web 服务前生效）：`export TAP_PYTHON=/path/to/mutracker/python`

### 配置 SAM3 权重路径

GUI 里**每个项目**的 SAM3 权重都从该项目设置读取：设置页 → "分割 SAM3 权重" 字段（对应 project.yaml 的 `segmentation.sam3_ckpt`，默认 `checkpoints/sam3.pt`）。

项目内所有用到 SAM3 的功能都走这同一个路径，保证一致：

- 运行分割 / 修正（流水线阶段）
- 自动发现同类 / 自动播种（常驻 GPU worker）

路径规则与 CLI 流水线一致：绝对路径原样用；`./`、`../` 相对 project.yaml 所在目录；其余相对仓库根。在设置页改完保存后，下一次自动发现会用新路径起 worker（旧 worker 空闲 15 分钟后自动回收，无需重启服务）。

> 权重文件不存在时会直接报错提示（不会悄悄换成别的权重），请到设置页修正路径或下载：`hf download facebook/sam3 sam3.pt --local-dir checkpoints`。环境变量 `SAM3_CHECKPOINT` / `TAP_SAM3_CKPT` 仅作为项目未配置时的全局兜底。

### 访问方式（本地 / SSH / IDE）

服务监听 `0.0.0.0:8899`，但能否打开页面取决于**浏览器在哪台机器**、以及端口是否可达。分三种情况：

**A. 本地运行（浏览器和服务在同一台机器）**
直接打开 http://127.0.0.1:8899 即可，无需任何转发。这种场景可以正常用 `nohup` 后台启动：

```bash
conda activate mutracker_web
nohup python -m tap_web --host 0.0.0.0 --port 8899 > tap_web.log 2>&1 &
```

**B. SSH 终端连接远程服务器（不用 IDE）**
本机浏览器无法直接访问服务器的 127.0.0.1:8899，需要 SSH 隧道把端口转到本地：

```bash
# 在本地电脑上执行（不是服务器上）
ssh -NL 8899:127.0.0.1:8899 <用户名>@<服务器地址>
```

保持该 ssh 连接不断，然后在本地浏览器打开 http://127.0.0.1:8899 。
这种方式服务器端用 `nohup` 后台启动完全没问题（转发由本地 ssh 负责，与服务是否前台无关）。
> 备选：若服务器的 8899 对你所在网络直接可达（同一内网 / 已放行防火墙），也可直接访问 `http://<服务器IP>:8899`；但服务无鉴权，不要暴露到公网。

**C. IDE（Trae / VSCode）远程**
用 IDE 的端口转发：`Cmd/Ctrl+Shift+P` → **Ports: Focus on Ports View** → **Forward a Port** → `8899`，
然后在本地浏览器打开 http://127.0.0.1:8899 。此模式请保持**前台运行**（见上文启动说明）。

> 小结：本地场景可直接打开；远程场景必须把 8899 转发到本地浏览器（SSH 隧道或 IDE 转发）。`nohup` 能不能用只取决于「端口由谁转发」——本地 / SSH 隧道随意，IDE 转发请前台。

## 三、快速上手

> **界面内置教程**：顶栏 **📖 教程** 打开右侧边栏，跟随当前步骤显示「主要流程」与少量「可选」说明。切到 **日志** 页签即可回到任务日志，右上 ✕ 收起边栏。

### 1. 新建项目

左侧边栏 → **+ 新建项目**，只填项目名。ID 不再在新建时填写，也不在设置页维护：标注页按视频管理 ID，不同视频的 ID 数量可以不同，切到哪个视频就加载它自己的 ID。

### 2. 加载视频

进入项目 → **① 加载视频** 页：

- **方式 A — 从视频文件导入（自动抽帧）**：外部视频默认放在**仓库根目录的 `videos/`**（本机即 `/mnt/vdc1/zichen_liu/trackanypoint/videos/`，首次浏览时自动创建），**从视频导入** 区域填相对路径 `videos/xxx.mp4`（相对仓库根，也可只填文件名，或填绝对路径，点 **浏览…** 可从候选里选），可选填短名与 **fps**（抽帧帧率，留空 = 原始帧率），点 **导入并抽帧**。ffmpeg 会把帧落到项目的 `data/<短名>/frames/` 目录，并自动写入 project.yaml
  长视频（> 5 秒）会自动按时间切成 N 段并行编码再顺序重排，帧编号与顺序和单进程完全一致；
  **并行数** 留空 = 自动（CPU 核数的一半，最多 8）。实测 2048×1536 视频 8 路约 **4.5×** 提速（600 帧 7.9s → 1.7s）
- **方式 B — 从图片文件夹导入**：帧已经抽好时，把文件夹放进仓库根目录的 `videos/`，在 **从图片文件夹导入** 区域用 **浏览…** 选中它（或只填文件夹名），目录下是 `00000.png`、`00001.png` … 这样的顺序文件，点 **添加**。JPG/JPEG 帧会自动转成 PNG；导入过程有进度条反馈。

**关于「浏览…」（路径选择器）**：它列出的是**运行后端的那台机器**上的路径——也就是 μTracker 和你的项目
真正所在的位置，而不是从你本机的文件对话框里挑文件。如果你是在本地启动的服务，那台机器就是你自己
的电脑；如果服务跑在远端服务器上，那就是那台服务器。它的搜索范围只有一处 —— 仓库根目录的 `videos/` 收件箱：

- **视频文件** 放这里，导入时会自动抽帧；
- **图片文件夹**（里面是 `00000.png`、`00001.png` …）也放这里，适用于帧已经存在的情况。

除此之外不再扫其他目录，两类素材会一起列出来，所以你基本不用手敲路径。该目录在首次打开选择器时
自动创建；项目内部的工作目录属于流程自用，不会出现在这里。用 **视频 / 帧** 过滤器缩小列表，点一行
就把路径填进输入框，再按上面的步骤导入。也可以直接手填路径：绝对路径、相对仓库根的 `videos/xxx.mp4`，
或只写文件名（会优先到 `videos/` 里查找）。

同一页还能 **导入已有 ckpt（跳过训练）**。至少添加一个视频（训练和推理用同一批——本项目是自监督训练范式）。

### 3. 标注（分割用的 Prompt 点）

**② 分割与数据准备** 页顶部选视频：

- 右侧栏点 ID 选中 → 在画布上点击加关键点，右键可删最后一个点
- ➕ 新增 ID：点按钮自动追加下一个数字（8 → 9 → 10…），随时可以加，不限数量；✏️ 重命名、➖ 删除 ID 也在同一栏
- 每帧标完点 💾 **保存**；Prompt 点就是分割的种子点

**标注快捷键**：`←`/`→` 前后翻帧 · `1–9` 切换 ID · `Ctrl+S` 保存当前帧 · `Ctrl+Z` 撤销 / `Ctrl+Y` 重做（撤销重做只作用于当前帧，切帧/切模式即清空）

**最少标注量**：分割只需要 Prompt 点；Anchor / 模板点只在**推理**阶段用到，可以等分割结果确认满意后再补。
（流水线按阶段校验输入：`segment` 不会因为缺 anchor 被拦住，缺 anchor 只会在 `infer` 时提示。）

标注文件统一存在 `<项目目录>/annotations/` 下，例如 `train_<视频>_prompt_points.json`、`train_<视频>_anchor_points.json`（test 视频用 `test_` 前缀），保存时会同步把路径回写到 `project.yaml` 对应视频条目，保证流水线读到的就是刚保存的那份。

**推荐锚帧（🎯）**：标注工具条右侧的 **🎯 推荐锚帧** 会列出候选帧与分数：

- **几何（秒级）**：只看 mask 形状特征，不用 GPU
- **几何 + Dense（GPU）**：先几何粗筛，再用 EloFTR 与若干参考帧做稠密匹配打分；需要流水线 torch 环境，长视频较慢
- 点击候选即跳到该帧；弹层会避开视口边缘，不会被裁到屏幕外

**分割修正（额外 Prompt）**：分割跑完后如果发现某几帧 mask 不对，在页面底部 **Refine 分割（可选，最后一步）** 里修：

- 先选「正点（目标身上）」或「负点（误检区域）」，再在画布上点击；正点画成实心彩点，负点画成红色叉
- 同一帧可以给多个 ID 加不同点（点右侧栏 ID 切换），标完按 💾 **保存**（写入 `<项目>/annotations/video_<视频>_correct_points.json`）
- **保存全部**：工具条上的 **💾 保存全部（N 帧）** 会把内存里所有改过的帧一次写入，不用逐帧保存；没有待保存内容时显示「✔ 修正点已全部保存」
- 「已修正帧」一行会列出所有已修正帧（点数字跳帧，点 ✕ 删除该帧修正）
- 点 ⚡ **用修正点重跑分割**（提交前会**自动先把未保存的帧落盘**）提交 `stage=correct` 任务，语义是「重放 + 修正」：
  先用原始 mask 从片头播种、正向传播到第一个修正帧（把跟踪轨迹建起来，这一遍不落盘），
  再在修正帧上按点提示对**已跟踪的 mask** 做 correction，随后继续往后传播。
  也就是修正帧的 mask 建立在自己原有的轨迹上，不是拿点从零重割。
  **第一个修正帧之前的 mask 保持原样**（不做反向重跟踪：实测反向重写会让前半段
  IoU 掉到约 0.76、面积缩水约 19%）；有多个修正帧时按帧号顺序逐个修正。
  旧 masks 备份为 `masks.bak_<时间戳>`；过期的 `masks_swapfix` 默认删除（不再自动重建，
  prepare 直接用修正后的 masks；如需重建可在设置勾选「修正时重跑 ID 交换检查」）
- 分割预览弹窗里也能直接 **🔧 修正此帧**（跳到对应帧）或 **⚡ 用修正点重跑**
- 1–3 个正点即可做微调（点在目标身上）；有误割就补负点。因为是在原 mask 上修正，
  单点也不会把整条虫割成一大片背景
- 重跑完成后 **准备数据集 / 训练 / 推理都需要重跑**（mask 变了，旧产物不再对应）

### 4. 分割

**② 分割与数据准备** 页顶部工具条有三个入口：

- **自动分割**（auto seed）：全自动，按一批文字提示自动挑提示词和播种帧，生成所有个体的种子点并直接保存，**不需要先打点**
- **自动发现同类**：用当前帧已标注的一只动物当样例，让 SAM3 找出本帧所有同类个体；候选只是建议，点 **采纳选中** 才写入当前帧并保存
- **▶ 运行分割**：按当前视频跑 SAM3 分割（用 Prompt 点作种子）；**应用到 Anchor** 可把 Prompt 点原样复制成 Anchor 点

跑完点 🔍 **分割预览** 看 mask 叠加效果（可调透明度、翻帧、循环播放）。**这是质量把关环节**，如果 mask 粘连/漏割，回到标注区换 prompt 或加修正点重新跑。

预览特性（只读，不影响标注）：

- 预览图走 `/seg_thumb`，按 **1280 宽**渲染，单帧约 0.5MB（原尺寸约 2MB），翻帧/拖动更轻。要按原分辨率看边界细节，请到 Refine 分割视图（那边始终用原尺寸）。
- 预览图用 `masks/` 目录 mtime 作 ETag + `no-cache`：**分割或修正重跑完成后，打开/翻到该帧就是新结果，不需要硬刷新**；重复访问同一帧走 304，几乎瞬时。

### 5. 准备数据集

不再需要单独点运行：**③ 训练** 或 **④ 推理** 提交时，数据集还没准备好会自动先跑 prepare（已准备好则跳过）。它自动裁剪素材、抽背景、生成数据集配置。素材裁剪按帧多进程并行，并行度由 `preparation.workers` 控制（设置页「准备数据集并行进程」，**0 或缺省 = 自动**，最多 8 路）。

### 6. 训练

**③ 训练** 页 → 训练卡片 ▶ **运行**。GPU 多卡可用：在训练卡片的 GPU 下拉里勾选多张卡（DDP），或留空走顶栏全局 GPU；卡片上还提供「续训」和「微调」。

训练页下方 📈 **训练曲线** 可直接看 train/loss、val/mae_px（训练完成后 tfevents 才完整落盘）。

### 7. 推理

**④ 推理** 页顶部选视频。标注有两种口径：

- **标注全部动物**（多模板）：右侧选 ID 逐个打 anchor → **▶ 运行多模板推理**
- **标注单只动物**（单模板，默认）：右侧不显示 ID 选择，**不需要先选 ID**，在画布上点击即可；推理时自动把模板点与该视频 mask 的每个实例分别匹配，标注 ID 1 会自动对齐到某个 mask ID（例如 3_part01 是 1 → 4）。不同视频的 ID 数量可以不同

推理结束后会自动跑 **smooth（轨迹平滑）→ cycle（循环一致性遮挡检测）**；标注页和预览显示的是平滑后的点。点 **↻ 重新平滑** 可手动重做。设置页与模型相关的选项：

- **model_config（训练时）**：`eloftr_full`（原版稠密粗匹配） / `eloftr_full_sparse`（加速版稀疏粗匹配）
- **backbone（训练时）**：`RepVGG`（默认） / `HRNet-W32`（ImageNet 预训练）。与 model_config 正交，四种组合各自使用独立的产物目录后缀，互不覆盖
- **model_config（推理时）**：空 = 继承训练配置，也可以单独切换（方便 A/B）。注意下拉里只有「继承 / 原版 / 加速版」，**backbone 始终继承训练配置**
- **距离限制**：默认 auto（相邻帧质心位移 p99.9 × 2），只有两个选项 —— 开启 / 关闭
- **遮挡检测**：`inference.cycle_check` 默认开启，推理结束后自动反向匹配回锚点；回投距离 > 阈值（832 像素空间，默认 12）判为遮挡，画空心点。可视化层再做 3 帧中值 + 连续段长度 ≥10 帧 的去抖：短段丢弃，长段整段标。阈值可在项目配置 `inference.cycle_thr` 或预测预览的「阈值」输入框调整

### 8. 结果与渲染

结果与渲染是向导第 6 步（**⑥ 结果与渲染**），不单独成页：

- **已有轨迹的视频**：只列出已经生成预测轨迹的视频名，不再显示各阶段产物统计
- **预测预览**：按视频/ID 逐帧查看预测点，按 ID 配色，空心表示被遮挡，可勾 **遮挡空心** / **隐藏遮挡点**（整只 ID 全被标时退回空心，不会整条消失）；不同视频 ID 数量不同时按视频显示
- **轨迹视频**：选视频 + 轨迹保留长度 + fps → **生成视频**，下方直接 HTML5 播放器 + 下载 mp4 链接

### 9. 预测修正（可选）

推理完成后最后一页 **预测修正**：逐帧移动错点，💾 **保存修正** 写回预测文件。该页顶栏的 **⬇ 下载轨迹文件** 会把全部视频的预测轨迹文件打包成 zip 下载；还没有预测轨迹时按钮置灰。

### 流水线一键跑

页面顶部 **▶ 运行全部**（segment→prepare→train→infer，含遮挡检测），已完成阶段自动跳过；运行范围跟随「标注」页当前视频。

## 四、项目目录约定

```
/path/to/
├── Mutracker/                   ← 本仓库（代码）
│   ├── tap_web/                 ← Web 后端 + 前端
│   │   ├── backend/             ← FastAPI 路由
│   │   └── frontend/dist/       ← 前端静态文件（单文件 index.html）
│   └── tap/                     ← 流水线核心（segment/prepare/train/infer）
│
├── tap_workspace/               ← GUI 项目 workspace（默认）
│   └── <project_name>/
│       ├── project.yaml         ← 项目配置
│       ├── data/<video>/frames/ ← 视频帧（由视频导入自动生成，或手动指定）
│       ├── annotations/         ← 标注文件（*_prompt_points.json / *_anchor_points.json / *_gt.csv）
│       ├── outputs/<dataset>/   ← 流水线产物（segmentation / preparation / logs 等）
│       ├── logs/tb_logs/<dataset>/ ← TensorBoard 训练日志
│       └── logs/jobs_history.jsonl ← 任务历史（自动落盘）
│
├── checkpoints/sam3.pt          ← SAM3 权重（默认路径；在 GUI 项目设置页可改）
└── miniconda3/envs/
    ├── mutracker/             ← 流水线 conda env（分割 / 训练 / 推理）
    └── mutracker_web/              ← Web 服务 conda env（fastapi + cv2，见第二章）
```

## 五、FAQ

**Q: 跑任务时报 `CUDA OOM`？**
A: 页面顶部全局栏和各阶段卡片上的 **GPU 下拉框** 会实时显示每张卡状态（绿色「空闲」/ 红色「占用」，附显存与利用率）。挑一张绿色空闲卡，或点下拉里的「选空闲卡」自动全选空闲卡；训练多卡可勾选多张（如 `0,1,2,3`）。也可以在设置页把 `training.batch_size` 调小（默认 4，单卡 48GB 可跑；更小显存请减到 2 或 1）。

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
A: 会。segment 阶段检测到目标视频已有 masks 时默认跳过；想重跑请先手动删掉 `outputs/<dataset>/segmentation/<video>/` 目录，或点分割工具条/分割卡片上的 **清空** 按钮（可只清当前视频）。

**Q: 预览里 mask 的边缘和标注页看到的不一样？**
A: 分割预览弹窗走缩略图（1280 宽），标注/修正视图是原尺寸，前者有缩放带来的轻微模糊，属于预期。判断边界准不准请以标注页为准。

**Q: 日志里看不到逐帧进度了？**
A: tqdm 的逐帧进度行现在按 5% 采样保留（避免刷屏拖死浏览器），要看精确进度请看卡片上的进度条；日志里仍会保留真实内容行（如 `frame N: mem=...`）。

**Q: 启动服务后分割预览报 500「请用 mutracker_web 环境启动服务」？**
A: 当前解释器没有 cv2。请先 `conda activate mutracker_web`，再用 `python -m tap_web` 启动（不要写绝对路径，见第二章）。
