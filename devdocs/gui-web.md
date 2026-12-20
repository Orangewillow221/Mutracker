# μTracker Web GUI 开发文档（交接版）

> 读者：接手 `tap_web` 的开发者 / 编码 agent。
> 仓库：`/mnt/vdc1/zichen_liu/trackanypoint`
> 本文按 2026-11-30 的实现整理。**与代码冲突时以代码为准**；改动前先读对应文件。

---

## 0. 这个系统是什么

`tap_web` 是 μTracker 的网页工作台，本身**不含算法**，只负责：

1. 管理项目（`workspace/<项目名>/project.yaml`）与视频条目；
2. 在关键帧上点选个体、点位（prompt / anchor / shared-template）；
3. 以子进程方式调用 `run_pipeline.py` 跑 `segment → prepare → train → infer → cycle → smooth → eval`；
4. 展示产物（分割掩码、预测轨迹、指标、训练曲线）；
5. 逐帧修正预测点、重新平滑、渲染轨迹视频。

算法实现位于仓库根的 `tap/`、`inference/`、`evaluation/`，由 `run_pipeline.py` 串联。

---

## 1. 运行环境、启动与操作约定

### 1.1 两个 Python 环境（非常重要）

| 用途 | 解释器 | 说明 |
|---|---|---|
| Web 服务 | `/mnt/vdc1/zichen_liu/miniconda3/envs/mutracker_web/bin/python` | Python 3.12；fastapi 0.162、uvicorn 0.54、opencv 4.12、numpy、pyyaml；**没有 torch** |
| 流水线 | `/mnt/vdc1/zichen_liu/miniconda3/envs/mutracker/bin/python` | Python 3.8；torch/CUDA、SAM3、EloFTR、tensorboard |
| SLEAP 评测 | 由 `TAP_PYTHON_SLEAP` 指定 | 只有 eval 里的 SLEAP 对照需要 |

环境定义在 `environments/mutracker_web.yml`、`environments/mutracker.yml`。

Web 进程**不能** `import torch`；凡是需要 torch 的事（dense 选锚、训练、推理）都必须以子进程跑流水线环境（见 3.2、5.4）。

### 1.2 启动

```bash
cd /mnt/vdc1/zichen_liu/trackanypoint
# 必须先激活：服务进程靠 conda 注入的变量发现流水线环境 mutracker
conda activate mutracker_web
python -m tap_web --host 0.0.0.0 --port 8899
```

- 默认 `--host 127.0.0.1 --port 8000`；可用环境变量 `TAP_WEB_HOST` / `TAP_WEB_PORT`。
- 默认 workspace 是 `<repo>/workspace`；可用 `--workspace` 或 `TAP_WORKSPACE` 覆盖（`app.main()` 会写回 `configs.DEFAULT_WORKSPACE`）。
- 启动时打印 `repo=`、`workspace=`、`listening on ...`。
- **本项目的约定：服务由用户自己启动/重启。agent 不要 kill 8899 上的进程，也不要主动重启。** 改后端后提醒用户重启；只改 `frontend/dist/*.html` 时刷新浏览器即可（HTML 强制 no-cache）。

### 1.3 页面地址与语言

- 默认语言是**英文**：SPA fallback 返回 `index_en.html`。
- 中文页：`/index.html`。两页右下角有语言切换，用 `localStorage.tap_lang`（`zh` / `en`）记忆。
- 前端依赖全部本地化在 `frontend/dist/vendor/`（Tailwind、Vue 3 global prod、Chart.js），离线可用，无 CDN。
- 前端使用绝对路径 `/api`、`/vendor`、`/index_en.html`，因此只能挂在站点根目录，不能放在子路径。

---

## 2. 代码地图

```
trackanypoint/
├── tap_web/
│   ├── frontend/dist/
│   │   ├── index.html          中文单页（~4100 行）
│   │   ├── index_en.html       英文单页（与中文版逐块对应）
│   │   └── vendor/             tailwindcss.js / vue.global.prod.js / chart.umd.min.js
│   └── backend/
│       ├── app.py              create_app()、路由挂载、SPA fallback、main()
│       ├── configs.py          Workspace / ProjectPaths / 默认 project.yaml / DEFAULT_WORKSPACE
│       ├── project_paths.py    load_project()（读 project.yaml → 路径对象，不含 workspace 校验）
│       ├── jobs.py             JobManager：提交、串行队列、日志尾随、SSE、崩溃恢复
│       ├── job_runner.py       包一层子进程，退出时把 rc 写入 sidecar
│       ├── progress.py         按产物/日志计算 job 阶段进度（产物计数有 1s 缓存）
│       ├── tasks.py            同步长任务的轻量内存进度登记 + run_with_progress()
│       ├── anchor_select.py    选锚：geom（纯几何）/ dense（EloFTR 打分，子进程）
│       ├── render_video.py     轨迹视频渲染（ffmpeg pipe）
│       ├── tb_reader.py        解析 tfevents → JSON（流水线环境执行）
│       ├── discover.py         SAM3 实例发现（box prompt）
│       ├── overlay_render.py   分割掩码叠加图 / 缩略图
│       └── routers/
│           ├── projects.py     /api/projects
│           ├── annotate.py     /api/annotate
│           ├── jobs.py         /api/jobs
│           ├── pipeline.py     /api/pipeline
│           ├── results.py      /api/results
│           ├── gpus.py         /api/gpus
│           ├── correct.py      /api/correct
│           └── tasks.py        /api/tasks
├── run_pipeline.py             阶段调度 CLI（stage: segment/prepare/train/infer/cycle/smooth/eval/all）
├── tap/                        pipeline 实现（stages、postproc、util）
├── workspace/<项目>/            每个项目的数据根（见 4.1）
└── outputs/                    （历史产物，GUI 不读写；不要改）
```

前端关键结构（`index.html` / `index_en.html` 同构）：

| 区段 | 内容 |
|---|---|
| 顶栏 | 项目选择、新建/删除、GPU 选择、语言 |
| 左侧栏 | 视频列表（train/test）、状态、标注入口 |
| 四个 tab | `Annotate` / `Pipeline` / `Results` / `Training`（变量名见 6.3） |
| 标注画布 | 帧图 + 掩码/预测叠加 + 点位编辑（SVG + 原生 canvas） |
| 右侧日志面板 | 当前 job 的 SSE 日志、阶段进度条、取消按钮 |
| 浮层 | 选锚推荐、自动种子、分割浏览、训练曲线 |

---

## 3. 运行时架构

### 3.1 请求链

```
浏览器 (Vue 单页)
   │  fetch /api/...
   ▼
FastAPI (uvicorn, 单进程, sync 路由跑在线程池)
   │  读 workspace/<项目>/project.yaml
   │  读/写 annotations/、outputs/、logs/
   ▼
本地磁盘
```

- 所有路由都是**同步函数**（除了 job 提交/取消/SSE），长任务不能让请求线程死等——除了少数明确设计成同步的（选锚、渲染、曲线解析），它们靠 3.4 的进度登记缓解。
- CORS 全开（开发方便）。

### 3.2 同步长任务 vs Job 队列

| 类型 | 例子 | 机制 | 前端反馈 |
|---|---|---|---|
| Job | segment / prepare / train / infer / cycle / smooth / all | `JobManager` 串行队列 + 子进程 + 日志文件 + SSE | 日志面板 + 进度条（`progress.py`） |
| 后台任务 | 选锚 | 立即返回 202 + daemon 线程（geom）/ 流水线子进程（dense），`tasks.py` 登记进度与 `result` | `waitTaskDone` 轮询 `/api/tasks/progress` 直到 done |
| 同步长任务 | 渲染视频、首次解析 tfevents | 请求内完成，`tasks.py` 登记进度 | 轮询 `/api/tasks/progress` + 局部进度条 |
| 快速请求 | 状态、标注读写、GPU、缩略图 | 直接返回 | 无进度 |

**不要把选锚/渲染改造成 Job**，除非同时改前端交互；现有设计是同步请求 + 进度轮询。

### 3.3 Job 生命周期（`jobs.py`）

1. `POST /api/jobs`（body: `project, stage, gpus, only?, shared_template?`）。同一项目同时只允许一个 queued/running job，否则 409。
2. `JobManager.submit()` 入队；`_run()` 在锁内串行执行：
   - 解析 `load_project()`；若 `web.repo_root` 指向别的工作仓库，用那边的 `run_pipeline.py` 和产物目录；
   - 组装命令：
     ```text
     <py> <repo>/run_pipeline.py --config <workspace>/<proj>/project.yaml \
          --stage <stage> --gpus <gpus> [--only ...] [--shared-template on|off]
     ```
     `--only` 只对 `segment/infer/correct/cycle/smooth` 生效（prepare/train 总是全量训练集）；`--shared-template` 只对 `infer/cycle` 生效；
     `--auto-prepare` 只对 `train/infer` 生效：提交时若 prepare 还没覆盖当前全部训练视频（没有 `preparation/material`、没有 `configs/data/generated_<name>.py`，或新增了训练视频），`run_pipeline` 会先把 `prepare` 插到 `--stage` 前面跑；已覆盖则直接跳过。prepare 自带导出清单，只补导新增/换了帧目录的视频，不会把已有 material 重复追加。
   - 再包一层 `job_runner.py`：`<py> job_runner.py <上面的命令>`；`TAP_JOB_RC_FILE` 指向 `<workspace>/<proj>/logs/.job_<id>.rc`，退出时写退出码。
   - `stdout/stderr` 直接重定向到 `logs/job_<id>_<stage>.log`（**不经过管道**，服务挂了任务照跑）；`start_new_session=True` 脱离服务进程组。
   - 写 running marker（pid + 日志偏移）；后台 `_tail_log` 增量读日志，喂给 `job.lines` 和 SSE。
3. `GET /api/jobs/{id}` 会调用 `refresh_progress()`（1s 缓存）更新百分比；`GET /api/jobs/{id}/stream` 是 SSE。
4. 取消：先 `SIGTERM` 进程组，超时再 kill；状态置 cancelled。
5. 服务重启：`recover_running()` 读 marker，pid 还活着就重新纳管；否则按 rc sidecar 判 `done/failed`；**rc 缺失视为 failed** 并写明原因。
6. 日志行会做清洗（去掉 tqdm 的 `\r` 进度条、ANSI、过长行），最多保留 `JOB_LOG_MAX` 行。
7. 自动处理通知：流水线用 `tap.util.gui_notice()` 输出 `[gui-notice] {...}`；`_append_line()` 解析到 `Job.notices` 并按 `key` 去重，原始日志仍保留。`status` / `done` SSE 都携带 `notices`，前端以 `job id + created_at + key` 再次去重后弹 toast。infer 后自动 cycle 对同一 ID 映射必须复用相同 key，避免重复提示。

### 3.4 进度系统（三层）

1. **Job 进度**：`progress.py::compute_progress()` 根据阶段扫描产物：
   - `segment`：masks 数 / 帧数
   - `prepare`：material 对数
   - `train`：最新 epoch / 总 epoch
   - `infer`：`*_pred.txt` 帧数 / 总帧数（注意排除 `<video>_smooth`）
   - `cycle`：`*_cycle.txt` 覆盖帧数 / 预测帧数
   - `smooth`：`<video>_smooth` 预测帧数 / 原始预测帧数
   - `eval`：日志里 `RMSE(all)=` 出现次数 / 带 `gt` 的测试视频数
   - 当前子阶段一律取日志里最后一个 `===== stage: X =====`（单阶段任务也会打标记）；因此 `train/infer` 自动补跑 `prepare` 时，进度条会自动切到 prepare 口径。
2. **内存任务进度**：`tasks.py` 的内存表（key 形如 `"<project>:anchor"`、`"<project>:render"`、`"<project>:tb"`）：
   - `start(key, label, total, **extra)` / `update(key, cur, total, label)` / `finish(key, ok, error, **extra)`；
   - 选锚把最终推荐列表放在 `finish(..., result=rows)` 里，随快照一起返回（顶层字段 `result`）；
   - `run_with_progress(cmd, key, env, timeout, parse)` 逐行读子进程输出并更新；
   - 只存内存，结束后保留 60s；服务重启即丢失。
3. **前端轮询**：`pollTask(key, onUpdate)` 每 700ms 请求 `GET /api/tasks/progress?key=...`，仅接受 `state === "running"` 的响应；`waitTaskDone(key, onUpdate)` 同样轮询，但会等到 `done`（返回快照）/ `failed`（抛错）。

### 3.5 前端状态

- 全局单例 `setup()` 返回巨量 ref/function（文件末尾 `return {...}`），模板全部在同一作用域。
- 项目切换由 `curProject` 触发 `watch`：重载配置、视频、提交流程、结果页、曲线。
- 标注数据按 `vkey()`（`role|video`）分桶缓存在 `store`，每帧每 kind 一份点集；另记 `savedFrame`、`dirty`。
- 当前视频/角色/帧：`curVideoName`、`curRole`、`frameIdx`；标注种类：`kind`（`prompt_points` / `anchor_points` / `shared_template_points` / `result_points` / `correct_points`）。

---

## 4. 数据模型

### 4.1 workspace 与项目目录

```
workspace/<项目名>/
├── project.yaml            项目配置（唯一权威）
├── annotations/            默认标注目录（可在 yaml 里改到别处）
│   ├── train_<video>_prompt_points.json
│   ├── test_<video>_anchor_points.json
│   └── ...
├── logs/                   job 日志 + .job_<id>.rc / running marker / jobs_history.jsonl
└── outputs/                （若未在 yaml 指定），实际产物根见 4.4
```

`Workspace.create_project()` 会建目录并写默认 yaml；`delete_project()` 删除整个项目目录（**不可恢复**）。

### 4.2 `project.yaml` 字段

以 `configs/project_template.yaml` 为准。常用结构：

```yaml
dataset:
  name: mouse                   # 数据集名 → 产物目录名、生成的 dataset config 名
  ids: [1, 2, 3, 4, 5]          # 个体 ID
  videos:                       # 新格式：统一列表
    - name: seg1
      role: train               # train | test（缺省 train）
      frames: /abs/path/frames  # 帧目录（GUI 写绝对路径）
      anchor_frame: 0
      prompt_points: /abs/..._prompt_points.json
      anchor_points: /abs/..._anchor_points.json
      shared_template_points: /abs/..._shared_template_points.json   # 可选
      gt: /abs/path/gt.csv      # test 可选，eval 用
  # 旧格式：train_videos + test_videos，代码仍兼容；新操作优先写 videos

outputs: /abs/path/outputs        # 可选，默认 <repo>/out 或 <project>/outputs（见 ProjectPaths）
segmentation: {sam3_ckpt: checkpoints/sam3.pt, ...}
preparation: {...}
training: {backbone: repvgg|hrnet, ...}
inference: {search_radius_px: 16, blackout_other_ids: true, draw_edge: true,
            shared_template_mode: auto|on|off, ckpt: best}
evaluation: {...}
web:
  repo_root: /another/worktree    # 可选：流水线与产物都在那个仓库
  python: /path/to/pipeline/python
  sleap_python: /path/to/sleap/python
```

要点：

- `dataset.name` 决定 `outputs/<name>/...` 和 `configs/data/generated_<name>.py`。
- `training.backbone != eloftr_full` 时日志目录会带 variant 后缀（`ProjectPaths.log_dir` 负责），GUI 里显示 ckpt 时以 `/status` 返回为准。
- 旧 yaml 只有 `train_videos/test_videos` 时，列表接口会合并返回；写回时保持原键，避免破坏老项目。

### 4.3 标注文件格式

三类持久标注（`annotate.py` 的 `_KINDS`）：

```json
// prompt_points（标注帧号字段是 ann_frame_idx）
{
  "ann_frame_idx": 12,
  "id_points": {
    "1": [[x, y], [x, y]],
    "2": [[x, y]]
  }
}
```

```json
// anchor_points / shared_template_points（字段是 frame）
{ "frame": 0, "id_points": { "1": [[x, y]] } }
```

- 坐标是**原图像素坐标**（前端按显示缩放换算）。
- `prompt_points` 存的是提示点（分割用）；`anchor_points` 存初始关键点（推理用）；`shared_template_points` 是"单模板"模式下的共用点位。
- 前端另有两种**运行期** kind：`result_points`（只读预测）和 `correct_points`（修正），它们不走 `/{kind}` 接口，而走 `/pred/*`。
- `prompt_points` 保存后点"复制到 anchor"会调用 `/apply_prompt_to_anchor`。

### 4.4 产物目录（按阶段）

以 `outputs/<dataset.name>/` 为根（`ProjectPaths.out`）：

| 阶段 | 路径 | 关键文件 |
|---|---|---|
| segment | `segmentation/<video>/masks/` | `frame_%06d_id_%02d.png` |
| prepare | `preparation/material/`、`preparation/background/<video>.jpg` | `*_mask.png` 对；训练池化背景 `material/background/background.jpg`；导出清单 `material/export_manifest.json` |
| prepare | `configs/data/generated_<name>.py`（在仓库内） | 训练数据配置 |
| train | `logs/<variant>/version_*/checkpoints/epoch=*.ckpt` | 即 `ProjectPaths.log_dir` |
| infer | `matches/<video>/id_XX/` | `frameB_%06d_id_%02d_pred.txt`、`*_cycle.txt` |
| smooth | `matches/<video>_smooth/id_XX/` | 同 infer；是纯旁路目录 |
| eval | `evaluation/<name>/...` | `per_video.csv`、`summary.json`、图表 |
| render | `rendered/<video>.mp4` | 轨迹视频 |

### 4.5 命名与索引不变量（最容易踩坑）

1. **mask 文件名索引 = 帧目录按名字排序后的位置**（0 基），不是帧文件自身的编号。
   `frame_000003_id_01.png` 对应排序后第 4 帧，即使帧文件叫 `000001.png`。
   选锚、预览配对、修图叠加都必须用排序位置，不能加 `frame_index_offset`。
2. `*_pred.txt` 的行顺序是帧顺序（`run_match.py` 追加写出），修正时按行号定位。
3. `cycle` 结果写在**原始** `matches/<video>/`（不是 `_smooth`）。
4. 平滑结果是 `<video>_smooth` 旁路目录：结果页/渲染优先读它；标注一改就要失效它（见 7）。
5. 视频同名目录判断必须小心：如果项目里真有一个叫 `<x>_smooth` 的视频，清除平滑时**不能**删同名视频目录（代码已有 409/跳过保护）。

### 4.6 路径解析与安全

- `configs._project_root()` 拒绝 `/`、`\`、`..`、绝对路径，且要求目录内有 `project.yaml`；get/delete 共用。
- 静态 SPA fallback resolve 后必须仍在 `dist/` 内（`is_relative_to`），防止 `../` 读到仓库其他文件。
- `/api/results/{project}/download` 只允许下载白名单目录内的文件；预览接口会校验文件名与 mask 配对。
- 视频/帧路径允许绝对路径（GUI 导入时写入绝对路径）。

---

## 5. API 参考

所有路由前缀：

| 前缀 | 模块 |
|---|---|
| `/api/projects` | `projects.py` |
| `/api/annotate` | `annotate.py` |
| `/api/jobs` | `jobs.py` |
| `/api/pipeline` | `pipeline.py` |
| `/api/results` | `results.py` |
| `/api/gpus` | `gpus.py` |
| `/api/correct` | `correct.py` |
| `/api/tasks` | `tasks.py` |

### 5.1 `/api/projects`

| 方法/路径 | 说明 |
|---|---|
| `GET ""` | 项目列表：`name, root, videos, n_frames_total, ids` |
| `POST ""` | 建项目 `{name, ids?}`；409 已存在 |
| `GET /{name}` | 项目详情：`name, root, cfg_path, raw`（raw 是 yaml 原样） |
| `PUT /{name}/config` | 整块覆盖 `project.yaml`（body 就是新 yaml） |
| `DELETE /{name}` | 删除整个项目目录（危险） |
| `POST /{name}/videos` | 追加帧目录条目：`source_frames`(必需), `role`, `video_name`, `prompt_points`, `anchor_points`, `anchor_frame`, `gt` |
| `POST /{name}/videos/import_file` | 从视频文件抽帧后追加：`video_path`, `role`, `video_name`, `fps` |
| `DELETE /{name}/videos/{role}/{video_name}` | 只改 yaml，不删帧 |

`import_file` 抽帧细节：ffmpeg `%05d.png`；长视频按时间切 N 段并行编码，再按段序重排成连续编号。

### 5.2 `/api/annotate`

| 方法/路径 | 说明 |
|---|---|
| `GET /{project}/{role}/{video}/list_frames` | 帧列表（文件名、数量、尺寸） |
| `GET /{project}/{role}/{video}/frame?filename=` | 单帧图片（防止穿越） |
| `GET /{project}/{role}/{video}/{kind}` | 读标注（kind 见 4.3；不存在返回空结构） |
| `POST /{project}/{role}/{video}/{kind}` | 写标注；会校验帧号与点格式；`.orig` 备份只在内容变化时创建 |
| `POST /{project}/{role}/{video}/apply_prompt_to_anchor` | prompt → anchor 复制 |
| `GET /pred/points/{project}/{role}/{video}?frame=` | 读该帧所有 ID 的预测点（0 基逻辑帧号） |
| `POST /pred/save/{project}/{role}/{video}` | 写回修正后的预测；同时失效平滑目录 |

保存标注或修正后，响应里会带 `smooth_invalidated`，前端据此提示"平滑结果已失效"。

### 5.3 `/api/jobs`

| 方法/路径 | 说明 |
|---|---|
| `GET ""` | 任务列表（每个都 refresh_progress） |
| `GET /{id}` | 单任务 |
| `POST ""` | `{project, stage, gpus?, only?, shared_template?}`；stage ∈ segment/prepare/train/infer/cycle/smooth/all |
| `POST /{id}/cancel` | 取消 |
| `GET /{id}/stream` | SSE：`log` 增量、`status`、`done`；响应头 `Cache-Control: no-cache`、`X-Accel-Buffering: no` |

Job 对象主要字段：`id, project, stage, status(queued/running/done/failed/cancelled), pct, progress{label,cur,total,pct}, pid, log_path, started_at, finished_at, return_code, error`。

### 5.4 `/api/pipeline`

| 方法/路径 | 说明 |
|---|---|
| `GET /{project}/status?videos=a,b` | 每个阶段的 `ready/done/blockers/detail/hint`；`videos` 只影响"未就绪"判断 |
| `POST /{project}/clear?stage=&video=` | 删除某阶段产物；infer 会同时删 `<video>_smooth`；同名视频冲突时 409 |
| `POST /{project}/shared_template` | 切换单模板模式（写 yaml 的 `inference.shared_template_mode`） |
| `GET /{project}/train_curve` | 解析 tfevents 返回 `runs[].scalars`；首次约 100s，走 `tasks` 进度 |
| `POST /{project}/suggest_anchor` | 选锚：`{video, method: geom|dense, top_n, gpu_id?, refresh?}`；**异步**：命中缓存直接 200 带 `recommendations`，否则 202 `{state:"running", task_key}`，结果从 `/api/tasks/progress` 的 `result` 取；geom 在 Web 后台线程（cv2），dense 在流水线环境子进程（需 ckpt + torch） |
| `POST /{project}/discover_instances` | SAM3 box 发现实例，返回候选框/预览（流水线环境） |
| `GET /{project}/discover_preview/{video}/{frame}` | 发现结果预览图 |
| `POST /{project}/auto_seed` | 自动生成提示点种子（基于发现框 + 掩码） |
| `GET /{project}/auto_seed_preview/{video}` | 种子预览 |

`clear` 的语义：只删产物，不删标注；删除后 `/status` 的 `done` 会变回 false。

### 5.5 `/api/results`

| 方法/路径 | 说明 |
|---|---|
| `GET /{project}/artifacts` | 各阶段产物统计（`scandir` 单遍 + 目录 mtime 签名缓存） |
| `GET /{project}/metrics` | eval 的 `summary.json` / `per_video.csv` |
| `GET /{project}/trajectories` | 轨迹列表（用于结果页/渲染下拉） |
| `GET /{project}/pred_list?video=&id=` | 预测帧号列表：按 ID 分组回 `{ids:[{id,dir_id,indices}], indices}`，文件名由前端按 `frameB_<frame:06d>_id_<id:02d>_pred.txt` 拼 |
| `GET /{project}/preview/{video}/{id}/{filename}` | 单帧预测叠加图（优先 `_smooth`；按排序位置配 mask） |
| `GET /{project}/preview_cycle/{video}/{id}/{filename}` | cycle 叠加图（读原始 match 目录） |
| `GET /{project}/download?path=` | 单文件下载（白名单） |
| `GET /{project}/download_zip?stage=` | 阶段产物打包 |
| `POST /{project}/render_video` | `{video, trail?, fps?}`；固定写 `rendered/<video>.mp4`；耗时走 `tasks` 进度 |
| `GET /{project}/rendered/{video}` | 下载渲染结果 |
| `GET /{project}/seg_overlay/{video}/{filename}` | 分割掩码叠加图 |
| `GET /{project}/seg_thumb/{video}/{filename}` | 分割缩略图 |
| `GET /{project}/seg_frames?video=&role=` | 分割浏览的帧列表 |

渲染参数：`--trail`、`--fps`、`--cycle-dir`、`--no-occlusion-hollow`；由 Web 端拼给 `render_video.py`。

### 5.6 `/api/gpus`、`/api/correct`、`/api/tasks`

| 接口 | 说明 |
|---|---|
| `GET /api/gpus/status` | nvidia-smi 解析：index/name/mem/util；失败返回空列表 + 错误信息 |
| `GET /api/correct/{project}/{video}` | 读修正缓存（按帧） |
| `POST /api/correct/{project}/{video}` | 写入/更新一帧修正 |
| `DELETE /api/correct/{project}/{video}/{frame}` | 删一帧 |
| `DELETE /api/correct/{project}/{video}` | 清空该视频修正 |
| `GET /api/tasks/progress?key=` | 内存任务进度；`done` 时可能带 `result`（选锚）；未知 key 返回 `{state:"unknown"}` |

---

## 6. 前端实现细节

### 6.1 技术形态

- 单文件 Vue 3（global build，`createApp({ setup(){...} })`），**没有构建步骤**，Tailwind 用本地 `vendor/tailwindcss.js`（运行时 JIT），Chart.js 画训练曲线。
- 两个 HTML 文件是**逐块对应的两份拷贝**：`index.html`（中文）、`index_en.html`（英文）。
- 修改时**必须两边同步**；只改一份会导致切换语言后功能缺失。可用 diff 对齐：

```bash
cd /mnt/vdc1/zichen_liu/trackanypoint/tap_web/frontend/dist
diff <(sed 's/[^ -~]//g' index.html) <(sed 's/[^ -~]//g' index_en.html) | head
```

### 6.2 模块级与 setup 级

- 文件里有三段 `<script>`：语言跳转、vendor 引入、主程序。
- 主程序结构：
  1. `const API = async (...)`：统一 fetch，自动加 `/api`，非 2xx 抛 `Error(detail)`；
  2. `const { createApp, ref, ... } = Vue;`
  3. `createApp({ setup() { ... return {...} } }).mount('#app')`
- `setup()` 内部按功能区排列：refs → computed → API 函数 → 事件处理 → `onMounted` → `return`。

### 6.3 四个 tab

顶层 `const tab = ref('annotate' | 'pipeline' | 'results' | 'training')`，模板用 `v-show="tab==='...'"` 切换。改 UI 时先确认改的是哪个 tab 的区块。

### 6.4 标注画布

- 帧图来自 `/api/annotate/.../frame`；叠加层是 SVG（点、线、ID 标签），底层帧用 `<img>`。
- 显示缩放与平移是前端状态；点击坐标要反变换回原图像素。
- 点选命中用显示坐标做阈值判断，再换算。
- `kind` 决定点集与保存接口；`result_points` 只读，`correct_points` 走 `/pred/*`。
- 切帧/切视频前若有未保存修改会拦截（`dirty` / `_maybeSaveBeforeLeave` 一类逻辑）。
- 运行 `segment` / `infer` / `all` 前，`runStage()` 先调用 `_autoSaveBeforeRun()`：只保存当前视频中与本次流程相关、且由 `dirty` / `unsavedFrames` 标记为未保存的标注；成功后弹出自动保存 toast。segment 保存 prompt/correction，infer 按逐 ID/单模板模式保存对应关键点，all 两类都保存。任一保存校验或 API 失败必须中止，不得继续 `POST /api/jobs` 使用旧标注运行。
- 掩码叠加、预测叠加的**配对规则**见 4.5 第 1 条。

### 6.5 Job 与日志

- 提交 stage 后把 job id 存入本地状态，`EventSource` 连 `/api/jobs/{id}/stream`，增量追加到 `jobLog` 数组。
- `status` / `done` 事件除状态和进度外还携带 `notices`；`_showJobNotices()` 将 ID 自动匹配、按标注 ID 推理、自动选择推理模式、自动 prepare、背景回退等自动处理弹为 warning/info toast，不能只写日志。
- 日志面板有自动滚底、暂停滚动、清空、取消按钮。
- 断线重连/刷新后通过 `GET /api/jobs` 找回当前 job。

### 6.6 结果页与渲染

- 视频下拉来自 `/trajectories`；单帧预览按 `frameB_*_pred.txt` 文件名构造 URL。
- 选"平滑"时读 `_smooth`（若存在），界面上标注数据来源。
- 渲染按钮调用 `POST /render_video`，进行中显示进度条（`rv.prog`），完成后 `<video>` 指向 `/rendered/<video>`。

### 6.7 训练曲线

- `loadCurves()` → `GET /train_curve`；返回 `runs[].scalars{tag: [{step,value}]}`。
- 用 Chart.js 画多 run 对比；run 选择、tag 过滤在本地状态。
- `curveLoading` / `curveProg` 显示首次解析进度；解析期间不显示"还没有训练日志"。

### 6.8 进度 UI 的统一写法

新增同步长任务时照抄现有模式：

```js
const stopPoll = pollTask(`${curProject.value}:<kind>`, p => {
  obj.prog = { pct: p.pct || 0, label: p.label || '', elapsed: p.elapsed || 0 };
});
try { const r = await API(...); }
finally { stopPoll(); busy.value = false; }
```

后端配合：请求开始时 `start_task(key, label, total)`，过程中 `update_task(...)`，结束 `finish_task(key, ok, error)`；子进程用 `run_with_progress(cmd, key, parse=...)`。

### 6.9 Toast / 未保存拦截 / 快捷键

- 顶部/角落 toast（`notify` 类函数）用于成功/失败提示。
- 切换视频、刷新结果、删除项目等操作前检查未保存标注。
- 画布快捷键（删除点、切帧等）集中在 `keydown` 处理里；改键位先搜 `addEventListener('keydown'`。

---

## 7. 关键不变量与易错点（改动前必读）

1. **mask 索引 = 排序位置**（4.5-1）。选锚、预览、叠加图都依赖它。
2. **不要给 mask 索引加帧偏移**；不同帧目录起始编号可以不同。
3. 平滑目录是旁路：`<video>_smooth`。结果/渲染优先读它，cycle 仍读原始目录。
4. 标注保存/修正保存后要删除对应 `<video>_smooth`（`_invalidate_smooth()`）；否则结果页会展示旧平滑。
5. 删除 infer 产物时要连 `<video>_smooth` 一起删；但如果项目里真的存在同名视频，必须跳过（已有保护）。
6. 训练用**池化**背景 `material/background/background.jpg`；推理用**每个视频自己的** `preparation/background/<video>.jpg`。不要统一成一张。
7. `_has_stage_artifacts("infer")` 必须排除 `*_smooth`，否则清 infer 后仍显示完成。
8. job 子进程必须经 `job_runner.py` 写 rc sidecar；服务重启后的 done/failed 判定依赖它，缺失 rc 按 failed。
9. 任务进程用 `start_new_session=True` 且日志直写文件；不要改回管道，否则服务重启会带走任务/丢日志。
10. SSE 响应必须带 `X-Accel-Buffering: no`，否则反代下日志不实时。
11. 前端 HTML 强制 no-cache，vendor 可缓存；新增静态资源放 `dist/` 并通过 SPA fallback 访问。
12. 中英两份 HTML 必须同步修改。
13. `project.yaml` 的 `dataset.name` 决定所有产物路径；改名等于换一套产物。
14. 旧配置 `train_videos/test_videos` 仍要兼容；`videos` 里用 `role` 区分。
15. `eval` 不接 `--only`：`stage=all` 时会评估所有带 `gt` 的测试视频。
16. dense 选锚必须用**不带关键点约束**的 plain config（`eloftr_full` / `eloftr_full_hrnet`），否则空 keypoints 下匹配为空。
17. dense 选锚的 ckpt 取 `log_dir` 下最新 `version_*/checkpoints/epoch=*.ckpt`。
18. 渲染视频用 `cv2`，可在 Web 环境跑；但如果项目 `web.python` 指向别的环境，注意依赖。
19. 所有用户输入路径都要走 `ProjectPaths.resolve()`/安全性校验，别直接拼。
20. 不要手动改 `outputs/`（尤其 `matches/` 的文件名/行序），否则进度、预览、修正都会错位。

---

## 8. 测试与自检手册

### 8.1 静态检查

```bash
cd /mnt/vdc1/zichen_liu/trackanypoint
/mnt/vdc1/zichen_liu/miniconda3/envs/mutracker_web/bin/python -m py_compile \
  tap_web/backend/*.py tap_web/backend/routers/*.py
/mnt/vdc1/zichen_liu/miniconda3/envs/mutracker_web/bin/python -m pyflakes \
  tap_web/backend/*.py tap_web/backend/routers/*.py
```

已知历史告警（不算新问题）：`anchor_select` 的 torch F401、`results.py` 局部 `Response` 重定义、`pipeline` 的 `sleep_env` 未用、`util.py` 的 `import os` 未用。

### 8.2 后端冒烟（不启动服务）

```python
# /tmp/smoke.py
import sys
sys.path.insert(0, "/mnt/vdc1/zichen_liu/trackanypoint")
from fastapi.testclient import TestClient
from tap_web.backend.app import create_app

c = TestClient(create_app())
print(c.get("/api/health").json())
print(c.get("/api/projects").json())
print(c.get("/api/tasks/progress", params={"key": "x"}).json())
```

```bash
/mnt/vdc1/zichen_liu/miniconda3/envs/mutracker_web/bin/python /tmp/smoke.py
```

注意：`TestClient` 不会启动 lifespan 里的 `recover_running()` 之外的后台任务；不要用它测真实长任务。

### 8.3 前端 JS 语法检查

`/mnt/vdc1_zichen_liu/tmp/shots/check_js.py`（Trae 自带 node）：

```python
import re, subprocess, sys, tempfile, pathlib

NODE = "/home/zichen_liu/.trae-cn-server/bin/stable-78c49f9f18ef8b2f4ccc63650193feb66afcbfb7-debian10/node"

for f in ["index.html", "index_en.html"]:
    src = pathlib.Path(f"/mnt/vdc1/zichen_liu/trackanypoint/tap_web/frontend/dist/{f}").read_text()
    scripts = re.findall(r"<script(?:\s[^>]*)?>(.*?)</script>", src, re.S)
    big = max(scripts, key=len)
    tmp = pathlib.Path(tempfile.mkstemp(suffix=".js")[1])
    tmp.write_text(big)
    r = subprocess.run([NODE, "--check", str(tmp)], capture_output=True, text=True)
    print(f, "->", "OK" if r.returncode == 0 else "FAIL")
    if r.returncode:
        print(r.stderr[:2000])
    tmp.unlink()
```

### 8.4 端到端手测清单（改完核心功能后）

1. 新建项目 → 加帧目录 → 列表出现。
2. 标注 prompt → 保存 → 刷新页面仍在。
3. 复制到 anchor → 抓取 anchor 图。
4. 提交 segment → 日志滚动、进度条前进、产物出现。
5. prepare/train/infer（可用小数据或已有项目跳过部分阶段）。
6. 结果页预览、下载、修正一帧 → 平滑目录被删（日志/提示可见）。
7. 选锚 geom（小视频）→ 进度条按帧前进；dense（有 ckpt）→ 显示"粗筛/加载模型/GPU 打分"。
8. 渲染视频 → 进度按帧前进 → 播放。
9. 训练曲线 → 首次显示解析进度，之后秒开。
10. 中英文两版各点一遍上述路径。

### 8.5 日志位置

- job：`workspace/<proj>/logs/job_<id>_<stage>.log`
- job 历史：`workspace/<proj>/logs/jobs_history.jsonl`
- 服务端 stdout（uvicorn）：用户启动终端

---

## 9. 常见开发任务 SOP

### 9.1 加一个 API

1. 在对应 `routers/*.py` 加同步函数（注意路由顺序：具体路径放在 `/{kind}`、`/{name}` 这类通配之前）。
2. 路径参数要校验（项目名、视频名、文件名）。
3. 在 `frontend/dist` 两个 HTML 里加调用与状态。
4. `py_compile` + TestClient 冒烟 + 手动点一遍。

### 9.2 加一个流水线阶段

1. `tap/stages/<stage>.py` 实现；
2. `tap/stages/__init__.py` 注册；
3. `run_pipeline.py` 的 `STAGES`/分支/`--stage` 支持；
4. `tap_web/backend/jobs.py` 的 `STAGES` 列表；
5. `progress.py` 的 `_STAGES` 与计数规则；
6. `/status` 增加 ready/done/blockers/detail；
7. `/clear` 增加产物清理；
8. 前端 stage 卡片、`STAGE_LABELS`、清除按钮；
9. 中英两份同步。

### 9.3 给同步长任务加进度

照 6.8：后端 `start_task/update_task/finish_task`（子进程用 `run_with_progress`），前端 `pollTask` + 进度条；任务结束务必 `finish_task`，轮询务必在 `finally` 停止。

### 9.4 排查"卡住了"

1. 看 `workspace/<proj>/logs/job_*.log` 最后几十行；
2. `GET /api/jobs` 看 `status/pct/progress`；
3. 检查 pid 是否还在、GPU 是否忙（`nvidia-smi`）；
4. 若是同步任务，看 `/api/tasks/progress?key=...` 的 `label/elapsed`；
5. 服务重启后任务变 failed 且 rc 缺失 → 说明 job_runner 没跑起来（解释器/命令错误，看日志头）。

### 9.5 修改项目配置结构

1. `configs.py::write_default_project_yaml()`；
2. `configs/project_template.yaml`；
3. `project_paths.ProjectPaths`（如果新增路径字段）；
4. 向后兼容旧 yaml（`videos` vs `train_videos/test_videos`）；
5. GUI 表单与 `/status`；
6. `docs/Tutorial.md` 的 YAML 说明同步更新。

---

## 10. 当前状态与待办

### 10.1 最近完成（2026-11-30）

- 选锚与插件原版严格对齐（几何特征、权重、bend、mask 索引）。
- 一批 B1-B15 bug 修复（路径穿越、smooth 失效、单视频清理、config 校验等）。
- 全链路进度补齐：
  - `tasks.py` 内存进度 + `/api/tasks/progress`；
  - 选锚（geom 按帧、dense 分阶段）、渲染（按帧）、训练曲线（按 run + 已用时）；
  - `progress.py` 覆盖 `cycle` / `eval`。
- 选锚请求不再阻塞：
  - `POST /suggest_anchor` 立即返回 202，后台 daemon 线程计算，前端轮询 `tasks` 拿 `result`；
  - geom 结果按「帧目录 / mask 目录 mtime + ID」缓存到 `outputs/<dataset>/.cache/anchor_geom_<video>.json`，重复点击直接命中；`refresh: true` 可强制重算；
  - 同项目同时只跑一个选锚任务，相同参数重复请求复用，不同参数返回 409。
- train / infer 自动补 prepare：
  - `run_pipeline.py` 新增 `--auto-prepare`，`jobs.py` 对 `train/infer` 任务自动追加；
  - "已准备"判定 = `preparation/material` 有帧对 + `configs/data/generated_<name>.py` 存在 + **当前全部训练视频都已导出**（`tap/stages/prepare.py::plan_prepare`，状态页与 `run_pipeline.prepare_ready` 共用同一口径）；
  - prepare 维护导出清单 `preparation/material/export_manifest.json`（每个训练视频记录 frames 路径 + 实际导出的 material 编号）。重跑时已导出的视频直接跳过，只补导新增视频；帧目录变了的视频会先删掉清单里记录的那批文件再重导，所以新增/替换训练视频都不会产生重复帧；
  - 老项目没有清单时用 `preparation/prepare_<video>.log` 判断该视频是否导出过；连日志都没有则保守认为全部已导出（宁可漏掉新视频，也不能重复追加老数据）。首次带清单运行时会自动补一份 legacy 基线（编号记 `null`，无法安全重导时会报错提示清空 prepare）；
  - 未准备时输入校验会把 `prepare` 纳入（train 现在会提前检查 frames 目录是否存在）；
  - 背景提取遇到还没分割的视频（没有 mask）只跳过它自己的 `background/<video>.jpg`，推理会退回池化背景；不会让 auto-prepare 失败；
  - 重新生成 val 对时 genval 带 `--overwrite`，增量 prepare 重跑不会因 `val_pairs` 非空而失败。
- 运行前自动保存与自动处理可见化（2026-12-02）：分割/推理/全流程提交前自动保存当前视频相关未保存标注并提示，失败则取消提交；ID 自动匹配等自动处理通过 Job notices + SSE 弹出中英双版 toast，并对 infer/cycle 重复通知去重。
- 多视频导入（`POST /api/projects/{name}/videos`、`/videos/import_file`）已实测：重名 409、非法 role/目录 400，抽帧落到 `data/<video>/frames/%05d.png`；多 train 视频 prepare 的 material 编号按视频连续分配、background 逐视频 + 训练集池化、val 集按全量 material 重建。
- 结果页性能：
  - `artifacts` 改 `scandir` 单遍统计并按目录 mtime 签名缓存（mouse 级 90 万文件：2.7s → 0.06s）；
  - `pred_list` 从"每文件一条对象"改成按 ID 分组回帧号（mouse 5×15000 帧：约 7MB → 470KB），文件名由前端拼。

### 10.2 已知问题 / 可改进

- dense 选锚子进程超时固定 1800s。
- 前端两个 HTML 重复度高，长期可考虑抽公共 JS/构建，但当前刻意保持"无构建、双份拷贝"。
- `Phase` 文案中英混用：部分后端 hint 是英文，前端直接展示。

### 10.3 交接注意

- **不要**主动 `git commit/push`。
- **不要**重启用户正在跑的服务；改完告知需要重启。
- **不要**修改 `outputs/` 里的既有产物做"修复"。
- 动 `frontend/dist` 时同时改 `index.html` 与 `index_en.html`。
- 需要新依赖时优先装进 `mutracker_web` 环境（Web 侧）或 `mutracker`（流水线侧），不要混装 torch 到 Web 环境。
