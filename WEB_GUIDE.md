# Mutracker Web GUI Guide

> **English** | [中文](WEB_GUIDE_CN.md)

## 1. Prerequisites

### Hardware

| Item | Requirement |
|---|---|
| GPU | NVIDIA GPU with CUDA 12.1+ for segmentation / training / inference; ≥ 24 GB VRAM for full training |
| CPU | 4+ cores (segmentation is frame-by-frame serial; multi-GPU DDP training benefits from higher bandwidth) |
| Memory | ≥ 32 GB for short sequences; segmentation of 10k-frame videos grows to **~180 GB** (frame cache ≈ 6 MB/frame in fp16, linear growth — verify available headroom) |
| Storage | Use a data disk. **Do not write to the root partition `/`** — Chromium temp files, pip caches, etc. should all go to the data disk |

### Software

- Python ≥ 3.10
- CUDA Toolkit 12.1+ / PyTorch with CUDA wheels
- ffmpeg (optional, for frame extraction on video import): `apt install ffmpeg`
- Browser: Chrome / Edge / Firefox (recent version)

### Python dependencies

The web service itself has light dependencies; pipeline stages additionally need torch + SAM3:

| Module | Purpose | Belongs to |
|---|---|---|
| fastapi / uvicorn | Web backend | Web |
| pyyaml | Read/write project.yaml | Web |
| numpy | Numerical operations | Web |
| opencv-python-headless | Render segmentation preview overlays (in-process, required) | Web |
| requests | Health checks, etc. | Web |
| torch (≥2.1, CUDA) | Segmentation / training / inference | **Pipeline env** |
| sam3 | SAM3 segmentation | **Pipeline env** |
| opencv-python | Segmentation / inference / trajectory video rendering | **Pipeline env** |
| tensorboard / tensorboardX | Training logs + curve reading | **Pipeline env** |

Two conda environments are recommended (cleaner separation: the web env needs no torch, the pipeline env installs no web deps). Authoritative install instructions are in the "Installation" section of `README.md`; both environments are pinned in `environments/*.yml`:

```bash
# 1) Pipeline env (Python 3.8 + torch 2.4.1/cu121 + SAM3) — segmentation/training/inference/cycle
conda env create -f environments/mutracker.yml

# 2) Web service env (Python 3.12, no torch; ships cv2 for in-process overlay rendering)
conda env create -f environments/mutracker_web.yml
```

> Note: preview rendering now runs **in-process** (`tap_web/backend/overlay_render.py`),
> so the service env must have cv2. Starting with an interpreter without cv2 makes
> segmentation preview return 500 with "please start the service with the mutracker_web env".
> Keep cv2 aligned with the pipeline env `mutracker` (4.12).
> `tensorboard` only needs to be installed in the pipeline env (the web app reads event files in a subprocess).

### SAM3 weights

`sam3.pt` (~3.4 GB) is not distributed with this repository; download it from the official HuggingFace repo `facebook/sam3`:

```bash
# Option A: official CLI (hf in recent versions, huggingface-cli in older ones)
hf download facebook/sam3 sam3.pt --local-dir checkpoints

# Option B: plain Python (independent of CLI version)
python -c "from huggingface_hub import hf_hub_download as d; print(d('facebook/sam3', 'sam3.pt'))"
```

Place it at `checkpoints/sam3.pt`, or set "Segmentation SAM3 weights" in Settings (`segmentation.sam3_ckpt`); the `SAM3_CHECKPOINT` environment variable also works.
Resolution order: `SAM3_CHECKPOINT` > `<repo>/checkpoints/sam3.pt` > `~/.cache/modelscope/hub/models/facebook/sam3/sam3.pt`.

## 2. Starting the Web Service

```bash
cd /path/to/Mutracker

# Activate the web-service env first (must be mutracker_web: it ships cv2; an env without cv2 makes segmentation preview return 500)
conda activate mutracker_web

# Foreground (required: live logs, Ctrl+C to stop)
python -m tap_web --host 0.0.0.0 --port 8899
```

> **In IDE port-forwarding mode, `nohup` / background startup is not supported.** The server itself starts and listens fine under
> `nohup ... &`, but browser access relies on the **IDE's port forwarding**: in this setup a detached background
> process is normally not forwarded to your local browser, so the page will not open. Keep the service in the
> foreground. If you really need a persistent background service, forward the port yourself and open it:
> `ssh -NL 8899:127.0.0.1:8899 <server>`, or manually forward 8899 in the IDE Ports panel.

> If `conda: command not found` or `activate` is unavailable, run
> `source "$(conda info --base)/etc/profile.d/conda.sh"` first (or `conda init bash` and reopen the terminal), then `conda activate mutracker_web`.
> Do not hard-code `.../envs/mutracker_web/bin/python`: activate the env, then launch with `python`, so subprocesses and dependencies all come from the same env.

Then open: http://127.0.0.1:8899

The default project workspace is `<repo>/workspace`. Override it with `--workspace /path/to/workspace`
or the `TAP_WORKSPACE` environment variable (required when running from a pip-installed package).

### Stopping the Web Service

```bash
# Foreground: Ctrl+C

# If started in the background/tunnel: find the PID by port (recommended, avoids killing other python processes)
ss -ltnp | grep ':8899'

# One-liner: kill the process listening on 8899
kill $(ss -ltnp 2>/dev/null | grep ':8899' | grep -o 'pid=[0-9]*' | head -1 | cut -d= -f2)

# Fallback: match the command line
pkill -f "python -m tap_web --host 0.0.0.0 --port 8899"

# Confirm the port is released (no output means stopped)
ss -ltnp | grep ':8899'
```

Backend changes under `tap_web/backend/` require a restart (no hot reload); frontend-only changes to `frontend/dist/index.html` only need a browser refresh.

### Job and service lifecycle

- **Jobs are decoupled from the web service**: every pipeline job (segment/prepare/train/infer) starts as an independent process in its own session. `Ctrl+C` or `kill` on the web service **does not interrupt a running GPU job** — it keeps running and keeps writing logs and outputs.
- **Automatic recovery after restart**: on start, each job writes a marker to `<project>/logs/running/<job_id>.json` (pid, log path, log offset). When the web service starts it scans these markers: still-running jobs are re-adopted by the GUI with progress bars and log tailing restored; finished markers are cleaned up.
- **Progress is recoverable**: segmentation/preparation/inference progress is computed from on-disk artifacts, so it is recalculated correctly after a restart without relying on service memory.
- Job details: logs at `<project>/logs/job_<job_id>_<stage>.log`, history at `<project>/logs/jobs_history.jsonl`.

> Note: only jobs **submitted after a restart** get this decoupling + recovery behavior; jobs started by an older service instance are not recovered across restarts.

### Logs and progress display

- **tqdm progress lines are sampled at 5%**: segmentation/correction emits `propagate in video: N/M` for every frame (a dozen lines per second), which would overwhelm the browser main thread. Only 5% milestones are kept (200/2000, 400/2000, …); use the card progress bar for exact progress.
- **ANSI control characters are stripped**: tqdm redraw sequences such as `\x1b[A` and hidden-cursor codes no longer produce garbled lines.
- **Only the last 2000 log lines are kept**: long jobs cannot grow memory/SSE unboundedly, and the frontend only renders recent lines.
- **Progress comes from on-disk artifacts**: segment = frames covered by masks, prepare = material pairs, train = completed epochs, infer = prediction files, correct = frames in `masks_corrected`.

### Configuring the pipeline interpreter

The GUI auto-detects a torch-capable interpreter: the current one first, then conda envs such as `mutracker`. **No configuration is normally needed.** To override:

- Env var (effective after restarting the web service): `export TAP_PYTHON=/path/to/mutracker/python`
- Or set `web.python: /path/to/python` in `project.yaml`; it takes precedence over the env var

### Accessing the page (local / SSH / IDE)

The service listens on `0.0.0.0:8899`, but whether the page opens depends on **which machine the browser runs on** and whether the port is reachable. Three cases:

**A. Local run (browser and service on the same machine)**
Just open http://127.0.0.1:8899 — no forwarding needed. Here `nohup` background startup works fine:

```bash
conda activate mutracker_web
nohup python -m tap_web --host 0.0.0.0 --port 8899 > tap_web.log 2>&1 &
```

**B. SSH terminal to a remote server (no IDE)**
Your local browser cannot reach the server's `127.0.0.1:8899` directly; create an SSH tunnel:

```bash
# Run on YOUR LOCAL machine (not on the server)
ssh -NL 8899:127.0.0.1:8899 <user>@<server>
```

Keep that ssh connection open, then open http://127.0.0.1:8899 in your local browser.
In this mode, `nohup` background startup on the server is completely fine (forwarding is handled by the local ssh, regardless of whether the server process runs in the foreground).
> Alternative: if the server's 8899 is directly reachable from your network (same LAN / firewall opened), you can open `http://<server-ip>:8899`; but the service has no authentication, so do not expose it to the public internet.

**C. IDE (Trae / VSCode) remote**
Use the IDE's port forwarding: `Cmd/Ctrl+Shift+P` → **Ports: Focus on Ports View** → **Forward a Port** → `8899`,
then open http://127.0.0.1:8899 . In this mode keep the service in the **foreground** (see the startup note above).

> Summary: local runs open directly; for remote runs you must forward 8899 to your local browser (SSH tunnel or IDE forwarding). Whether `nohup` works depends only on "who forwards the port" — local / SSH tunnel: fine; IDE forwarding: keep foreground.

## 3. Quick Start

> **Built-in tutorial**: the **📖 Guide** button in the top bar opens the right sidebar, which follows the current step with a short "Main flow" plus a few "Optional" notes. Switch to the **Log** tab for the job log; ✕ collapses the sidebar.

### 1. Create a project

Left sidebar → **+ New project**, enter a name only. IDs are no longer entered at creation time or maintained in Settings: they are managed per video on the annotation pages, so different videos may have different ID counts, and switching to a video loads that video's own IDs.

### 2. Load videos

Open the project → **① Load video** page:

- **Option A — import a video file (auto frame extraction)**: external videos default to the repo-level `videos/` directory (`/mnt/vdc1/zichen_liu/trackanypoint/videos/` on this machine, created automatically on first browse); in **Import from video**, enter the repo-relative path `videos/clip.mp4` (the bare file name or an absolute path also works, and **Browse…** lists candidates), optionally set a short name and **fps** (extraction rate; empty = source frame rate), then click **Import & extract**. ffmpeg writes frames to the project's `data/<short name>/frames/` and updates project.yaml.
  Long videos (> 5 s) are split into N time segments encoded in parallel and reordered afterwards; frame numbering and order match the single-process result exactly.
  **Workers** empty = auto (half the CPU cores, max 8). Measured on 2048×1536: ~**4.5×** speedup with 8 workers (600 frames 7.9s → 1.7s).
- **Option B — import an image folder**: if frames already exist, put the folder in the repo-level `videos/` inbox and pick it with **Browse…** (or type just its name) under **Import from an image folder** (files named `00000.png`, `00001.png`, … in order), then click **Add**. JPG/JPEG frames are converted to PNG automatically, with a progress bar during import.

**Using Browse… (path picker)**: the picker lists paths on **the machine running the backend** — the machine
where μTracker and your projects actually live — rather than files chosen from your own file dialog. If you
started the service locally, that machine is simply your own computer; if it runs on a remote server, it is
that server. Its search scope is a single place — the repo-level `videos/` inbox:

- drop **video files** there to have them extracted on import;
- drop **image folders** (a directory of `00000.png`, `00001.png`, …) there too, if the frames already exist.

Nothing else is scanned, and both kinds are listed together, so you can always pick from the list instead of
typing a path. The folder is created automatically the first time the picker is opened; the project's own
working directories are internal and never appear here. Use the **Video / Frames** filter to narrow the list,
click a row to fill the path field, then confirm the import as described above. Paths can also be typed directly:
absolute, relative to the repository root (`videos/clip.mp4`), or just the file name, which is looked up in
`videos/` first.

The same page also offers **Import an existing ckpt (skip training)**. Add at least one video (training and inference share the same set — this project uses self-supervised training).

### 3. Annotate (Prompt points for segmentation)

**② Segmentation & data prep** page:

- Pick a video at the top → select an ID in the right panel → click on the canvas to add keypoints; right-click removes the last point.
- ➕ **Add ID** appends the next number (8 → 9 → 10 …); ✏️ **Rename** and ➖ **Delete ID** sit next to it. IDs are stored per video, so each video can have its own set.
- Click 💾 **Save** after annotating each frame; Prompt points are the seeds for segmentation.

**Annotation shortcuts**: `←`/`→` previous/next frame · `1–9` switch ID · `Ctrl+S` save current frame · `Ctrl+Z` undo / `Ctrl+Y` redo (undo/redo apply to the current frame only and are cleared when switching frame or mode).

**Minimum annotation**: segmentation only needs **Prompt** points; **Anchor / template** points are only used during **inference**, so you can add them after the segmentation result looks right.
(The pipeline validates inputs per stage: `segment` is not blocked by missing anchors; they are only required by `infer`.)

Annotation files live in `<project>/annotations/`, e.g. `train_<video>_prompt_points.json`, `train_<video>_anchor_points.json` (test videos use the `test_` prefix).
Saving writes the path back into the matching video entry of `project.yaml`, so the pipeline reads exactly what you just saved.

**Refine segmentation**: if some frames end up with wrong masks, use **Refine segmentation (optional, last step)** at the bottom of the ② page:

- Choose "positive point (on target)" or "negative point (false-positive region)", then click on the canvas; positive points are filled colored dots, negative points are red crosses.
- You can add points for multiple IDs on the same frame (switch IDs in the right panel); click 💾 **Save** when done (writes `<project>/annotations/video_<video>_correct_points.json`).
- **Save all**: **💾 Save all (N frames)** writes every modified frame at once; shows "✔ all correction points saved" when nothing is pending.
- The "corrected frames" row lists all corrected frames (click a number to jump, ✕ to delete that frame's corrections).
- Click ⚡ **Re-run segmentation with corrections** (unsaved frames are flushed automatically) to submit a `stage=correct` job. Semantics are "replay + correct":
  seed from the first frame with the original masks and propagate forward to the first corrected frame (building the track; this pass is not written to disk),
  then apply point-prompted correction to the **already tracked mask** at the corrected frame, and continue propagating.
  So a corrected frame's mask builds on its own existing track rather than being re-segmented from scratch.
  **Masks before the first corrected frame stay unchanged** (no backward re-tracking: measured backward rewriting drops IoU to ~0.76 and shrinks area by ~19%); multiple corrected frames are handled in frame order.
  Old masks are backed up as `masks.bak_<timestamp>`; the stale `masks_swapfix` is removed by default (no longer rebuilt — prepare falls back to the corrected masks; enable "re-run ID-swap check on correct" in Settings to rebuild it).
- The segmentation preview dialog also offers **🔧 Correct this frame** (jump to the matching frame on the annotation page) and **⚡ Re-run with corrections**.
- 1–3 positive points are enough for fine adjustment (place them on the target); add negative points for false positives. Because correction works on the original mask, a single point will not turn a whole worm into a huge background blob.
- After re-running, **prepare / train / infer must be re-run** (masks changed, old artifacts no longer match).

**Refine predictions**: inference writes one prediction file per frame and ID. If a few frames are off, open the **Fix tracks** step (optional, step 7):

- The current frame's `frameB_<frame>_id_<ID>_pred.txt` is loaded for every ID and drawn on the raw frame (the anchor frame itself has no `frameB` file — it is the template, so edit it in **Label all animals** / **Label one animal** mode).
- **Click a point to select it, then click the correct location** to move it there. Dragging a point also works; right-click cancels the current selection.
- 💾 **Save corrections** writes the coordinates back into the prediction files in place. Row count is fixed (one row per anchor keypoint); points cannot be added or deleted, only moved.
- The first edit of a file leaves `<file>.orig`; ↺ **Restore predictions** returns that frame to the pre-edit state (including the occlusion sidecar).
- Edited rows also reset their occlusion cycle value to 0, so a manually placed point is drawn solid instead of hollow.
- Because corrections live in the prediction files, the trajectory video, frame downloads and evaluation all read them directly — there is no separate merge step.
- Re-running inference overwrites the corrections; the `.orig` backups go with them.

**Annotation helpers**:

- **Select mode** (switch in the right panel): when on, clicking only selects an existing point and never adds one; when off, every click adds a point (duplicates at the same position allowed). Recommended for dense point sets.
- **Delete ID**: removes that ID's points from Prompt / Label-all-animals / Label-one-animal / Refine-segmentation annotations and renumbers the remaining IDs automatically.
- **Add, remove, and rename IDs here only**: each save writes that video's `ids` back to `project.yaml`; neither project creation nor Settings maintains an ID list, and each video can have a different count.
- **Label one animal** (shared template, the default mode on the ④ page): no ID selection is shown — just click on the canvas. At inference the template is matched against every instance in every frame, and outputs are named by instance mask ID; annotation ID 1 is auto-aligned to a mask ID (e.g. 3_part01 maps 1 → 4). Saved to `annotations/train_<video>_shared_template_points.json`, independent of Label-all-animals annotations.
- **Auto-discover**: in Prompt mode on the ② page click **Auto-discover**. The backend derives a sample box from the current ID's mask (or from the bounding box of existing points), then SAM3 finds all same-class instances in the current frame; candidates appear as cyan hollow circles with numbers. Candidates are suggestions only — click **Accept selected** to write them into the current frame; **Select all / Clear** are also available. A persistent SAM3 worker is kept warm: ~13 s on the first call, sub-second afterwards.
- **Suggest anchor frame (🎯)**: in the ② or ④ annotation toolbar click **🎯 Suggest anchors** and pick one:
  - **Geom (seconds)**: mask-shape features only, no GPU.
  - **Geom + Dense (GPU)**: geom shortlists 30 candidates, then EloFTR matches each against 10 uniformly sampled reference frames (12 query points sampled along the mask PCA axis, 8 px alignment threshold, `score = z(hits) + 0.5 × z(mean conf)`). Requires the torch pipeline env; slow on long videos.
  Both require existing segmentation masks for that video; the popup lists candidate frames with scores, and clicking one jumps to that frame. It stays inside the viewport.
- **Clear per video**: segmentation / inference / occlusion artifacts can be cleared for the selected video only, leaving other videos untouched; prepare and train clear the whole project.

**Annotation validation (fail fast, no silent fallbacks)**

- Prompt / anchor / template annotations must live on **one seed frame**. If points exist on several frames, saving is rejected with the frame list; the **Clear other frames** button next to Save removes the others.
- Saving is also rejected for an out-of-range frame, an annotation where no ID has any point, or non-finite coordinates.
- Segmentation, inference and occlusion re-validate the file before running: multi-frame structures (`frames` / `frame_points`), points outside the image, or malformed `[x, y]` entries abort with the offending file and position.
- Not every configured ID needs points (an ID may appear later or be untracked in this run), but a file with **no points at all** is rejected.
- Legacy files without a frame field (e.g. manyfly 20-segment anchors) are treated as frame 0 to stay compatible.

### 4. Segment

The **② Segmentation & data prep** page has three entries in its top toolbar:

- **Auto-segment** (auto seed): fully automatic — tries a list of text prompts, picks a seed frame, generates seed points for every individual and saves them, **without any clicks first**.
- **Auto-discover**: uses one labeled animal in the current frame as the example and lets SAM3 find all same-class individuals in that frame; candidates are suggestions only — click **Accept selected** to write them into the current frame and save.
- **▶ Run segmentation**: runs SAM3 segmentation for the current video (using Prompt points as seeds); **Apply to Anchor** copies the Prompt points into Anchor points unchanged.

When finished, click 🔍 **Segmentation preview** to inspect the mask overlay (adjustable opacity, frame stepping, loop playback). **This is the quality gate** — if masks are merged or missed, go back to the annotation area, change the prompts or add correction points, and re-run.

Preview characteristics (read-only, does not affect annotations):

- Preview images come from `/seg_thumb`, rendered at **1280 px** width (~0.5 MB per frame vs ~2 MB at full size), making stepping/dragging lighter. For full-resolution boundary detail use the Refine segmentation view (always full size).
- Preview images use the `masks/` directory mtime as ETag with `no-cache`: **after a re-run of segmentation or correction, opening/stepping to that frame shows the new result without a hard refresh**; repeated requests return 304 almost instantly.

### 5. Prepare dataset

No separate run button is needed: when **③ Training** or **④ Inference** is submitted, prepare runs automatically first if the dataset is not ready (and is skipped when it is). It crops material, extracts the background, and generates the dataset config. Cropping is parallelized per frame; the degree is controlled by `preparation.workers` (Settings → "Prepare dataset workers", **0 or empty = auto**, max 8).

### 6. Train

**③ Training** page → training card ▶ **Run**. Multi-GPU supported: select multiple cards in the training card's GPU dropdown (DDP), or leave empty to use the global top-bar GPU; the card also offers **Resume** and **Fine-tune**.

The **Training curves** 📈 section below shows train/loss and val/mae_px (tfevents are fully flushed after training completes).

### 7. Infer

**④ Inference** page, pick a video at the top. There are two annotation modes:

- **Label all animals** (multi-template): select IDs in the right panel and add anchors one by one → **▶ Run multi-template inference**.
- **Label one animal** (single-template, the default): the right panel hides ID selection — **no ID needs to be selected first**; just click on the canvas. At inference the template points are matched against every instance in the video's masks, and annotation ID 1 is auto-aligned to a mask ID (e.g. 3_part01 maps 1 → 4). Different videos may have different ID counts.

Inference automatically runs **smooth (trajectory smoothing) → cycle (cycle-consistency occlusion check)**; the annotation page and preview show the smoothed points. Click **↻ Re-smooth** to redo it manually. Model-related options in Settings:

- **model_config (training)**: `eloftr_full` (original dense coarse matching) / `eloftr_full_sparse` (accelerated sparse coarse matching)
- **backbone (training)**: `RepVGG` (default) / `HRNet-W32` (ImageNet pretrained). Orthogonal to model_config; each of the four combinations has its own output directory suffix and does not overwrite the others.
- **model_config (inference)**: empty = inherit training config; can be switched independently for A/B. The dropdown only offers "inherit / original / accelerated"; **backbone always follows the training config**.
- **Distance limit**: default auto (p99.9 of inter-frame centroid displacement × 2); only two options — on / off.
- **Occlusion check**: `inference.cycle_check` is on by default; after inference, points are matched back to the anchor and those whose reprojection distance exceeds the threshold (832-px space, default 12) are marked occluded and drawn hollow. The visualization layer then debounces with a 3-frame median + run-length rule: consecutive over-threshold runs shorter than 10 frames are dropped, longer runs are marked entirely. Adjust the threshold in the project config (`inference.cycle_thr`) or in the "Threshold" box of the prediction preview.

### 8. Results &amp; render

Results &amp; render is step 6 of the wizard (not a separate page):

- **Videos with tracks**: only the videos that already have predicted tracks are listed; per-stage artifact counts are no longer shown.
- **Prediction preview**: predicted frames per video/ID; the preview colors points by ID and draws occluded points hollow, with **Occluded hollow** / **Hide occluded** toggles (when an entire ID is marked occluded it falls back to hollow instead of disappearing); videos with different ID counts are shown per video.
- **Trajectory video**: choose video + trail length + fps → **Generate video**; an HTML5 player and mp4 download link appear below.

### 9. Fix tracks (optional)

The final **Fix tracks** step moves wrong points frame by frame; **💾 Save corrections** writes them back to the prediction files. The **⬇ Download tracks** button in that step's toolbar zips every video's predicted track files; it is disabled while no tracks exist.

### Run the whole pipeline

Top bar: **▶ Run all** (segment→prepare→train→infer, including the occlusion check); completed stages are skipped automatically, and the run scope follows the current video on the annotation page.

## 4. Project Directory Layout

```
<repo>/                          ← this repository (code)
├── tap_web/                     ← Web backend + frontend
│   ├── backend/                 ← FastAPI routers
│   └── frontend/dist/           ← frontend static files (single-file index.html)
├── tap/                         ← pipeline core (segment/prepare/train/infer)
├── checkpoints/sam3.pt          ← SAM3 weights (path configurable in Settings)
└── workspace/                   ← GUI project workspace (default; override with TAP_WORKSPACE / --workspace)
    └── <project_name>/
        ├── project.yaml         ← project config
        ├── data/<video>/frames/ ← video frames (generated by video import, or specified manually)
        ├── annotations/         ← annotation files (*_prompt_points.json / *_anchor_points.json / *_gt.csv)
        ├── outputs/<dataset>/   ← pipeline artifacts (segmentation / preparation / logs ...)
        └── logs/
            ├── tb_logs/<dataset>/   ← TensorBoard training logs
            └── jobs_history.jsonl   ← job history (written automatically)
```

## 5. FAQ

**Q: `CUDA OOM` when running a job?**
A: The **GPU dropdowns** in the top bar and on each stage card show live status (green "idle" / red "busy" with VRAM and utilization). Pick a green idle card, or use "select idle cards" to select all idle ones; multi-GPU training accepts several (e.g. `0,1,2,3`). You can also lower `training.batch_size` in Settings (default 4 fits a 48 GB card; reduce to 2 or 1 on smaller cards).

**Q: VSCode port forwarding keeps dropping?**
A: Known issue. The most reliable fix is an SSH tunnel `ssh -NL 8899:127.0.0.1:8899 <server>`, or delete and re-add the VSCode forwarding rule.

**Q: Can I open the UI offline?**
A: Yes. Vue / Tailwind / Chart.js are vendored into `frontend/dist/vendor/`, so no public CDN is needed. Segmentation/training/inference still require a server GPU; offline only affects UI display.

**Q: The root partition `/` is filled by Chromium / pip caches?**
A: Put browsers and caches on the data disk:
```bash
export PLAYWRIGHT_BROWSERS_PATH=/path/to/data_disk/.cache/ms-playwright
export PIP_CACHE_DIR=/path/to/data_disk/.cache/pip
```

**Q: Inference is slow?**
A: In Settings switch model_config to `eloftr_full_sparse` (accelerated sparse coarse matching); about 2–3× faster at the same accuracy.

**Q: Segmenting a 10k-frame video exhausts host memory / OOM?**
A: Host memory grows linearly with frames: ~6 MB/frame cached (15000 frames ≈ 90 GB), plus propagation state and intermediate tensors, reaching ~180 GB total. The code already does three things: offloads propagation state to CPU, keeps only the last 1024 frames of tracking memory, and stores the frame cache in fp16. If that is still not enough, splitting the video into segments (1500–2000 frames each) is more practical than adding memory.

**Q: Training finished but the curve page has no data?**
A: EloFTR training logs are fully flushed only after the training process exits. Click "Refresh" to pull them again.

**Q: Are segmentation artifacts reused — will a new prompt overwrite them?**
A: Segment skips videos that already have masks. To re-run, delete `outputs/<dataset>/segmentation/<video>/` manually, or click **Clear** in the segmentation toolbar/card (optionally scoped to the current video only).

**Q: The mask edges in the preview differ from the annotation page?**
A: The preview dialog uses thumbnails (1280 px wide) while annotate/correct views are full size; slight blur from scaling is expected. Judge boundaries on the annotation page.

**Q: Per-frame progress no longer appears in the log?**
A: tqdm per-frame lines are sampled at 5% to keep the browser responsive; use the card progress bar for exact progress. Real content lines (e.g. `frame N: mem=...`) are still kept.

**Q: Segmentation preview returns 500 "please start the service with the mutracker_web env"?**
A: The current interpreter lacks cv2. Run `conda activate mutracker_web` before starting the service (see section 2).
