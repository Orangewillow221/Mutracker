---
layout: page
title: Tutorial
permalink: /Tutorial/
toc:
  - {label: "Requirements", id: requirements}
  - {label: "Install", id: install}
  - {label: "Launch", id: launch}
  - {label: "GUI walkthrough", id: gui}
  - {label: "Project YAML", id: yaml}
  - {label: "Command line", id: cli}
  - {label: "Outputs", id: outputs}
  - {label: "Troubleshooting", id: troubleshooting}
  - {label: "Pipeline internals", id: pipeline}
---

Every stage runs either from the browser interface or from the command line; both write the
same files, so you can switch between them mid-project. This page starts with the GUI because
it is the shorter path, then gives the CLI equivalent.

<h2 id="requirements">1. Requirements</h2>

| Item | Requirement |
|---|---|
| GPU | NVIDIA GPU, CUDA 12.1+; ≥ 24 GB VRAM covers segmentation and inference; the default training batch (4) is comfortable on a 48 GB card |
| Memory | 32 GB for short clips; segmentation caches about 6 MB per frame, so a 10 k-frame video needs roughly 180 GB |
| Storage | A data disk. Do not write frames, checkpoints or caches to the root partition `/` |
| OS / driver | Linux, recent NVIDIA driver; `ffmpeg` only if you import videos instead of frame folders |
| Browser | Chrome, Edge or Firefox (current versions) |

No labeled dataset is required. The only human input is one annotated frame per video.

<h2 id="install">2. Install</h2>

Two conda environments, deliberately separate: the pipeline needs CUDA and torch, the web
service does not.

| Environment | Python | Used for |
|---|---|---|
| `mutracker` | 3.8 | segmentation, preparation, training, inference, cycle (torch + CUDA) |
| `mutracker_web` | 3.12 | the web GUI (FastAPI, uvicorn, OpenCV) — ships `cv2` for in-process preview rendering |

```bash
git clone https://github.com/Orangewillow221/Mutracker.git
cd Mutracker

conda env create -f environments/mutracker.yml
conda env create -f environments/mutracker_web.yml
```

SAM3 weights (`sam3.pt`, about 3.4 GB) are not redistributed. Download them from the official
`facebook/sam3` repository and put the file at `checkpoints/sam3.pt`:

```bash
hf download facebook/sam3 sam3.pt --local-dir checkpoints
```

Resolution order is `SAM3_CHECKPOINT` → `<repo>/checkpoints/sam3.pt` →
`~/.cache/modelscope/hub/models/facebook/sam3/sam3.pt`. The GUI can also point at a custom path
in Settings (`segmentation.sam3_ckpt`).

<h2 id="launch">3. Launch the web service</h2>

> **Activate `mutracker_web` first — do not launch with an absolute python path.** The service
> relies on the `CONDA_EXE` / `CONDA_PREFIX` variables that conda injects on `activate` to
> discover the pipeline environment `mutracker` (CUDA + torch). Launching with a bare
> `/…/envs/mutracker_web/bin/python` leaves those variables unset, so the service falls back to
> `mutracker_web` (which has no torch) for segment / train / infer — seen as "cannot find
> `mutracker`" or `ModuleNotFoundError: torch`.

```bash
cd /path/to/Mutracker
conda activate mutracker_web          # mutracker_web ships cv2; activation also lets the pipeline find mutracker
python -m tap_web --host 0.0.0.0 --port 8899
```

If `conda` is not on `PATH`, source it first: `source "$(conda info --base)/etc/profile.d/conda.sh"`.
Only in non-conda scenarios (systemd, containers) set the pipeline interpreter explicitly:
`export TAP_PYTHON=/path/to/mutracker/bin/python`.

Open `http://127.0.0.1:8899`. On a remote machine, forward the port first:

```bash
ssh -NL 8899:127.0.0.1:8899 <server>
```

Two things are resolved automatically and need no configuration:

- **Pipeline interpreter.** The service looks for a torch-capable interpreter: the current one,
  then conda environments such as `mutracker`. Override with `TAP_PYTHON` (env var) or
  `web.python` (project YAML) only if detection picks the wrong one.
- **Workspace.** Projects live in `<repo>/workspace` unless `--workspace` or `TAP_WORKSPACE`
  says otherwise.

**Job and service lifecycle.** Jobs run in their own session, so closing the tab, `Ctrl+C` or
`kill`-ing the web service **does not interrupt a running GPU job** — it keeps writing logs and
outputs. On restart the service scans `<project>/logs/running/<job_id>.json` markers and
re-adopts jobs that are still alive, restoring progress bars and log tailing. Progress is
computed from on-disk artifacts (masks, material pairs, epochs, prediction files), so it is
correct after a restart without service memory. Note: only jobs submitted after a restart get
this recovery.

Log display is browser-friendly: tqdm per-frame lines are sampled at 5% (use the card progress
bar for exact progress), ANSI control codes are stripped, and only the last 2000 lines are kept.

Preview rendering now runs **in-process** (`tap_web/backend/overlay_render.py`), so the service
env must have `cv2`. Starting without it makes segmentation preview return 500 ("please start
the service with the mutracker_web env"). Keep `cv2` aligned with the pipeline env (4.12).

<h2 id="gui">4. GUI walkthrough</h2>

The GUI is a seven-step wizard: **Load video → Segment → Fix masks → Train matcher → Infer keypoints
→ Results &amp; render → Fix tracks**, with **Settings** in the top-right. Use the **Next / Back**
buttons at the bottom to move between steps (one task per step; mask/track fixing is optional).
The left sidebar lists projects. A top-bar **▶ Run all** runs segment → prepare → train → infer
(including the occlusion check), skipping stages that are already valid, following the current
video.

<h3>4.1 Create a project</h3>

Left sidebar → **+ New project**, enter a name only. IDs are **not** entered here or in
Settings: they are managed per video on the annotation pages, so different videos can have
different ID counts, and switching to a video loads that video's own IDs.

<h3>4.2 Step 1 — Load videos</h3>

Open the project → **① Load video**. Two ways to add data:

1. **Import a video file (auto extraction)** — in **Import from video**, enter the absolute
   path of a video on the server (or click **Browse…** to pick one), optionally set a short name
   and **fps** (extraction rate; empty = source frame rate), then click **Import &amp; extract**.
   ffmpeg writes frames to `data/<short name>/frames/` and updates `project.yaml`. Long videos
   (> 5 s) are split into time segments encoded in parallel and reordered afterwards; frame
   numbering and order match the single-process result exactly. **Workers** empty = auto (half
   the CPU cores, max 8); on 2048×1536 footage this gives ~**4.5×** speedup.
2. **Import an image folder** — if frames already exist, fill in the folder's absolute path
   under **Import from an image folder** (files named `00000.png`, `00001.png`, … in order) and
   click **Add**. JPG/JPEG frames are converted to PNG automatically, with a progress bar.

The same page also offers **Import an existing ckpt (skip training)**. Add at least one video —
training and inference share the same set, because the matcher is trained on pairs generated
from the project's own masks.

<h3>4.3 Step 2 — Segment (annotate prompt points + run)</h3>

**② Segmentation &amp; data prep** page. Pick a video at the top, select an ID in the right panel,
and click on the canvas to add keypoints; right-click removes the last point.

- **➕ Add ID** appends the next number (8 → 9 → 10 …); **✏️ Rename** and **➖ Delete ID** sit
  next to it. Each save writes that video's `ids` back to `project.yaml`; each video keeps its
  own set.
- Click 💾 **Save** after annotating each frame. **Prompt** points are the seeds for
  segmentation.

**Shortcuts**: `←` / `→` previous/next frame · `1–9` switch ID · `Ctrl+S` save current frame ·
`Ctrl+Z` undo / `Ctrl+Y` redo (undo/redo apply to the current frame only and are cleared when
switching frame or mode).

**Minimum annotation**: segmentation only needs **Prompt** points; **Anchor / template** points
are only used during **inference**, so add them after the segmentation result looks right.
(The pipeline validates inputs per stage: `segment` is not blocked by missing anchors; they are
only required by `infer`.) Annotation files live in `<project>/annotations/`, e.g.
`train_<video>_prompt_points.json`, `train_<video>_anchor_points.json` (test videos use the
`test_` prefix); saving writes the path back into the matching video entry of `project.yaml`.

The ② page toolbar offers three segmentation entries:

- **Auto-segment** (auto seed): fully automatic — tries text prompts, picks a seed frame, and
  generates + saves seed points for every individual **without any clicks first**.
- **Auto-discover**: uses one labeled animal in the current frame as the example and lets SAM3
  find all same-class instances; candidates (cyan hollow circles) are suggestions only — click
  **Accept selected** to write them into the current frame and save.
- **▶ Run segmentation**: runs SAM3 for the current video (Prompt points as seeds); **Apply to
  Anchor** copies the Prompt points into Anchor points unchanged.

When finished, click 🔍 **Segmentation preview** to inspect the mask overlay (adjustable
opacity, frame stepping, loop playback). **This is the quality gate** — merged or missed masks
cannot be recovered later, so change the prompts or add correction points and re-run.

Preview is read-only and lightweight: images come from `/seg_thumb` at **1280 px** width
(~0.5 MB vs ~2 MB full size), use the `masks/` mtime as ETag with `no-cache`, so a re-run shows
the new result without a hard refresh and repeat hits return 304. For full-resolution boundary
detail use the Refine segmentation view (always full size).

<h3>4.4 Step 3 — Fix masks (optional)</h3>

If some frames end up with wrong masks, use **Refine segmentation (optional, last step)** at the
bottom of the ② page:

- Choose **positive point (on target)** or **negative point (false-positive region)**, then
  click; positives are filled colored dots, negatives are red crosses.
- You can add points for multiple IDs on the same frame (switch IDs in the right panel); click
  💾 **Save** when done (writes `<project>/annotations/video_<video>_correct_points.json`).
  **💾 Save all (N frames)** writes every modified frame at once.
- Click ⚡ **Re-run segmentation with corrections** (unsaved frames are flushed automatically) to
  submit a `correct` job. Semantics are "replay + correct": seed from the first frame with the
  original masks, propagate forward to the first corrected frame (building the track; this pass
  is not written to disk), then apply point-prompted correction to the **already tracked mask**
  and continue. **Masks before the first corrected frame stay unchanged** (backward re-tracking
  was measured to drop IoU to ~0.76 and shrink area by ~19%). Old masks are backed up as
  `masks.bak_<timestamp>`; the stale `masks_swapfix` is removed by default (prepare falls back
  to the corrected masks).
- The preview dialog also offers **🔧 Correct this frame** and **⚡ Re-run with corrections**.
- 1–3 positive points are enough for fine adjustment; add negative points for false positives.
  After re-running, **prepare / train / infer must be re-run** (masks changed).

**Annotation helpers** (also on the ② / ④ toolbars):

- **🎯 Suggest anchors** — **Geom (seconds)**: mask-shape features only, no GPU.
  **Geom + Dense (GPU)**: geom shortlists candidates, then dense EfficientLoFTR matching scores
  them against reference frames; requires the torch pipeline env, slow on long videos. Click a
  candidate to jump to it.
- **Select mode** (right panel): when on, clicking only selects an existing point and never adds
  one — recommended for dense point sets.
- **Clear per video**: segmentation / inference / occlusion artifacts can be cleared for the
  selected video only; prepare and train clear the whole project.

Annotation validation fails fast with no silent fallbacks: prompt/anchor/template points must
live on one seed frame (saving is rejected with the frame list otherwise), out-of-range frames,
files with no points at all, or malformed coordinates abort with the offending file and position.

<h3>4.5 Prepare dataset</h3>

No separate run button: when **Training** or **Inference** is submitted, prepare runs
automatically first if the dataset is not ready (and is skipped when it is). It crops material,
extracts the background, and generates the dataset config. Cropping is parallelized per frame;
the degree is controlled by `preparation.workers` (Settings → "Prepare dataset workers",
**0 or empty = auto**, max 8).

<h3>4.6 Step 4 — Train matcher</h3>

**③ Training** page → training card ▶ **Run**. Multi-GPU is supported: select several cards in
the card's GPU dropdown (DDP), or leave empty to use the global top-bar GPU; the card also
offers **Resume** and **Fine-tune**. The **Training curves** 📈 section below shows `train/loss`
and `val/mae_px` (tfevents are fully flushed after training completes — click Refresh if empty).

<h3>4.7 Step 5 — Infer keypoints</h3>

**④ Inference** page, pick a video at the top. Two annotation modes:

- **Label all animals** (multi-template): select IDs in the right panel and add anchors one by
  one → **▶ Run multi-template inference**.
- **Label one animal** (single-template, the default): the right panel hides ID selection — no
  ID needs to be selected first; just click on the canvas. At inference the template is matched
  against every instance in the video's masks, and annotation ID 1 is auto-aligned to a mask ID
  (e.g. `3_part01` maps 1 → 4). Different videos may have different ID counts.

Inference automatically runs **smooth (trajectory smoothing) → cycle (cycle-consistency
occlusion check)**; the annotation page and preview show the smoothed points. Click **↻
Re-smooth** to redo it manually.

Model-related options in Settings:

- **model_config (training)**: `eloftr_full` (original dense coarse matching) /
  `eloftr_full_sparse` (accelerated sparse coarse matching, ~2–3× faster at the same accuracy).
- **backbone (training)**: `RepVGG` (default) / `HRNet-W32` (ImageNet pretrained). Orthogonal to
  `model_config`; each of the four combinations has its own output suffix and does not overwrite
  the others.
- **model_config (inference)**: empty = inherit training config; can be switched independently
  for A/B. The dropdown only offers inherit / original / accelerated — **backbone always follows
  the training config**.
- **Distance limit**: default auto (p99.9 of inter-frame centroid displacement × 2); only on / off.
- **Occlusion check**: `inference.cycle_check` is on by default; after inference, points are
  matched back to the anchor and those whose reprojection distance exceeds the threshold
  (832-px space, default 12) are marked occluded and drawn hollow. The visualization then
  debounces with a 3-frame median + run-length rule: consecutive over-threshold runs shorter
  than 10 frames are dropped, longer runs are marked entirely. Adjust the threshold in the
  project config (`inference.cycle_thr`) or in the "Threshold" box of the prediction preview.

<h3>4.8 Step 6 — Results &amp; render</h3>

**Results &amp; render** is wizard step 6 (not a separate page):

- **Videos with tracks**: only the videos that already have predicted tracks are listed.
- **Prediction preview**: predicted frames per video/ID, colored by ID with occluded points
  drawn hollow; toggles **Occluded hollow** / **Hide occluded** (when an entire ID is marked
  occluded it falls back to hollow instead of disappearing).
- **Trajectory video**: choose video + trail length + fps → **Generate video**; an HTML5 player
  and an mp4 download link appear below.

Metrics are produced by the evaluation scripts, not by the GUI: they need ground truth, which
many projects do not have.

<h3>4.9 Step 7 — Fix tracks (optional)</h3>

The final **Fix tracks** step moves wrong points frame by frame. Inference writes one
`frameB_<frame>_id_<ID>_pred.txt` per frame and individual:

- the current frame's prediction files are loaded for every ID and drawn on the raw frame (the
  anchor frame itself has no `frameB` file — it is the template, so edit it in **Label all
  animals** / **Label one animal** mode instead);
- click a point to select it, then click the correct location to move it there (dragging also
  works; right-click cancels the selection);
- 💾 **Save corrections** rewrites the prediction files in place. The row count is fixed — one
  row per anchor keypoint — so points cannot be added or removed, only moved;
- the first edit leaves `<file>.orig`, and **Restore predictions** returns that frame to its
  pre-edit state, occlusion sidecar included;
- edited rows also reset their occlusion cycle value, so a manually placed point is drawn solid;
- **⬇ Download tracks** in the same toolbar zips every video's predicted track files; it stays
  disabled while no tracks exist;
- corrections are read directly by the trajectory video, per-frame downloads and evaluation,
  because they replace the predictions rather than shadowing them. Re-running inference
  overwrites them.

<h2 id="yaml">5. What the GUI writes: the project YAML</h2>

Everything above is stored in `workspace/<project>/project.yaml`. The file is the contract
between GUI and CLI, and can be edited by hand. IDs are stored **per video** (each video entry
carries its own `ids`), not as a single project-wide list.

```yaml
dataset:
  name: my_video
  train_videos:
    - name: seq1
      frames: data/seq1/frames
      ids: [1, 2, 3]
      prompt_points: ./annotations/train_seq1_prompt_points.json
  test_videos:
    - name: seq1
      frames: data/seq1/frames
      ids: [1, 2, 3]
      anchor_points: ./annotations/train_seq1_anchor_points.json
      anchor_frame: 0
      gt: ./annotations/seq1_gt.csv

segmentation: {sam3_ckpt: checkpoints/sam3.pt, near_iou: 0.35, bidir: true}
preparation:  {val_pairs: 50, val_seed: 12345, pad: 30, workers: 0}   # workers 0 = auto
training:     {model_config: eloftr_full, backbone: repvgg, epochs: 1200, batch_size: 4, seed: 42}
inference:    {search_radius_px: auto, blackout_other_ids: true, draw_edge: true,
               cycle_check: true, cycle_thr: 12, ckpt: best}
evaluation:   {keypoints_per_id: 3, metrics: [rmse_all, rmse_endpoints, hota3d]}
```

Paths starting with `./` or `../` resolve against the YAML; anything else resolves against the
repository root. Ground truth is `frame,id,kp,x,y`, sparse and 0-based in `kp`.

<h2 id="cli">6. Command line</h2>

```bash
# everything, one GPU
python run_pipeline.py --config configs/my_video.yaml --stage all --gpus 0

# or stage by stage
python run_pipeline.py --config configs/my_video.yaml --stage segment --gpus 0
python run_pipeline.py --config configs/my_video.yaml --stage prepare
python run_pipeline.py --config configs/my_video.yaml --stage train   --gpus 0,1
python run_pipeline.py --config configs/my_video.yaml --stage infer   --gpus 0
python run_pipeline.py --config configs/my_video.yaml --stage eval
```

Each stage writes a fingerprint marker under `outputs/<name>/.markers/`. Delete the marker to
re-run that stage; editing the section it depends on invalidates it automatically.

To add a new video to an existing trained project, segment it with its own prompt file, list it
under `test_videos` with an anchor file, and run `--stage infer --only <video>`.

<h2 id="outputs">7. Outputs</h2>

| Stage | Output |
|---|---|
| segment | `outputs/<name>/segmentation/<video>/masks/frame_<F>_id_<I>.png` (`masks_swapfix` is legacy and removed by default on correction) |
| prepare | `outputs/<name>/preparation/{material,val_pairs}/`, `configs/data/generated_<name>.py` |
| train | `outputs/training/<exp_name>/checkpoints/*.ckpt` (also under `logs/tb_logs/`) |
| infer | `outputs/<name>/match*/<video>/id_<I>/frameB_<F>_id_<I>_pred.txt` |
| cycle | `*_cycle.txt` occlusion sidecars (never modify the predictions) |
| eval | `outputs/<name>/metrics*/{per_video.csv,summary.json}` |

Job logs sit in `workspace/<project>/logs/`; history is appended to `jobs_history.jsonl`.

<h2 id="troubleshooting">8. Troubleshooting</h2>

| Symptom | Cause and fix |
|---|---|
| `torch` not found when a stage starts | The service could not discover `mutracker`. Activate `mutracker_web` (do not use an absolute python path), keep `mutracker` in the same conda root, or set `TAP_PYTHON` |
| Segmentation preview returns 500 ("please start with the mutracker_web env") | The service interpreter lacks `cv2`. Activate `mutracker_web` before `python -m tap_web` |
| Segmentation is skipped | The video already has masks. Clear that video's artifacts via the **Clear** button (scoped to the current video), or delete `outputs/<name>/segmentation/<video>/` |
| Metrics look low | Check the anchor frame and the mask quality; ID swaps inside masks propagate into trajectories |
| Out of memory on a long clip | Split the recording into shorter videos (1500–2000 frames each); host memory grows linearly with frames (~6 MB/frame) |
| Training curve is empty | Logs flush after the training process exits; click Refresh |
| `CUDA OOM` during training | Pick an idle GPU in the card selector or lower `training.batch_size` (default 4 fits a 48 GB card; use 2 or 1 on smaller cards) |
| Port forwarding keeps dropping | Use an SSH tunnel instead of the editor's port forwarding |
| Per-frame progress no longer appears in the log | tqdm lines are sampled at 5% to keep the browser responsive; use the card progress bar for exact progress |

<h2 id="pipeline">9. Pipeline internals</h2>

### Stages

| Stage | Command | Purpose | Main outputs |
|---|---|---|---|
| `segment` | `--stage segment` | SAM3 masked propagation with seed-frame repair and ID swap fixing | `outputs/<name>/segmentation/<video>/masks/` |
| `correct` | (via GUI) | replay + point-prompted correction on tracked masks | `masks_corrected` → merged into `masks/` |
| `prepare` | `--stage prepare` | mask → square crops → simulated pairs → dataset config | `outputs/<name>/preparation/`, `configs/data/generated_<name>.py` |
| `train` | `--stage train` | EfficientLoFTR training, one checkpoint per epoch | `outputs/training/<exp_name>/`, `logs/tb_logs/` |
| `infer` | `--stage infer` | propagate keypoints forward and backward from the anchor frame | `outputs/<name>/match*/<video>/id_*/...pred.txt` |
| `cycle` | `--stage cycle` | cycle-consistency occlusion detection (runs automatically after inference when `cycle_check` is on) | `*_cycle.txt` sidecars |
| `eval` | `--stage eval` | RMSE and HOTA on sparse ground truth | `outputs/<name>/metrics*/{per_video.csv,summary.json}` |

Ground-truth files are user supplied; the project never splits data on its own.

### Variant isolation

Results are namespaced by model variant, so different combinations never overwrite each other.
The matcher is selected with `training.model_config` (`eloftr_full` original /
`eloftr_full_sparse` accelerated) and the backbone with `training.backbone` (`repvgg` default /
`hrnet`), which are orthogonal:

| Variant | Config | Predictions | Metrics | Experiment name |
|---|---|---|---|---|
| RepVGG (default) | `model_config: eloftr_full` | `match/` | `metrics/` | `<name>` |
| Sparse matcher | `model_config: eloftr_full_sparse` | `match_<variant>/` | `metrics_<variant>/` | `<name>_<variant>` |
| HRNet | `backbone: hrnet` | `match_<variant>/` | `metrics_<variant>/` | `<name>_<variant>` |

For inference, `inference.model_config` (empty = inherit) can switch the matcher independently
for an A/B comparison; the backbone always follows the training config.

### Inference knobs

| Key | Meaning |
|---|---|
| `search_radius_px` | distance limit per frame; `0`/null off, `auto` derives it from p99.9 inter-frame displacement × 2, a number = fixed pixels |
| `blackout_other_ids` / `other_id_fill` | hide other animals' masks before matching; default `bg_image` pastes clean background pixels, falling back to `bg_mean` when absent |
| `draw_edge` / `edge_width` | draw the target's mask contour into the query image; the same width is used for training and validation pairs, so train and inference inputs match |
| `maskB_dilate` | dilation applied to the search-region mask |
| `thr`, `step`, `always_return` | match threshold, propagation stride, fallback behaviour |
| `cycle_check` / `cycle_thr` | run cycle-consistency occlusion detection after inference (default on); round-trip distance (832-px space, default 12) above which a point is marked occluded |
| `ckpt` | `best` picks the lowest validation loss; a path selects a specific checkpoint |

### Occlusion detection

The cycle stage matches each frame back to the anchor frame. If the round-trip distance exceeds
`inference.cycle_thr`, the point is flagged as occluded and written to a `*_cycle.txt` sidecar
— the original predictions are never modified. The visualization debounces with a 3-frame median
and a run-length rule (runs shorter than 10 frames are dropped). `cycle_check` is on by default
and runs automatically after inference.

### Re-runs and markers

Every stage drops a `.done` marker (with a configuration fingerprint) in
`outputs/<name>/.markers/`. Editing the matching YAML section invalidates the fingerprint;
deleting the marker forces a re-run. Individual stages can also be cleared per video from the GUI
without touching other videos.
