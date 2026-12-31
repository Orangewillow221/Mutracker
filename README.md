# Mutracker

> **English** | [中文](README_CN.md)

Configuration-driven multi-target keypoint tracking for arbitrary videos: SAM3 segmentation → EloFTR training → propagation inference → RMSE/HOTA metrics.
A single project YAML fully describes a dataset; all five stages can run sequentially or independently.

The recommended interface is the **web GUI** — see [WEB_GUIDE.md](WEB_GUIDE.md) (中文: [WEB_GUIDE_CN.md](WEB_GUIDE_CN.md)).
The command-line pipeline (`run_pipeline.py`) is preserved for advanced/scripted use (see the [Appendix](#appendix-command-line-usage-advanced)).

## Table of Contents

1. [Pipeline Overview](#pipeline-overview)
2. [Installation](#installation)
3. [Input File Formats](#input-file-formats)
4. [Usage: Web GUI (Recommended)](#usage-web-gui-recommended)
5. [Inferring on New Videos After Training](#inferring-on-new-videos-after-training)
6. [Acceleration: Sparse Coarse Matching](#acceleration-sparse-coarse-matching)
7. [Key Configuration (inference section)](#key-configuration-inference-section)
8. [Checkpoints, Re-runs & Troubleshooting](#checkpoints-re-runs--troubleshooting)
9. [GPU & Multi-GPU Usage](#gpu--multi-gpu-usage)
10. [Directory Structure](#directory-structure)
11. [Built-in Example](#built-in-example)
12. [Appendix: Command-Line Usage (Advanced)](#appendix-command-line-usage-advanced)

## Pipeline Overview

| Stage | Command | Purpose | Key Inputs | Main Outputs |
|---|---|---|---|---|
| `segment` | `--stage segment` | SAM3 fused (seed-frame near-neighbor repair + bidirectional propagation) + ID swap fix | Frame directory + prompt JSON per video | `outputs/<name>/segmentation/<video>/masks*/` |
| `prepare` | `--stage prepare` | Masks → square-crop material → simulated val pairs → dataset config | Training video masks | `outputs/<name>/preparation/`, `configs/data/generated_<name>.py` |
| `train` | `--stage train` | EloFTR training (centroid-dot augmentation off by default), checkpoint per epoch | Generated dataset config | `logs/tb_logs/<exp_name>/version_*/checkpoints/` |
| `infer` | `--stage infer` | Propagate keypoints from anchor frame across the video (distance limit / occlusion by other targets / edge tracing — all config-driven) | Test video masks + anchor JSON + ckpt | `outputs/<name>/match*/<video>/id_*/...pred.txt` |
| `eval` | `--stage eval` | RMSE and HOTA on sparse GT | GT CSV + predictions | `outputs/<name>/metrics*/{per_video.csv,summary.json}` |
| `cycle` | `--stage cycle` | Cycle-consistency occlusion detection: reverse-match back to anchor; re-projection distance > `inference.cycle_thr` → occluded | Predictions + masks + ckpt | Sidecar `*_cycle.txt` next to predictions (predictions unchanged) |
| `smooth` | `--stage smooth` | Trajectory smoothing: despike + adaptive Gaussian (body σ=5, tail σ=2.5) (chain spatial smoothing off by default, opt-in on the settings page); runs automatically after inference | Predictions | `outputs/<name>/match*/<video>_smooth/` (predictions unchanged) |

Train/test splits are specified directly in the YAML — **the project performs no data splitting**. Annotations typically cover only 1 frame with keypoints.

Outputs are isolated per variant: the default "original + RepVGG" (`model_config: eloftr_full` + `backbone: repvgg`) uses `match/`, `metrics/`, experiment name `<name>`;
other combinations (accelerated `eloftr_full_sparse`, HRNet `backbone: hrnet`) append a suffix: `match_<variant>/`, `metrics_<variant>/`, experiment name `<name>_<variant>`.

## Installation

### Getting the code

Clone only the code branch (~3–6 MB; the site source and demo videos live on the separate `gh-pages` branch, which a plain `git clone` would also fetch but the project does not need):

```bash
git clone --single-branch --branch main https://github.com/Orangewillow221/Mutracker.git
cd Mutracker
```

Two conda environments are required (plus a `sleap` environment for evaluation), **split by stage**:

| Environment | Python | Purpose | Stages |
|---|---|---|---|
| `mutracker` | 3.8 | SAM3 segmentation / EloFTR training / propagation inference / occlusion detection (CUDA + torch) | segment, prepare, train, infer, correct, cycle |
| `mutracker_web` | 3.12 | Web service (FastAPI + uvicorn + cv2, **no torch**) | GUI server process and segmentation preview rendering |
| `sleap` | 3.11 | Metric evaluation (sleap-io / sleap-nn / HOTA) | eval |

```bash
# 1) Main environment: Python 3.8 + torch 2.4.1/cu121 + SAM3
conda env create -f environments/mutracker.yml

# 2) Web service environment: no torch needed; cv2 is required for in-process overlay rendering
conda env create -f environments/mutracker_web.yml

# 3) Evaluation environment
conda create -n sleap python=3.11 -y
conda run -n sleap pip install -r <(grep -A200 '  - pip:' environments/sleap.yml | sed 's/^      - //')
# Or install directly from the pip list in environments/sleap.yml
```

Activate the `mutracker_web` environment first, then start the web service (an environment without cv2 will return 500 for segmentation previews).
Do **not** launch with an absolute python path: the service relies on conda-injected variables to discover the pipeline env `mutracker`:

```bash
cd /path/to/Mutracker
conda activate mutracker_web
python -m tap_web --host 0.0.0.0 --port 8899
```

Evaluation runs as a subprocess calling `evaluation/run_eval.py`; the interpreter is controlled by `TAP_PYTHON_SLEAP` (defaults to the current Python).
The simplest workflow: use `mutracker` for the first four stages, and specify the sleap environment when running eval:

```bash
TAP_PYTHON_SLEAP=/path/to/envs/sleap/bin/python \
  python run_pipeline.py --config configs/my_video.yaml --stage eval
```

Weights:
- The SAM3 checkpoint (`sam3.pt`, ~3.4 GB) is **not distributed with this repository**; fetch it from the official HuggingFace repo `facebook/sam3`:

  ```bash
  # Option A: official CLI (hf in recent versions, huggingface-cli in older ones)
  hf download facebook/sam3 sam3.pt --local-dir checkpoints

  # Option B: plain Python (independent of CLI version)
  python -c "from huggingface_hub import hf_hub_download as d; print(d('facebook/sam3', 'sam3.pt'))"
  ```

  Place it at `checkpoints/sam3.pt` (the default of `segmentation.sam3_ckpt` in the YAML).
  Resolution order: `SAM3_CHECKPOINT` environment variable > `<repo>/checkpoints/sam3.pt` > `~/.cache/modelscope/hub/models/facebook/sam3/sam3.pt`;
  if none exists and no path is passed explicitly, it is downloaded into the HF cache via `huggingface_hub`. In the GUI you can set the path in Settings.
- HRNet backbone (`training.backbone: hrnet`) ImageNet pretrained weights are searched in this order:
  environment variable `ELOFTR_HRNET_CKPT` > HuggingFace cache > timm auto-download.

## Input File Formats

Paths may be absolute; `./` and `../` are resolved relative to the YAML file's directory; other relative paths are resolved from the repository root.

**Training videos** require: a frame directory (images sorted by filename) + SAM3 prompt JSON:

```json
{
  "ann_frame_idx": 40,
  "id_points": {"1": [[x, y], [x, y], [x, y]], "2": [[...]]}
}
```

**Test videos** require: a frame directory + anchor JSON + (for evaluation) a GT CSV;
**to generate masks for test videos, they also need their own prompt JSON** (see [Inferring on New Videos After Training](#inferring-on-new-videos-after-training)):

Anchor JSON:
```json
{"frame": 0, "id_points": {"1": [[x, y], [x, y], [x, y]]}}
```

GT CSV (sparse: only annotated frames appear; missing keypoints are simply absent — leave blank or omit the row; `kp` is 0-based):
```csv
frame,id,kp,x,y
0,1,0,176.12,105.54
0,1,1,172.90,138.72
10,1,0,178.01,106.10
```

Legacy format conversion tools:
```bash
# Legacy anchor string "1:(x,y),..;2:.." -> standard anchor JSON
python scripts/convert_inputs.py anchor anchor_seq1.txt seq1_anchor.json

# DLC multi-animal csv (pointK/ID column names, 10x sampling) -> standard GT CSV
python scripts/convert_inputs.py gt 1.csv seq1_gt.csv --frame-step 10 --only-even

# A specific annotation frame from DLC csv -> SAM3 prompt JSON
python scripts/convert_inputs.py prompt 1.csv seq2_prompt.json --dlc-frame 0
```

## Usage: Web GUI (Recommended)

The primary way to use μTracker is the **web GUI**, which wraps the five-stage pipeline
(segment → prepare → train → infer → eval) behind a browser interface: import videos,
annotate prompt points, launch stages, follow live progress, inspect trajectories, and
render videos — without editing configs or typing commands.

**Full step-by-step guide → [WEB_GUIDE.md](WEB_GUIDE.md)**
([中文](WEB_GUIDE_CN.md)).

Minimum to get going:
1. Install the environments and download the SAM3 weights (see [Installation](#installation)).
2. Start the service:
   ```bash
   conda activate mutracker_web
   python -m tap_web --host 0.0.0.0 --port 8899
   ```
3. Open the page, create a project, and follow the GUI's on-screen flow.

The web backend runs the same `run_pipeline.py` stages listed in the
[Pipeline Overview](#pipeline-overview). For scripting, batch runs, or debugging, the
command-line interface is preserved in the [Appendix](#appendix-command-line-usage-advanced).

## Inferring on New Videos After Training

Key point: **inference is decoupled from training** — checkpoints are located by "dataset name `dataset.name` + `training.model_config`".
To infer on a new video, simply add it to the **same project YAML**'s `test_videos`; the trained weights are automatically reused — no retraining needed.

### Scenario A: Adding a new test video to a trained project

1. **Add the new video to `test_videos`** (`dataset.name` unchanged). In addition to `frames` / `anchor_points` / `anchor_frame`,
   **also provide `prompt_points`** since segment needs to generate masks for it:

   ```yaml
   test_videos:
     - name: newvid
       frames: /data/newvid/frames
       prompt_points: ./inputs/newvid_prompt.json   # required for mask generation
       anchor_points: ./inputs/newvid_anchor.json   # EloFTR propagation starting points
       anchor_frame: 0
       gt: ./inputs/newvid_gt.csv                   # for evaluation; omit if you only want trajectories
   ```
   These three files can be prepared with `scripts/convert_inputs.py` (see [Input File Formats](#input-file-formats)).

2. **Segment only this new video** (existing videos are not re-run):
   ```bash
   python run_pipeline.py --config configs/my_video.yaml --stage segment --only newvid --gpus 3
   ```
   With `--only`, stage-level `.done` markers are not written, so the project's overall state is unaffected.

3. **Infer on this new video** (automatically uses the trained best checkpoint):
   ```bash
   python run_pipeline.py --config configs/my_video.yaml --stage infer --only newvid --gpus 3
   ```

4. **Evaluate** (if gt was provided):
   ```bash
   TAP_PYTHON_SLEAP=/path/to/envs/sleap/bin/python \
     python run_pipeline.py --config configs/my_video.yaml --stage eval --only newvid
   ```

### Scenario B: Using weights trained from another project

Point the inference checkpoint explicitly and ensure model architecture matches:

```yaml
inference:
  ckpt: /abs/path/to/logs/tb_logs/<other_exp>/version_0/checkpoints/epoch=..._val_loss=....ckpt
  model_config: eloftr_full        # must match the architecture that produced this ckpt
```

Then run `--stage segment/infer --only <video>` as usual. If the new video belongs to an entirely new dataset, consider **creating a separate YAML**
(new `dataset.name`, with only that video as `test_videos`, and at least one real video as `train_videos` placeholder),
and point `ckpt` / `model_config` to the above path, to avoid overwriting outputs from the old dataset.

### Scenario C: Switching backbone variants (two architectures in one project)

```yaml
training:
  backbone: hrnet            # repvgg (default) | hrnet; only used during training
inference: {}                # model_config left empty = inherits from training
```

The backbone automatically routes outputs to `match_eloftr_hrnet_pretrained/`, `metrics_eloftr_hrnet_pretrained/`,
without overwriting the default RepVGG results. It is orthogonal to the matching method (`model_config`) and can be freely combined:
`hrnet` + `eloftr_full_sparse` corresponds to `configs/loftr/eloftr_full_sparse_hrnet.py`.

## Acceleration: Sparse Coarse Matching

`LOFTR.COARSE.SPARSE_QUERY` controls the coarse matching implementation; both code paths coexist and are selected by configuration:

| Value | Implementation | Behavior |
|---|---|---|
| `false` (default) | `coarse_matching.py` | Original dense `[N, L, S]` dual-softmax |
| `true` | `coarse_matching_sparse.py` | Only computes `[K, S]` for GT query rows; column softmax denominator still covers all L rows (mathematically equivalent to dense) |

How to switch (choose one):

```yaml
# Recommended: switch to the accelerated model config in project YAML
training:
  model_config: eloftr_full_sparse     # = configs/loftr/eloftr_full_sparse.py
inference:
  model_config: eloftr_full_sparse     # defaults to inheriting training.model_config
```

```python
# Or enable directly in any model config
cfg.LOFTR.COARSE.SPARSE_QUERY = True
```

Key points:

- **Keep training and inference on the same variant**: `inference.model_config` inherits from `training.model_config` by default, so choosing the accelerated version for training automatically uses it for inference (and vice versa). We recommend keeping both consistent: although the two variants are mathematically equivalent and checkpoints are interchangeable (see below), mixing them uses different numerical paths and introduces minor differences in confidence and final metrics, affecting experimental comparability.
- **Checkpoint interoperability**: The two variants differ only in the matching computation path — no learnable parameter differences. Checkpoints can be used interchangeably; the accelerated version can also load weights trained with the original.
- Accelerated inference only computes similarity for the given anchor keypoints (query rows), which exactly matches the tracking task's output requirements — no information is lost.
- Modules affected: coarse/fine matcher, coarse/fine supervision, sparse slicing of the loss; `SPARSE_QUERY` is the single switch — do not change only one place.
- The sparse variant benefits most when `K` is much smaller than `L` (6worm: K≈18–168 vs L=10816); measured throughput is ~2× under the same VRAM budget.
- Spatial-constrained inference automatically selects the matching implementation (`*_constrained_sparse.py`) — no extra configuration needed.

## Key Configuration (inference section)

| Field | Default | Description |
|---|---|---|
| `search_radius_px` | `0` | Distance limit (pixels). Default `0`/`null` = unlimited; `auto` = p99.9 of inter-frame centroid displacement × multiplier, scaled to 832 inference space, cached in `outputs/<name>/auto_search_radius.json`; numeric = fixed pixels. Constraint applies to both coarse and fine matching |
| `search_radius_auto_multiplier` | `2` | Auto radius multiplier; environment variable `TAP_AUTO_RADIUS_MULT` takes precedence (for sweep experiments) |
| `blackout_other_ids` | `true` | Whether to occlude other targets |
| `other_id_fill` | `bg_image` | Occlusion fill: `bg_image` (per-pixel clean background from prepare, matches training; falls back to `bg_mean` if missing) / `bg_mean` / `black` |
| `draw_edge` | `true` | Whether to draw mask contour edges (shared by training, inference and cycle detection) |
| `edge_width` | `2` | Edge width (px, 832 space; shared by training, inference and evaluation rendering) |
| `maskB_dilate` | `6` | maskB dilation radius |
| `thr` / `step` | `0.1` / `1` | Matching threshold / frame step |
| `always_return` | `true` | Return nearest candidate even without a match |
| `ckpt` | `best` | `best` (auto lowest val_loss) or `.ckpt` path |
| `model_config` | inherits `training` | Inference model architecture; must match checkpoint |
| `centroid_dot.enabled` | `false` | Centroid-dot augmentation branch; code retained, off by default in release method |

Other YAML-configurable fields: `segmentation.near_iou` (seed-frame near-neighbor repair threshold, `null` to disable), `segmentation.bidir` (bidirectional propagation),
`preparation.pad` / `workers` / `val_pairs` / `val_seed`, `training.epochs` / `batch_size` / `seed` / `model_config`,
`evaluation.keypoints_per_id` / `keypoint_names` / `metrics`.

## Checkpoints, Re-runs & Troubleshooting

**Checkpoint mechanism**: `<stage>_<fingerprint>.done` files in `outputs/<name>/.markers/`. The fingerprint is an 8-character hash computed from the stage's relevant config section
(`segment`→`segmentation`, `prepare`→`preparation`, `train`→`training`, plus `ids` and `name`);
**changing the config changes the fingerprint, invalidating old markers**, and the stage will re-run.

**Re-running a stage**:

| Goal | How |
|---|---|
| Re-run a specific stage | Delete `outputs/<name>/.markers/<stage>_<fp>.done` |
| Re-run segmentation for one video | Delete `outputs/<name>/segmentation/<video>/` |
| Re-run inference for one video | Delete `outputs/<name>/match*/<video>/` |
| Rebuild material from scratch | Delete `outputs/<name>/preparation/` and `.markers/prepare_*.done` |

**Common issues**:

- `[INPUT] ...` printed at startup with exit code 2 → fill in the missing `frames`/JSON/CSV/SAM3 weights as prompted.
- `train` reports "missing generated_<name>.py" → run `prepare` first.
- `infer` reports checkpoint not found → the experiment hasn't been trained yet, or `exp_name`/`model_config` mismatch; use `ckpt: <specific path>` as a fallback.
- `infer` reports model config not found → `model_config` is misspelled, or `configs/loftr/<name>.py` doesn't have that variant.
- `eval` reports missing sleap dependencies → set `TAP_PYTHON_SLEAP` to the sleap environment.
- `eval` reports "missing prediction directory" → run `infer` for the corresponding video first.

## GPU & Multi-GPU Usage

| Stage | `--gpus` semantics |
|---|---|
| `segment` | **First value** is set as `CUDA_VISIBLE_DEVICES`, `SAM3_GPU_ID=0` (logical card). E.g. `--gpus 3` uses physical card 3 |
| `train` | All values are assigned to `CUDA_VISIBLE_DEVICES`; number of cards = number of `--gpus` values, uses DDP (e.g. `--gpus 0,1` for dual-GPU) |
| `infer` | Each value is passed as a **physical card number** to the inference script (`--gpu_id`); multiple test videos are assigned round-robin (e.g. `--gpus 4,5,6,7`) |
| `eval` | CPU-side computation; which Python to use is determined by `TAP_PYTHON_SLEAP` |

**Inference pitfall**: The inference script internally sets `CUDA_VISIBLE_DEVICES` based on `--gpu_id`. If you've already set
`CUDA_VISIBLE_DEVICES` in your shell, it conflicts with the script's internal setting and forces all processes onto the same card. **Use `--gpus` to specify physical cards;
do not preset `CUDA_VISIBLE_DEVICES` in the shell when running infer** (`segment`/`train` set it themselves in the stage script — likewise, do not duplicate).

## Directory Structure

```
run_pipeline.py            Single entry point
tap/                       Config loading, format conversion, five-stage orchestration
  config.py                ProjectConfig (YAML parsing, path resolution, variant/directory naming)
  formats.py               Sparse formats (prompt/anchor JSON, GT CSV) read/write and legacy format conversion
  stages/                  segment / prepare / train / infer / eval stage implementations
configs/                   Project YAML (project_template.yaml template, project_zzzworm.yaml example)
  loftr/                   Model configs (eloftr_full=original, eloftr_full_sparse=accelerated, *_hrnet=HRNet backbone)
  data/                    Dataset index configs (generated_<name>.py auto-generated by prepare)
segmentation/sam3_kit/     SAM3 fused bidirectional tracking + ID swap correction (vendored)
preparation/               Mask→material, background extraction, val pair generation (vendored)
inference/                 EloFTR anchor propagation scripts (vendored)
evaluation/                Standard GT adapter layer + RMSE/HOTA metrics library (metrics_lib/)
  run_eval.py              Evaluation CLI (runs in sleap environment)
src/                       EloFTR model code (vendored)
train.py                   EloFTR training entry point
scripts/convert_inputs.py  Legacy format converters
environments/              Dependency specs for both environments
outputs/<name>/            Runtime outputs (git-ignored): segmentation/, preparation/, match*/, metrics*/, .markers/
logs/tb_logs/              Training checkpoints and TensorBoard logs (git-ignored)
```

## Built-in Example

The repository ships template configs that show the complete shape of a real dataset config:

- `configs/project_zzzworm.yaml`: a 6-target nematode dataset (5 videos, anchor at frame 0, GT sampled every even 10× frame)
- `configs/project_7worm.yaml` / `project_7worm_hrnet.yaml`: a 7-target dataset, including the HRNet backbone variant
- `videos/demo_3mice.mp4`: the official demo clip (3 mice), ready to use with **Import from video file** in GUI step 1

Except for the official demo clip, **input files (frame directories, prompt/anchor JSON, GT CSV) and model weights are not distributed with this repository.** Prepare them as described in "Input File Formats" and point the YAML at your own paths; for a first run, copy `configs/project_template.yaml` (see [Usage](#usage-web-gui-recommended) for the GUI, or the Appendix for the command line).
## Appendix: Command-Line Usage (Advanced)

The web GUI is the recommended interface, but every stage can also be driven from the
command line via `run_pipeline.py` — the exact entry point the GUI calls internally.
This is useful for scripting, batch runs, or debugging. For the normal workflow, see
[Usage: Web GUI](#usage-web-gui-recommended) and [WEB_GUIDE.md](WEB_GUIDE.md).

### Quick Start

```bash
# 1. Copy the template and fill in your videos
cp configs/project_template.yaml configs/my_video.yaml

# 2. Full pipeline (single GPU)
python run_pipeline.py --config configs/my_video.yaml --stage all --gpus 0

# 3. Run individual stages / specific videos only
python run_pipeline.py --config configs/my_video.yaml --stage segment --gpus 0,1
python run_pipeline.py --config configs/my_video.yaml --stage infer --only test1 --gpus 0

# 4. Evaluation interpreter (defaults to current python; use sleap environment)
TAP_PYTHON_SLEAP=/path/to/envs/sleap/bin/python \
  python run_pipeline.py --config configs/my_video.yaml --stage eval
```

`--stage all` executes `segment → prepare → train → infer → eval` in order. Completed segmentation/inference directories are automatically skipped;
`cycle` is an optional post-inference step (comparable cost to one inference pass) that runs automatically at the end of `infer`, after trajectory smoothing (`smooth` writes `<video>_smooth` and leaves predictions unchanged); run `--stage cycle` / `--stage smooth` explicitly to redo them.
Stage checkpoints are stored in `outputs/<name>/.markers/`; delete the corresponding `.done` file to re-run that stage (see [Checkpoints, Re-runs & Troubleshooting](#checkpoints-re-runs--troubleshooting)).

### Stage Details

Before running: `run_pipeline.py` calls `validate_inputs(stage)` — it checks **only the inputs needed for that stage**,
prints `[INPUT] ...` and exits with code 2 if anything is missing. Requirements: `segment` needs `frames` + `prompt_points` + SAM3 weights;
`prepare` needs `frames`; `infer` needs `frames` + `anchor_points`; `eval` needs `gt`;
`correct` needs `frames` (and existing masks); `train` performs no additional checks.
This means you can run segmentation first, then annotate anchors and run inference later; `--stage all` requires all inputs upfront.
Each section below covers: **command → what happens internally → outputs → how to check → skip/re-run**.

#### 1) `segment` — SAM3 Segmentation

```bash
python run_pipeline.py --config configs/my_video.yaml --stage segment --gpus 0
```

- **Internals**: For **each** video in `train_videos + test_videos`, runs `segmentation/sam3_kit/sam3_track_fused_v3_bidir.py`
  using its prompt JSON (`ann_frame_idx` seed frame + `id_points` positive points),
  propagating bidirectionally from the seed frame (when `bidir=true`);
  produces per-frame per-ID PNG masks; then runs `fix_id_swaps.py` for identity swap correction.
  Environment variables set by the stage script: `SAM3_CHECKPOINT`, `CUDA_VISIBLE_DEVICES=<first value of --gpus>`, `SAM3_GPU_ID=0`;
  near-neighbor repair threshold is controlled by `segmentation.near_iou` (`null` to disable).
- **Outputs**:
  - `outputs/<name>/segmentation/<video>/masks/frame_<FRAME>_id_<ID>.png`
  - `outputs/<name>/segmentation/<video>/masks_swapfix/` (corrected; preferred by downstream stages)
  - Logs: `.../<video>/segment.log`, `.../<video>/swapfix.log`
- **Check**: `ls outputs/<name>/segmentation/<video>/masks | wc -l` should approximate frame count × ID count; overlay a few masks on frames to visually verify.
- **Skip/re-run**: A directory with existing `*.png` files is skipped; delete it to re-run.
  **Every video (including test videos) must have a prompt JSON** — otherwise SAM3 cannot seed.
  (The zzzworm test videos work without their own prompt because they share the same name as training videos and reuse the same `masks`, hitting the skip logic.)

#### 2) `prepare` — Training Material Generation

```bash
python run_pipeline.py --config configs/my_video.yaml --stage prepare
```

- **Internals** (training videos only):
  1. `prepare_multimouse_from_sam3.py` crops "frame + mask" into square material pairs → `preparation/material/`
     (frame-level parallelism controlled by `preparation.workers`; **default/0 = auto** (half of CPU cores, max 8); each frame is decoded once and shared across all IDs);
  2. `extract_background.py` extracts a clean background from all training videos → `material/background/background.jpg` (single-background assumption);
  3. `flatten_multimouse_material.py` performs holdout (`--holdout_per_id 8`) → `preparation/valsrc/`;
  4. `generate_val_set.py` generates `val_pairs` simulated validation pairs with `val_seed` → `preparation/val_pairs/`;
  5. Writes `configs/data/generated_<name>.py` (MegaDepth-style, pointing to material and val_pairs with **absolute paths**).
- **Outputs**: `outputs/<name>/preparation/{material,valsrc,val_pairs}/`, `configs/data/generated_<name>.py`,
  logs: `prepare_<video>.log`, `extract_background.log`, `flatten.log`, `genval.log`.
- **Check**: `ls outputs/<name>/preparation/material | wc -l` should have material pairs; `val_pairs/` should have 200 samples;
  `cat configs/data/generated_<name>.py` should have correct paths.
- **Skip/re-run**: Skipped if the `.done` fingerprint exists; delete `outputs/<name>/preparation/` and `.markers/prepare_*.done` to re-run.
  Changing `preparation.pad` / `val_pairs` / `val_seed` triggers a fingerprint change and automatic re-run (`workers` only affects speed, not fingerprints).
  (`--only <video>` regenerates material for that video only, without regenerating val/config.)

#### 3) `train` — EloFTR Training

```bash
python run_pipeline.py --config configs/my_video.yaml --stage train --gpus 0,1
```

- **Internals**: `train.py <generated_config> configs/loftr/<model_config>.py --exp_name=<exp_name> ...`;
  multi-GPU uses DDP via `CUDA_VISIBLE_DEVICES=<--gpus>`; `ELOFTR_DRAW_CENTROID_DOT=0` (centroid-dot augmentation is excluded from the release method);
  epochs/batch/seed come from the `training` section. A checkpoint is saved per epoch (filename includes `val_loss=`).
- **Outputs**: `logs/tb_logs/<exp_name>/version_*/checkpoints/epoch=*-val_loss=*.ckpt`, log: `outputs/<name>/train.log`.
  `exp_name` = `<name>` (RepVGG) or `<name>_<model_config>` (other variants).
- **Check**: Monitor the val_loss curve in training logs / TensorBoard; confirm the checkpoint directory is growing.
- **Skip/re-run**: Skipped if the `.done` fingerprint exists. `--only` has no effect on train (ignored with a warning).
  To retrain: delete `.markers/train_*.done`, or modify the `training` section to trigger a fingerprint change.
- Without `--stage all`, train requires `configs/data/generated_<name>.py` to exist; otherwise it reports "missing ... please run prepare stage first".

#### 4) `infer` — Propagation Inference

```bash
python run_pipeline.py --config configs/my_video.yaml --stage infer --gpus 0
python run_pipeline.py --config configs/my_video.yaml --stage infer --only test1 --gpus 2
```

- **Internals**: For each test video, starting from its `anchor_points` (`anchor_frame` + `id_points`),
  runs `inference/multimouse_match_anchor_to_all_frames.py` for frame-by-frame chained matching, propagating keypoints across the video;
  relies on the test video's masks (edge tracing + occlusion by other targets). **Checkpoint is determined by `inference.ckpt`**:
  `best` = automatically selects the lowest val_loss checkpoint under `logs/tb_logs/<exp_name>`; or specify a `.ckpt` path (absolute or relative to repo root).
  Model architecture is taken from `inference.model_config` (defaults to inheriting `training.model_config`); both must match.
  Distance limit is controlled by `search_radius_px` and defaults to `0` (disabled; `auto` computes from p99.9 of inter-frame centroid displacement × multiplier on test video masks,
  cached in `outputs/<name>/auto_search_radius.json`).
- **Outputs**: `outputs/<name>/match[variant]/<video>/id_<KK>/frameB_<FRAME>_id_<KK>_pred.txt`
  (each file has K lines = K keypoint coordinates for that ID), log: `.../<video>.log`.
- **Check**: `ls .../<video>/id_01 | wc -l` should approximate the video's frame count; overlay a few frames to check trajectory continuity.
- **Skip/re-run**: A directory with existing `id_*/frameB_*_pred.txt` is skipped; delete it to re-run.
  Multiple test videos are distributed round-robin across `--gpus`.

#### 5) `eval` — Metrics

```bash
TAP_PYTHON_SLEAP=/path/to/envs/sleap/bin/python \
  python run_pipeline.py --config configs/my_video.yaml --stage eval
# Or call the CLI directly:
TAP_PYTHON_SLEAP=... python evaluation/run_eval.py --config configs/my_video.yaml --stddev 0.1
```

- **Internals**: `evaluation/run_eval.py` reads the project config; for each test video **with a gt**:
  converts the sparse GT CSV and predictions (anchor frame uses anchor JSON given points; other frames read `pred.txt`) into sleap `Labels`,
  performs Hungarian re-matching, then computes:
  - `rmse_all`: RMSE across all keypoints
  - `rmse_endpoints`: RMSE for first/last keypoints
  - `hota_all` / `hota_endpoints`: keypoint-HOTA (`--stddev` is the OKS σ, default 0.1)
  Summary provides equal-weight means, frame-weighted means, and combined HOTA from re-matching all videos together.
- **Outputs**: `outputs/<name>/metrics[variant]/{per_video.csv,summary.json}`, log: `outputs/<name>/eval.log`.
- **Check**: Per-video RMSE/HOTA printed to terminal, with a `SUMMARY` at the end.
- Test videos without `gt` are skipped (`[skip] <video> no gt provided`); exits with code 1 if no evaluable videos exist.
