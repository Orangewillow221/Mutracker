---
layout: page
title: Datasets
permalink: /Datasets/
---

## Downloads

We have no restrictions on data availability. The benchmark video datasets used in this study —
behavioural recordings of mice, Drosophila, zebrafish and C. elegans, each with sparse keypoint
annotations — are publicly available at
[https://doi.org/10.5281/zenodo.2529298278](https://doi.org/10.5281/zenodo.2529298278).

| Recording | Individuals | Keypoints |
|---|---|---|
| 17 Drosophila | 17 | head, centre, tail |
| 12 Drosophila | 12 | head, centre, tail |
| Mice (groups of 2–5) | 2–5 | 12 (snout → tail) |
| Zebrafish (groups of 5, 7) | 5 / 7 | head, centre, tail |
| 6 C. elegans | 6 | head, tail |
| 7 C. elegans | 7 | head, tail |

In addition, behavioural recordings of **BTBR and C57BL/6J mice** — an autism mouse dataset — are
available separately at
[https://doi.org/10.5281/zenodo.2529664979](https://doi.org/10.5281/zenodo.2529664979).

Each release contains the frame folders, the sparse ground-truth file, and the prompt/anchor
files used to reproduce the published numbers. Checkpoints are not distributed, since they are
regenerated from a single prompted frame per video.

## Input files

A project points at frame folders and three small files per video. All coordinates are in
pixels of the original frame.

**Prompt file** — one seed frame per video, one positive point per animal:

```json
{
  "ann_frame_idx": 40,
  "id_points": {"1": [[176, 105], [172, 138], [180, 170]],
                "2": [[320, 210], [318, 244], [316, 278]]}
}
```

**Anchor file** — the frame where every individual is annotated. Inference propagates from it in
both directions, so it can be any frame, not necessarily the first:

```json
{"frame": 0, "id_points": {"1": [[174, 108], [171, 141], [178, 173]]}}
```

**Ground truth** — sparse keypoints, one row per point; omit rows for missing points
(no interpolation is performed). `kp` is 0-based:

```csv
frame,id,kp,x,y
0,1,0,176.12,105.54
0,1,1,172.90,138.72
10,1,0,178.01,106.10
```

### Converting legacy formats

```bash
# anchor string "1:(x,y),..;2:.." -> anchor JSON
python scripts/convert_inputs.py anchor anchor_seq1.txt seq1_anchor.json

# DLC multi-animal CSV -> standard GT CSV
python scripts/convert_inputs.py gt 1.csv seq1_gt.csv --frame-step 10 --only-even

# one DLC frame -> SAM3 prompt JSON
python scripts/convert_inputs.py prompt 1.csv seq2_prompt.json --dlc-frame 0
```
