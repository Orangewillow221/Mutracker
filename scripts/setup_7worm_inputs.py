#!/usr/bin/env python3
"""为 7worm 数据集生成标准输入（基于原视频帧）。
   GT 帧号 ×10 映射到原视频（clip 第 N 帧 = 原视频第 N*10 帧）。"""
import csv, json, os, re
from pathlib import Path

SRC = Path(os.environ.get("TAP_7WORM_SRC", "data/7worm_clips5_CSV"))
OUT = Path(os.environ.get("TAP_7WORM_OUT", "configs/7worm_inputs"))
OUT.mkdir(parents=True, exist_ok=True)

# 数据集结构：第一层 1..5 = 5 个标注者；每个标注者目录下的
# 子文件夹 1..5 / 1.csv..5.csv = 5 段视频（对应 7wormcut seq1..5）。
# 统一使用标注者 1：seq{s} 的标注在 SRC/1/{s}.csv。
ANNOTATOR = 1

FRAME_STEP = 10  # clip 帧号 → 原视频帧号倍率


def parse_dlc_csv(csv_path: Path):
    lines = csv_path.read_text("utf-8").splitlines()
    header = next(csv.reader([lines[0]]))
    col_map = []
    for j in range((len(header) - 1) // 2):
        m = re.match(r"^point(\d+)/(\d+)$", header[1 + 2 * j].strip())
        if not m:
            raise ValueError(f"列名 {header[1+2*j]!r} 无法解析")
        col_map.append((int(m.group(1)) - 1, int(m.group(2))))
    frames = {}
    for rec in csv.reader(lines[2:]):
        if not rec or not rec[0].strip():
            continue
        m = re.search(r"frame_(\d+)\.", rec[0])
        if not m:
            continue
        clip_frame = int(m.group(1))
        orig_frame = clip_frame * FRAME_STEP  # 映射到原视频
        per_id = {}
        for j, (kp, oid) in enumerate(col_map):
            ix, iy = 1 + 2 * j, 2 + 2 * j
            if len(rec) <= iy:
                break
            x, y = rec[ix].strip(), rec[iy].strip()
            if not x or not y:
                continue
            per_id.setdefault(oid, []).append((kp, float(x), float(y)))
        frames[orig_frame] = per_id
    return frames


def write_gt_csv(frames, out_path: Path):
    rows = []
    for fidx in sorted(frames):
        for oid in sorted(frames[fidx]):
            for kp, x, y in frames[fidx][oid]:
                rows.append((fidx, oid, kp, x, y))
    with out_path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame", "id", "kp", "x", "y"])
        w.writerows(rows)
    return len(rows)


def write_point_json(out_path: Path, ann_frame: int, frames, kind: str):
    f0 = frames[ann_frame]
    id_points = {}
    for oid in sorted(f0):
        pts = sorted(f0[oid])
        id_points[str(oid)] = [[x, y] for _, x, y in pts]
    data = {"id_points": id_points}
    if kind == "prompt":
        data["ann_frame_idx"] = ann_frame
    else:
        data["frame"] = ann_frame
    out_path.write_text(json.dumps(data, indent=2), "utf-8")


for clip in range(1, 6):
    frames = parse_dlc_csv(SRC / str(ANNOTATOR) / f"{clip}.csv")
    n = write_gt_csv(frames, OUT / f"seq{clip}_gt.csv")
    # prompt/anchor 用原视频帧 0
    write_point_json(OUT / f"seq{clip}_prompt.json", 0, frames, "prompt")
    write_point_json(OUT / f"seq{clip}_anchor.json", 0, frames, "anchor")
    print(f"seq{clip}: {len(frames)} GT frames (orig idx 0..{max(frames)}), {n} points")
print("done")
