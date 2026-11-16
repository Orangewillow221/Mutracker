"""trackanypoint 标准稀疏标注格式。

核心约定：无论训练集还是测试集，**通常只有 1 帧带关键点**，其余帧无标注。
因此三种输入文件全部是稀疏的：

1) SAM3 分割播种点 prompt_points.json
   {
     "ann_frame_idx": 40,                 # 在第几帧播种
     "id_points": {"1": [[x,y], ...], "2": [...]}   # 全部为正提示点
   }

2) EloFTR 预测起始点 anchor_points.json
   {
     "frame": 0,
     "id_points": {"1": [[x,y], ...], ...}
   }

3) 真值 gt.csv（仅标注帧出现；可以只覆盖部分帧/ID/关键点）
   frame,id,kp,x,y
   0,1,0,176.1,105.5
   ...

另提供从历史格式（zzzworm 的 "1:(x,y),..;2:.." 锚点串、DLC 多动物 csv）
转换到标准格式的函数。
"""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np


# ---------- prompt / anchor JSON ----------

def load_point_json(p: Path) -> Tuple[int, Dict[int, np.ndarray]]:
    d = json.loads(Path(p).read_text(encoding="utf-8"))
    frame_key = "ann_frame_idx" if "ann_frame_idx" in d else "frame"
    frame = int(d.get(frame_key, 0))
    ids = {int(k): np.asarray(v, dtype=float).reshape(-1, 2)
           for k, v in d["id_points"].items()}
    return frame, ids


def save_anchor_json(p: Path, frame: int, id_points: Dict[int, np.ndarray]) -> None:
    obj = {"frame": int(frame),
           "id_points": {str(k): np.asarray(v).reshape(-1, 2).tolist()
                         for k, v in sorted(id_points.items())}}
    Path(p).write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def save_prompt_json(p: Path, ann_frame: int, id_points: Dict[int, np.ndarray]) -> None:
    obj = {"ann_frame_idx": int(ann_frame),
           "id_points": {str(k): np.asarray(v).reshape(-1, 2).tolist()
                         for k, v in sorted(id_points.items())}}
    Path(p).write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def points_to_anchor_spec(id_points: Dict[int, np.ndarray]) -> str:
    """转成推理脚本 --id_points 使用的历史串: 1:(x,y),..;2:.."""
    parts = []
    for oid in sorted(id_points):
        pts = [f"({float(x):.3f},{float(y):.3f})" for x, y in np.asarray(id_points[oid]).reshape(-1, 2)]
        parts.append(f"{oid}:" + ",".join(pts))
    return ";".join(parts)


def parse_legacy_anchor_spec(spec: str) -> Dict[int, np.ndarray]:
    """解析历史锚点串 1:(x,y),(x,y);2:.."""
    out: Dict[int, np.ndarray] = {}
    for chunk in spec.strip().split(";"):
        chunk = chunk.strip()
        if not chunk:
            continue
        m = re.match(r"^(\d+)\s*:(.*)$", chunk)
        if not m:
            raise ValueError(f"cannot parse anchor segment: {chunk!r}")
        oid = int(m.group(1))
        pts = [(float(x), float(y)) for x, y in re.findall(r"\(\s*([-\d.]+)\s*,\s*([-\d.]+)\s*\)", m.group(2))]
        if not pts:
            raise ValueError(f"no points parsed for id {oid}")
        out[oid] = np.asarray(pts, dtype=float)
    return out


# ---------- GT 稀疏 CSV ----------

def load_gt_csv(p: Path) -> Dict[int, Dict[int, Dict[int, Tuple[float, float]]]]:
    """返回 {frame: {id: {kp_idx: (x, y)}}}。"""
    out: Dict[int, Dict[int, Dict[int, Tuple[float, float]]]] = {}
    with open(p, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            fr, oid, kp = int(row["frame"]), int(row["id"]), int(row["kp"])
            x, y = row.get("x"), row.get("y")
            if x is None or y is None or x == "" or y == "":
                continue  # 缺关键点直接缺席
            out.setdefault(fr, {}).setdefault(oid, {})[kp] = (float(x), float(y))
    return out


def write_gt_csv(p: Path, rows: List[Tuple[int, int, int, float, float]]) -> None:
    """rows: [(frame, id, kp, x, y), ...]，按 frame/id/kp 排序后写出。"""
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["frame", "id", "kp", "x", "y"])
        w.writerows(sorted(rows, key=lambda r: (r[0], r[1], r[2])))


def convert_dlc_multianimal_csv(csv_path: Path, out_path: Path,
                                frame_step: int = 10, seg_offset: int = 0) -> int:
    """DLC 多动物 csv -> 标准 GT csv。

    适配 zzzworm 形态：第 0 行 bodyparts 形如 point{k}/{id}（成对的 x,y），
    第 1 行 coords，首列文件名 {seg}/frame_NNNNNN.png，缺关键点为空单元。

    frame_step: DLC 标注帧编号 -> 视频帧号的倍率（10×采样数据集 = 10）。
    seg_offset: 再叠加的段内/段间偏移（默认 0）。
    """
    lines = Path(csv_path).read_text(encoding="utf-8").splitlines()
    header = next(csv.reader([lines[0]]))
    # bodyparts 行的 x、y 两列同名（pointK/ID 各出现两次），按【对】步进：
    # 第 j 对（0-based）的数据位于 rec[1+2j], rec[2+2j]
    col_map: List[Tuple[int, int]] = []
    for j in range((len(header) - 1) // 2):
        m = re.match(r"^point(\d+)/(\d+)$", header[1 + 2 * j].strip())
        if not m:
            raise ValueError(f"cannot parse column name {header[1 + 2 * j]!r} (expected pointK/ID)")
        col_map.append((int(m.group(1)), int(m.group(2))))

    rows: List[Tuple[int, int, int, float, float]] = []
    rdr = csv.reader(lines[2:])
    for rec in rdr:
        if not rec or not rec[0].strip():
            continue
        m = re.search(r"frame_(\d+)\.(?:png|jpg)", rec[0])
        if not m:
            continue
        frame = int(m.group(1)) * frame_step + seg_offset
        for j, (kp, oid) in enumerate(col_map):
            ix, iy = 1 + 2 * j, 2 + 2 * j
            if len(rec) <= iy:
                break  # 行尾空列被省略
            x, y = rec[ix].strip(), rec[iy].strip()
            if not x or not y:
                continue
            rows.append((frame, oid, kp - 1, float(x), float(y)))  # kp 转 0-based
    write_gt_csv(out_path, rows)
    return len(rows)
