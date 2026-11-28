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
import math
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


_FRAME_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def frame_size(frames_dir: Path):
    """读首个有效帧的 (width, height)；读不到返回 None。"""
    import cv2

    for f in sorted(Path(frames_dir).iterdir()):
        if f.is_file() and f.suffix.lower() in _FRAME_EXTS:
            img = cv2.imread(str(f))
            if img is not None:
                return int(img.shape[1]), int(img.shape[0])
    return None


def validate_point_json(p: Path, kind: str = "prompt", n_frames: int | None = None,
                        img_wh=None) -> Tuple[int, Dict[int, np.ndarray]]:
    """严格校验 prompt / anchor 标注文件；任何异常都抛出带上下文的错误。

    规则（不做静默兜底）：
      - 只允许单帧播种，出现 frames / frame_points 等多帧结构直接拒绝；
      - 帧键可为 ann_frame_idx 或 frame（两者都在时数值必须一致；都缺省为第 0 帧）；
      - id_points 非空、至少一个 ID 有点、坐标有限；
      - 给了 n_frames / img_wh 时校验帧号与坐标范围。
    注意：不要求每个配置 ID 都有点——部分 ID 晚出现或本次不追踪是合法用法。
    """
    path = Path(p)
    if not path.is_file():
        raise FileNotFoundError(f"annotation file not found: {path}")
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise ValueError(f"{path}: invalid JSON: {e}")
    if not isinstance(d, dict):
        raise ValueError(f"{path}: top level must be a JSON object")

    for key in ("frames", "frame_points", "multi_frame"):
        if key in d:
            raise ValueError(f"{path}: multi-frame annotation ('{key}') is not supported; "
                             f"annotate exactly one seed frame")

    fkey = "ann_frame_idx" if kind == "prompt" else "frame"
    present = [k for k in ("ann_frame_idx", "frame") if k in d]
    if not present:
        # 历史文件（如 manyfly_20seg 的 anchor）不写帧键，语义等同第 0 帧
        frame = 0
    else:
        fkey = present[0]
        try:
            frame = int(d[fkey])
        except (TypeError, ValueError):
            raise ValueError(f"{path}: '{fkey}' must be an integer, got {d[fkey]!r}")
        if len(present) == 2:
            try:
                other = int(d[present[1]])
            except (TypeError, ValueError):
                raise ValueError(f"{path}: '{present[1]}' must be an integer, got {d[present[1]]!r}")
            if other != frame:
                raise ValueError(f"{path}: conflicting seed frames "
                                 f"({present[0]}={frame} vs {present[1]}={other})")
    if n_frames is not None and not (0 <= frame < n_frames):
        raise ValueError(f"{path}: seed frame {frame} out of range "
                         f"(video has {n_frames} frames, valid 0..{n_frames - 1})")

    idp = d.get("id_points")
    if not isinstance(idp, dict) or not idp:
        raise ValueError(f"{path}: 'id_points' must be a non-empty object")

    ids: Dict[int, np.ndarray] = {}
    n_nonempty = 0
    for k, v in idp.items():
        try:
            oid = int(k)
        except (TypeError, ValueError):
            raise ValueError(f"{path}: ID key {k!r} is not an integer")
        if not isinstance(v, list):
            raise ValueError(f"{path}: ID {oid}: points must be a list")
        pts = []
        for i, pt in enumerate(v):
            if not (isinstance(pt, (list, tuple)) and len(pt) == 2):
                raise ValueError(f"{path}: ID {oid} point #{i}: expected [x, y], got {pt!r}")
            x, y = float(pt[0]), float(pt[1])
            if not (math.isfinite(x) and math.isfinite(y)):
                raise ValueError(f"{path}: ID {oid} point #{i}: non-finite coordinate ({x}, {y})")
            if img_wh is not None:
                w, h = img_wh
                if not (0 <= x < w and 0 <= y < h):
                    raise ValueError(f"{path}: ID {oid} point #{i} ({x:.1f}, {y:.1f}) "
                                     f"outside image {w}x{h}")
            pts.append((x, y))
        if pts:
            n_nonempty += 1
        ids[oid] = np.asarray(pts, dtype=float).reshape(-1, 2)

    if n_nonempty == 0:
        raise ValueError(f"{path}: annotation contains no points at all")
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
