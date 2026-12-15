"""mutracker standard sparse annotation format.

Core convention: for both training and test sets, **usually only 1 frame has keypoints**; the rest are unlabeled.
So all three input file types are sparse:

1) SAM3 segmentation seed points prompt_points.json
   {
     "ann_frame_idx": 40,                 # which frame to seed on
     "id_points": {"1": [[x,y], ...], "2": [...]}   # all positive prompt points
   }

2) EloFTR prediction start points anchor_points.json
   {
     "frame": 0,
     "id_points": {"1": [[x,y], ...], ...}
   }

3) Ground truth gt.csv (only appears for annotated frames; may cover only some frames/IDs/keypoints)
   frame,id,kp,x,y
   0,1,0,176.1,105.5
   ...

Also provides converters from legacy formats (zzzworm's "1:(x,y),..;2:.." anchor string, DLC multi-animal csv)
to the standard format.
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
    """Read (width, height) from the first valid frame; returns None if nothing could be read."""
    import cv2

    for f in sorted(Path(frames_dir).iterdir()):
        if f.is_file() and f.suffix.lower() in _FRAME_EXTS:
            img = cv2.imread(str(f))
            if img is not None:
                return int(img.shape[1]), int(img.shape[0])
    return None


def validate_point_json(p: Path, kind: str = "prompt", n_frames: int | None = None,
                        img_wh=None) -> Tuple[int, Dict[int, np.ndarray]]:
    """Strictly validate a prompt / anchor annotation file; any problem raises an error with context.

    Rules (no silent fallbacks):
      - only single-frame seeding is allowed; multi-frame structures such as frames / frame_points are rejected outright;
      - the frame key may be ann_frame_idx or frame (if both are present the values must agree; if neither, frame 0);
      - id_points must be non-empty, at least one ID must have points, coordinates must be finite;
      - when n_frames / img_wh are given, frame index and coordinate ranges are validated.
    Note: every configured ID is not required to have points -- some IDs appear late or are simply not tracked in this run, which is legal usage.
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
        # Legacy files (such as manyfly_20seg anchors) omit the frame key, which means frame 0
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
    """Convert to the legacy string used by the inference script's --id_points: 1:(x,y),..;2:.."""
    parts = []
    for oid in sorted(id_points):
        pts = [f"({float(x):.3f},{float(y):.3f})" for x, y in np.asarray(id_points[oid]).reshape(-1, 2)]
        parts.append(f"{oid}:" + ",".join(pts))
    return ";".join(parts)


def parse_legacy_anchor_spec(spec: str) -> Dict[int, np.ndarray]:
    """Parse a legacy anchor string 1:(x,y),(x,y);2:.."""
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


# ---------- GT sparse CSV ----------

def load_gt_csv(p: Path) -> Dict[int, Dict[int, Dict[int, Tuple[float, float]]]]:
    """Return {frame: {id: {kp_idx: (x, y)}}}."""
    out: Dict[int, Dict[int, Dict[int, Tuple[float, float]]]] = {}
    with open(p, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            fr, oid, kp = int(row["frame"]), int(row["id"]), int(row["kp"])
            x, y = row.get("x"), row.get("y")
            if x is None or y is None or x == "" or y == "":
                continue  # a missing keypoint is simply absent
            out.setdefault(fr, {}).setdefault(oid, {})[kp] = (float(x), float(y))
    return out


def write_gt_csv(p: Path, rows: List[Tuple[int, int, int, float, float]]) -> None:
    """rows: [(frame, id, kp, x, y), ...], written out sorted by frame/id/kp."""
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["frame", "id", "kp", "x", "y"])
        w.writerows(sorted(rows, key=lambda r: (r[0], r[1], r[2])))


def convert_dlc_multianimal_csv(csv_path: Path, out_path: Path,
                                frame_step: int = 10, seg_offset: int = 0) -> int:
    """DLC multi-animal csv -> standard GT csv.

    Adapted to the zzzworm layout: row 0's bodyparts look like point{k}/{id} (paired x,y),
    row 1 is coords, the first column is a file name {seg}/frame_NNNNNN.png, and missing keypoints are empty cells.

    frame_step: multiplier from DLC annotation frame index -> video frame index (10x-subsampled dataset = 10).
    seg_offset: additional intra-/inter-segment offset (default 0).
    """
    lines = Path(csv_path).read_text(encoding="utf-8").splitlines()
    header = next(csv.reader([lines[0]]))
    # The x and y columns of the bodyparts row share the same name (pointK/ID appears twice), so step by 【pairs】:
    # the data of pair j (0-based) is at rec[1+2j], rec[2+2j]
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
                break  # empty trailing columns are omitted
            x, y = rec[ix].strip(), rec[iy].strip()
            if not x or not y:
                continue
            rows.append((frame, oid, kp - 1, float(x), float(y)))  # convert kp to 0-based
    write_gt_csv(out_path, rows)
    return len(rows)
