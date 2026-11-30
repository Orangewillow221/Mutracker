"""把 topology_smooth_export/run.py 的流程套到我们的预测目录上。

顺序与 run.py 完全一致：
  1. 空间图平滑（默认按标注顺序连成链，只移动度为 2 的中间点）
  2. 自适应时间平滑（Hampel 去跳点 + responsive/stable 两版高斯按速度加权）

算法全部 import 自同目录的 ``smooth.py`` / ``spatial_smooth.py``（原封不动），
这里只替换 I/O：读 ``id_XX/frameB_*_pred.txt``，写 ``<video>_smooth``。
不改原始预测。
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .smooth import GAUSS_SIGMA, PRED_RE, _read_xy, _write_xy, smooth_predictions
from .spatial_smooth import smooth_pose_graph


def _chain_edges(k: int) -> list[tuple[int, int]]:
    """run.py 的默认连线：按输入点顺序连成链 0—1—…—(k-1)。"""
    return [(i, i + 1) for i in range(k - 1)]


def smooth_match_dir(
    match_dir: Path,
    out_dir: Path,
    gauss_sigma: float = GAUSS_SIGMA,
    edges: list[tuple[int, int]] | None = None,
    weights: dict[int, float] | None = None,
) -> dict:
    """读 ``id_XX/frameB_*_pred.txt``，空间 + 时间平滑后写入 out_dir。

    edges 为 None 时按每只动物的点数连成链（与 run.py 的缺省一致）。
    返回统计 meta（同时写 out_dir/smooth_meta.json）。
    """
    match_dir = Path(match_dir)
    out_dir = Path(out_dir)
    if match_dir.resolve() == out_dir.resolve():
        raise ValueError(f"refusing to overwrite the source directory: {match_dir}")

    by_id: dict[int, dict[int, np.ndarray]] = {}
    for id_dir in sorted(p for p in match_dir.iterdir() if p.is_dir() and p.name.startswith("id_")):
        oid = int(id_dir.name.split("_")[1])
        frames: dict[int, np.ndarray] = {}
        for f in id_dir.glob("frameB_*_pred.txt"):
            m = PRED_RE.match(f.name)
            if not m:
                continue
            frames[int(m.group(1))] = _read_xy(f)
        if frames:
            by_id[oid] = frames
    if not by_id:
        raise FileNotFoundError(f"no id_*/frameB_*_pred.txt under {match_dir}")

    all_idx = [fi for frames in by_id.values() for fi in frames]
    origin = min(all_idx)
    span = max(all_idx) - origin + 1
    per_id = {}
    total_fix = 0
    for oid, frames in sorted(by_id.items()):
        k = max(v.shape[0] for v in frames.values())
        if k == 0:
            continue
        arr = np.full((span, k, 2), np.nan, np.float64)
        present = []            # (frame, 该帧原始行数)：写出时不能补成 k 行
        for fi, pts in frames.items():
            n = min(k, pts.shape[0])
            arr[fi - origin, :n] = pts[:n]
            present.append((fi, n))

        # 1. 空间平滑（run.py: spatial_smooth.smooth_pose_graph）
        spatial = smooth_pose_graph(arr, edges if edges is not None else _chain_edges(k), weights)
        # 2. 时间平滑（run.py: preds = {frame: {"1": [...]}} → smooth_predictions(adaptive=True)）
        preds = {
            f: {"1": [tuple(p) if np.isfinite(p).all() else None for p in row]}
            for f, row in enumerate(spatial)
        }
        smoothed, n_fix = smooth_predictions(preds, ["1"], span, gauss_sigma, adaptive=True)
        result = np.full(arr.shape, np.nan)
        for f, row in smoothed.items():
            for i, point in enumerate(row["1"]):
                if point is not None:
                    result[f, i] = point
        total_fix += n_fix

        id_out = out_dir / f"id_{oid:02d}"
        for fi, n in present:
            # 只写该帧原本的行数；不同帧行数不一致时不能补 NaN 行
            _write_xy(id_out / f"frameB_{fi:06d}_id_{oid:02d}_pred.txt",
                      result[fi - origin, :n])
        per_id[str(oid)] = {
            "frames": len(present),
            "keypoints": int(k),
            "spikes_replaced": int(n_fix),
        }

    meta = {
        "method": "graph_spatial+adaptive_time",
        "spatial": {
            "strength": 0.3,
            "passes": 2,
            "edges": "chain" if edges is None else [list(e) for e in edges],
            "weights": {str(k): v for k, v in (weights or {}).items()},
        },
        "gauss_sigma_frames": float(gauss_sigma),
        "source": str(match_dir),
        "spikes_replaced": int(total_fix),
        "ids": per_id,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "smooth_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return meta
