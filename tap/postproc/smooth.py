"""推理之后的轨迹平滑。不改原始预测，另写一份目录。

与物种、分辨率无关，只看这一只动物自己的点：

1. Hampel 去跳点。偏离前后各 3 帧的中位数，超过
   ``max(3 × 1.4826 × MAD, 0.35 × 身体半径)`` 就拉回中位数。
   身体半径是关键点云到中心的中位距离。点少于 3 个时改用步长。
2. 居中高斯，σ = 2.5 帧。去掉逐帧匹配的抖动，匀速运动不会拖尾。

缺测帧保持缺测，不把缺口补上。

命令行::

    python -m tap.smooth --match-dir outputs/<name>/match/<video>

默认写到同级的 ``<video>_smooth``。
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

HAMPEL_HALF = 3
HAMPEL_NSIG = 3.0
FLOOR_FRAC = 0.35
GAUSS_SIGMA = 2.5

PRED_RE = re.compile(r"frameB_(\d+)_id_(\d+)_pred\.txt$")


def body_radius(points: np.ndarray) -> float:
    """一个体的尺度：各帧关键点到中位数中心的距离，再取中位数。

    points: (T, K, 2)。点太少时退回到步长的倍数，仍然不使用绝对像素。
    """
    radii = []
    for t in range(points.shape[0]):
        p = points[t]
        ok = np.isfinite(p).all(axis=-1)
        if int(ok.sum()) < 3:
            continue
        center = np.median(p[ok], axis=0)
        radii.append(np.median(np.linalg.norm(p[ok] - center, axis=-1)))
    if radii:
        return float(np.median(radii))
    step = np.linalg.norm(np.diff(points, axis=0), axis=-1)
    med = np.nanmedian(step)
    if not np.isfinite(med) or med <= 0:
        return 1.0
    return float(med) * 8.0


def hampel(points: np.ndarray, radius: float, half: int = HAMPEL_HALF,
           n_sig: float = HAMPEL_NSIG, floor_frac: float = FLOOR_FRAC) -> tuple[np.ndarray, int]:
    """把孤立跳点换成局部中位数。返回 (修正后的点, 修正个数)。"""
    out = points.copy()
    floor = floor_frac * radius
    n_fix = 0
    t_len, n_kpt = points.shape[:2]
    for ki in range(n_kpt):
        series = points[:, ki]
        finite = np.isfinite(series).all(axis=-1)
        for t in np.flatnonzero(finite):
            window = series[max(0, t - half):min(t_len, t + half + 1)]
            window = window[np.isfinite(window).all(axis=-1)]
            if len(window) < 5:
                continue
            med = np.median(window, axis=0)
            mad = float(np.median(np.linalg.norm(window - med, axis=-1)))
            thr = max(n_sig * 1.4826 * mad, floor)
            if float(np.linalg.norm(series[t] - med)) > thr:
                out[t, ki] = med
                n_fix += 1
    return out, n_fix


def centered_gaussian(points: np.ndarray, sigma: float = GAUSS_SIGMA) -> np.ndarray:
    """居中高斯。只改原来有值的帧，缺测留空。"""
    if sigma <= 0:
        return points.copy()
    if len(points) < 2:
        return points.copy()
    rad = max(1, int(np.ceil(3 * sigma)))
    t = np.arange(-rad, rad + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * (t / sigma) ** 2)
    out = np.full_like(points, np.nan)
    for ki in range(points.shape[1]):
        for d in range(2):
            sample = points[:, ki, d].astype(np.float64)
            valid = np.flatnonzero(np.isfinite(sample))
            for run in np.split(valid, np.flatnonzero(np.diff(valid) > 1) + 1):
                if not len(run):
                    continue
                values = sample[run]
                start = (len(kernel) - 1) // 2
                stop = start + len(run)
                numerator = np.convolve(values, kernel, mode="full")[start:stop]
                weight = np.convolve(np.ones(len(run)), kernel, mode="full")[start:stop]
                out[run, ki, d] = numerator / weight
    return out


def smooth_animal(points: np.ndarray, gauss_sigma: float = GAUSS_SIGMA) -> tuple[np.ndarray, int, float]:
    """points: (T, K, 2)。返回 (平滑结果, 跳点数, 身体半径)。"""
    radius = body_radius(points)
    despiked, n_fix = hampel(points, radius)
    return centered_gaussian(despiked, gauss_sigma), n_fix, radius


def smooth_predictions(preds: dict, ids: list[str], n_frames: int,
                       gauss_sigma: float = GAUSS_SIGMA, *, adaptive: bool = False) -> tuple[dict, int]:
    """平滑渲染器读入的预测。结构不变，缺测仍是 None。"""
    out = {fi: dict(by_id) for fi, by_id in preds.items()}
    n_fix = 0
    for id_str in ids:
        lengths = [len(by_id[id_str]) for by_id in preds.values() if id_str in by_id]
        if not lengths:
            continue
        k = max(lengths)
        arr = np.full((n_frames, k, 2), np.nan, np.float64)
        for fi, by_id in preds.items():
            pts = by_id.get(id_str)
            if not pts:
                continue
            for j, pt in enumerate(pts):
                if pt is not None:
                    arr[fi, j, 0] = pt[0]
                    arr[fi, j, 1] = pt[1]
        if adaptive and gauss_sigma > 0:
            radius = body_radius(arr)
            cleaned, n_id_fix = hampel(arr, radius)
            responsive = centered_gaussian(cleaned, gauss_sigma)
            stable = centered_gaussian(cleaned, 2.2 * gauss_sigma)
            # Measure motion after the first pass so raw jitter does not force
            # the smoother into fast-motion mode. Keep decisions per point.
            delta = np.linalg.norm(np.diff(responsive, axis=0), axis=-1)
            delta = np.nan_to_num(delta, nan=0.0)
            speed = np.maximum(np.pad(delta, ((1, 0), (0, 0))),
                               np.pad(delta, ((0, 1), (0, 0))))
            weight = np.clip(speed / max(1.0, radius * 0.10), 0, 1)[..., None]
            offset = (stable - responsive) * (1 - weight)
            limit = max(1.0, 0.12 * radius)
            scale = np.minimum(1, limit / np.maximum(np.linalg.norm(offset, axis=-1), 1e-6))
            smoothed = responsive + offset * scale[..., None]
        else:
            smoothed, n_id_fix, _radius = smooth_animal(arr, gauss_sigma)
        n_fix += n_id_fix
        for fi, by_id in preds.items():
            pts = by_id.get(id_str)
            if not pts:
                continue
            new_pts = []
            for j, pt in enumerate(pts):
                if pt is None:
                    new_pts.append(None)
                    continue
                x, y = smoothed[fi, j]
                new_pts.append((float(x), float(y)) if np.isfinite(x) and np.isfinite(y) else None)
            out[fi][id_str] = new_pts
    return out, n_fix


def _read_xy(path: Path) -> np.ndarray:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) < 2:
            continue
        try:
            rows.append((float(parts[0]), float(parts[1])))
        except ValueError:
            rows.append((np.nan, np.nan))
    if not rows:
        return np.zeros((0, 2), np.float64)
    return np.asarray(rows, np.float64)


def _write_xy(path: Path, pts: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for x, y in pts:
            if not np.isfinite(x) or not np.isfinite(y):
                fh.write("nan nan\n")
            else:
                fh.write(f"{float(x):.4f} {float(y):.4f}\n")


def smooth_match_dir(match_dir: Path, out_dir: Path, gauss_sigma: float = GAUSS_SIGMA) -> dict:
    """读 ``id_XX/frameB_*_pred.txt``，按帧号时间轴平滑后写入 out_dir。"""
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
        arr = np.full((span, k, 2), np.nan, np.float64)
        present = []
        for fi, pts in frames.items():
            n = min(k, pts.shape[0])
            arr[fi - origin, :n] = pts[:n]
            present.append(fi)
        smoothed, n_fix, radius = smooth_animal(arr, gauss_sigma)
        total_fix += n_fix
        id_dir = out_dir / f"id_{oid:02d}"
        for fi in present:
            _write_xy(id_dir / f"frameB_{fi:06d}_id_{oid:02d}_pred.txt", smoothed[fi - origin])
        per_id[str(oid)] = {
            "frames": len(present),
            "keypoints": int(k),
            "body_radius_px": round(radius, 2),
            "spikes_replaced": int(n_fix),
        }
        print(f"id_{oid:02d}  frames={len(present)}  radius={radius:.1f}px  spikes={n_fix}", flush=True)

    meta = {
        "method": "hampel+centered_gaussian",
        "hampel_half_frames": HAMPEL_HALF,
        "hampel_nsig": HAMPEL_NSIG,
        "floor_frac_of_body_radius": FLOOR_FRAC,
        "gauss_sigma_frames": float(gauss_sigma),
        "source": str(match_dir),
        "spikes_replaced": int(total_fix),
        "ids": per_id,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "smooth_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out_dir}  spikes={total_fix}", flush=True)
    return meta


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="后处理平滑：Hampel 去跳点 + 居中高斯。不改原始预测。")
    ap.add_argument("--match-dir", required=True, type=Path,
                    help="推理输出目录，里面是 id_XX/frameB_*_pred.txt")
    ap.add_argument("--out", type=Path, default=None,
                    help="平滑结果目录，默认 <match-dir>_smooth")
    ap.add_argument("--sigma", type=float, default=GAUSS_SIGMA,
                    help="居中高斯的 σ，单位是帧，默认 2.5")
    args = ap.parse_args(argv)
    match_dir = args.match_dir.expanduser().resolve()
    out_dir = args.out.expanduser().resolve() if args.out else match_dir.parent / f"{match_dir.name}_smooth"
    if not match_dir.is_dir():
        ap.error(f"match dir not found: {match_dir}")
    smooth_match_dir(match_dir, out_dir, gauss_sigma=float(args.sigma))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
