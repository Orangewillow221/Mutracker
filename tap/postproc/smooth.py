"""推理之后的轨迹平滑（合作者给出的 despike + 自适应高斯，原样接入）。

算法与合作者脚本完全一致，不改原始预测，另写一份目录：

1. ``despike1``：前后各 5 帧取中位数，偏离超过 10 像素的点换成中位数。
2. ``gauss1``：零相位高斯，缺帧不参与（归一化卷积）。
3. ``adaptive``：慢速（<4 px/帧）用 σ=s_slow 的高斯；快速（>14 px/帧）
   保留去尖峰后的点；中间按速度线性混合，权重再用 σ=1 的高斯平滑。
4. ``smooth_all``：所有点用同一套规则，身体点（ki<8）σ=5.0，
   尾部点（ki>=8）σ=2.5。

注意：``max_dev`` / ``v0`` / ``v1`` 都是像素/（帧·像素）单位，输入必须
是原始图像坐标。

命令行::

    python -m tap.postproc.smooth --match-dir outputs/<name>/match/<video>

默认写到同级的 ``<video>_smooth``。
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

# 合作者脚本的默认参数（保持完全一致）
DESPIKE_HALF = 5
DESPIKE_MAX_DEV = 10.0
BODY_SLOW = 5.0
TAIL_SLOW = 2.5
TAIL_FROM = 8
V0 = 4.0
V1 = 14.0

PRED_RE = re.compile(r"frameB_(\d+)_id_(\d+)_pred\.txt$")


def despike1(x, half=DESPIKE_HALF, max_dev=DESPIKE_MAX_DEV):
    # 前后各 5 帧取中位数，偏离超过 10 像素的点换成中位数
    out = x.copy(); n = len(x)
    for t in np.flatnonzero(np.isfinite(x).all(-1)):
        w = x[max(0, t - half): min(n, t + half + 1)]
        w = w[np.isfinite(w).all(-1)]
        if len(w) < 4:
            continue
        med = np.median(w, axis=0)
        if float(np.linalg.norm(x[t] - med)) > max_dev:
            out[t] = med
    return out


def gauss1(x, s):
    # 零相位高斯，缺帧不参与
    if len(x) < 3:
        return np.array(x, dtype=np.float64, copy=True)
    r = max(1, int(np.ceil(3 * s)))
    # mode="same" 只在核不长于信号时保持长度；短序列（< 2r+1 帧）自动收窄
    r = min(r, (len(x) - 1) // 2)
    tt = np.arange(-r, r + 1)
    k = np.exp(-0.5 * (tt / s) ** 2)
    out = np.full_like(x, np.nan, dtype=np.float64)
    for d in range(x.shape[1]):
        v = x[:, d].astype(np.float64); g = np.isfinite(v)
        num = np.convolve(np.where(g, v, 0.0), k, mode="same")
        den = np.convolve(g.astype(np.float64), k, mode="same")
        ok = g & (den > 1e-6)
        out[ok, d] = num[ok] / den[ok]
    return out


def adaptive(x, s_slow, v0=V0, v1=V1):
    # 慢：去尖峰后再做 σ=s_slow 的高斯；快（> v1 像素/帧）：去尖峰后的点
    ds = despike1(x)
    sm = gauss1(ds, s_slow)
    spd = np.zeros(len(x))
    spd[1:] = np.linalg.norm(np.diff(gauss1(ds, 1.5), axis=0), axis=1)
    spd = np.nan_to_num(spd)
    w = np.clip((spd - v0) / (v1 - v0), 0.0, 1.0)
    w = np.nan_to_num(gauss1(w[:, None], 1.0)[:, 0])
    out = w[:, None] * ds + (1.0 - w[:, None]) * sm
    bad = ~np.isfinite(out).all(1)
    out[bad] = ds[bad]
    return out


def smooth_all(track, body_slow=BODY_SLOW, tail_slow=TAIL_SLOW, tail_from=TAIL_FROM):
    # track: [N 只, T 帧, K 点, 2]，所有点用同一套规则
    out = track.astype(np.float64).copy()
    for i in range(track.shape[0]):
        for ki in range(track.shape[2]):
            s = body_slow if ki < tail_from else tail_slow
            out[i, :, ki] = adaptive(track[i, :, ki].astype(np.float64), s)
    return out


def _count_spikes(points: np.ndarray) -> int:
    """统计被 despike1 替换掉的帧×点（用于 meta 展示）。points: (T, K, 2)。"""
    total = 0
    for ki in range(points.shape[1]):
        series = points[:, ki]
        ds = despike1(series)
        total += int(np.count_nonzero(~np.isclose(ds, series, equal_nan=True).all(-1)))
    return total


def smooth_predictions(preds: dict, ids: list[str], n_frames: int) -> tuple[dict, int]:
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
        smoothed = smooth_all(arr[None])[0]
        n_fix += _count_spikes(arr)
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


def smooth_match_dir(match_dir: Path, out_dir: Path) -> dict:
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
        if k == 0:
            continue
        arr = np.full((span, k, 2), np.nan, np.float64)
        present = []            # (frame, 该帧原始行数)：写出时不能补成 k 行
        for fi, pts in frames.items():
            n = min(k, pts.shape[0])
            arr[fi - origin, :n] = pts[:n]
            present.append((fi, n))

        smoothed = smooth_all(arr[None])[0]
        n_fix = _count_spikes(arr)
        total_fix += n_fix

        id_out = out_dir / f"id_{oid:02d}"
        for fi, n in present:
            _write_xy(id_out / f"frameB_{fi:06d}_id_{oid:02d}_pred.txt",
                      smoothed[fi - origin, :n])
        per_id[str(oid)] = {
            "frames": len(present),
            "keypoints": int(k),
            "spikes_replaced": int(n_fix),
        }

    meta = {
        "method": "despike+gauss_adaptive",
        "despike_half_frames": DESPIKE_HALF,
        "despike_max_dev_px": DESPIKE_MAX_DEV,
        "body_slow_sigma": BODY_SLOW,
        "tail_slow_sigma": TAIL_SLOW,
        "tail_from_keypoint": TAIL_FROM,
        "speed_v0": V0,
        "speed_v1": V1,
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
    ap = argparse.ArgumentParser(description="后处理平滑：despike + 自适应高斯。不改原始预测。")
    ap.add_argument("--match-dir", required=True, type=Path,
                    help="推理输出目录，里面是 id_XX/frameB_*_pred.txt")
    ap.add_argument("--out", type=Path, default=None,
                    help="平滑结果目录，默认 <match-dir>_smooth")
    args = ap.parse_args(argv)
    match_dir = args.match_dir.expanduser().resolve()
    out_dir = args.out.expanduser().resolve() if args.out else match_dir.parent / f"{match_dir.name}_smooth"
    if not match_dir.is_dir():
        ap.error(f"match dir not found: {match_dir}")
    smooth_match_dir(match_dir, out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
