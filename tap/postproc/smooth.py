"""Post-inference trajectory smoothing (the collaborator's despike + adaptive Gaussian, integrated as-is).

The algorithm is identical to the collaborator's script; the original predictions are not modified, a separate directory is written:

1. ``despike1``: take the median over 5 frames before and after; points deviating by more than 10 pixels are replaced by the median.
2. ``gauss1``: zero-phase Gaussian; missing frames do not participate (normalized convolution).
3. ``adaptive``: slow (<4 px/frame) uses a Gaussian with σ=s_slow; fast (>14 px/frame)
   keeps the despiked points; in between it blends linearly by speed, and the weights are smoothed again with a σ=1 Gaussian.
4. ``smooth_all``: all points follow the same rules, body points (ki<8) σ=5.0,
   tail points (ki>=8) σ=2.5.

Note: ``max_dev`` / ``v0`` / ``v1`` are in pixels / (frame·pixels) units, and the input must
be in original image coordinates.

Command line::

    python -m tap.postproc.smooth --match-dir outputs/<name>/match/<video>

Writes to ``<video>_smooth`` next to it by default.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

# The collaborator script's default parameters (kept exactly identical)
DESPIKE_HALF = 5
DESPIKE_MAX_DEV = 10.0
BODY_SLOW = 5.0
TAIL_SLOW = 2.5
TAIL_FROM = 8
V0 = 4.0
V1 = 14.0

PRED_RE = re.compile(r"frameB_(\d+)_id_(\d+)_pred\.txt$")


def _linear_pad(x, r):
    """Linearly extrapolate r rows at both ends using the slope of the nearest finite samples, for the boundary windows.

    The original implementation uses a one-sided window at both ends (equivalent to a lagging average): a Gaussian/median
    estimate at the end of the series lags by about ``sigma x speed`` pixels (50 px measured at the end of 3_part01), pulling
    a fast-moving tail tip back toward the body and making the whole cycle-consistency segment be misjudged as occluded.
    With extrapolated padding the two ends no longer lag, and the middle section matches the original implementation exactly (bit for bit).
    """
    x = np.asarray(x, dtype=np.float64)
    n, d = x.shape
    if r <= 0 or n < 2:
        return x.copy()
    pad = np.full((r + n + r, d), np.nan)
    pad[r:r + n] = x
    idx = np.flatnonzero(np.isfinite(x).all(axis=1))
    if len(idx) >= 2:
        k = min(5, len(idx))
        i0 = idx[0]
        slope = (x[idx[k - 1]] - x[i0]) / (idx[k - 1] - i0)
        for t in range(i0 - r, i0):
            pad[r + t] = x[i0] + slope * (t - i0)
        j1 = idx[-1]
        slope = (x[j1] - x[idx[-k]]) / (j1 - idx[-k])
        for t in range(n, n + r):
            pad[r + t] = x[j1] + slope * (t - j1)
    elif len(idx) == 1:
        pad[:r + idx[0]] = x[idx[0]]
        pad[r + idx[0]:] = x[idx[0]]
    return pad


def despike1(x, half=DESPIKE_HALF, max_dev=DESPIKE_MAX_DEV):
    # Take the median over 5 frames before and after; points deviating by more than 10 pixels are replaced by the median
    out = x.copy(); n = len(x)
    pad = _linear_pad(x, half)
    for t in np.flatnonzero(np.isfinite(x).all(-1)):
        w = pad[t: t + 2 * half + 1]
        w = w[np.isfinite(w).all(-1)]
        if len(w) < 4:
            continue
        med = np.median(w, axis=0)
        if float(np.linalg.norm(x[t] - med)) > max_dev:
            out[t] = med
    return out


def gauss1(x, s):
    # Zero-phase Gaussian; missing frames do not participate
    if len(x) < 3:
        return np.array(x, dtype=np.float64, copy=True)
    r = max(1, int(np.ceil(3 * s)))
    # mode="same" only preserves length when the kernel is no longer than the signal; short series (< 2r+1 frames) narrow automatically
    r = min(r, (len(x) - 1) // 2)
    pad = _linear_pad(x, r)
    tt = np.arange(-r, r + 1)
    k = np.exp(-0.5 * (tt / s) ** 2)
    out = np.full(pad.shape, np.nan, dtype=np.float64)
    for d in range(pad.shape[1]):
        v = pad[:, d].astype(np.float64); g = np.isfinite(v)
        num = np.convolve(np.where(g, v, 0.0), k, mode="same")
        den = np.convolve(g.astype(np.float64), k, mode="same")
        ok = g & (den > 1e-6)
        out[ok, d] = num[ok] / den[ok]
    return out[r: r + len(x)]


def adaptive(x, s_slow, v0=V0, v1=V1):
    # Slow: despike then a Gaussian with σ=s_slow; fast (> v1 pixels/frame): the despiked points
    ds = despike1(x)
    sm = gauss1(ds, s_slow)
    spd = np.zeros(len(x))
    spd[1:] = np.linalg.norm(np.diff(gauss1(ds, 1.5), axis=0), axis=1)
    spd = np.nan_to_num(spd)
    w = np.clip((spd - v0) / (v1 - v0), 0.0, 1.0)
    # After boundary linear extrapolation the weighted values may slightly exceed [0,1]; clamp again to keep blend weights in range
    w = np.clip(np.nan_to_num(gauss1(w[:, None], 1.0)[:, 0]), 0.0, 1.0)
    out = w[:, None] * ds + (1.0 - w[:, None]) * sm
    bad = ~np.isfinite(out).all(1)
    out[bad] = ds[bad]
    return out


def smooth_all(track, body_slow=BODY_SLOW, tail_slow=TAIL_SLOW, tail_from=TAIL_FROM):
    # track: [N animals, T frames, K points, 2], all points follow the same rules
    out = track.astype(np.float64).copy()
    for i in range(track.shape[0]):
        for ki in range(track.shape[2]):
            s = body_slow if ki < tail_from else tail_slow
            out[i, :, ki] = adaptive(track[i, :, ki].astype(np.float64), s)
    return out


def _count_spikes(points: np.ndarray) -> int:
    """Count the frame x point entries replaced by despike1 (for meta display). points: (T, K, 2)."""
    total = 0
    for ki in range(points.shape[1]):
        series = points[:, ki]
        ds = despike1(series)
        total += int(np.count_nonzero(~np.isclose(ds, series, equal_nan=True).all(-1)))
    return total


def smooth_predictions(preds: dict, ids: list[str], n_frames: int) -> tuple[dict, int]:
    """Smooth the predictions read by the renderer. The structure is unchanged; missing measurements are still None."""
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
    """Read ``id_XX/frameB_*_pred.txt``, smooth along the frame-number time axis, and write into out_dir."""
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
        present = []            # (frame, original row count of that frame): must not be padded to k rows when writing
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
    ap = argparse.ArgumentParser(description="Post-process smoothing: despike + adaptive Gaussian. Original predictions are not modified.")
    ap.add_argument("--match-dir", required=True, type=Path,
                    help="inference output directory containing id_XX/frameB_*_pred.txt")
    ap.add_argument("--out", type=Path, default=None,
                    help="smoothed output directory, defaults to <match-dir>_smooth")
    args = ap.parse_args(argv)
    match_dir = args.match_dir.expanduser().resolve()
    out_dir = args.out.expanduser().resolve() if args.out else match_dir.parent / f"{match_dir.name}_smooth"
    if not match_dir.is_dir():
        ap.error(f"match dir not found: {match_dir}")
    smooth_match_dir(match_dir, out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
