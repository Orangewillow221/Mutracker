"""Trajectory video rendering subprocess script: overlay predicted points onto the
frame sequence and encode directly to H.264 mp4.

Running in a subprocess serves two purposes: it keeps the web service process free,
and the cv2/numpy used for rendering are only installed in the pipeline or
mutracker_web environment (the web service may not run on that interpreter).

Performance (measured on mouse 2048x1536 / 15000 frames):
- cv2.imread single-threaded 28 ms/frame (420 s); 8 threads 6.3 ms/frame (95 s)
- Writing mp4v first and transcoding with ffmpeg is two encoding passes
  (53 ms/frame); feeding BGR frames straight to libx264 is a single pass at about
  11 ms/frame, saving the whole intermediate step
So this uses "bounded thread-pool prefetch + direct feed to ffmpeg stdin", cutting a
whole video from a dozen-plus minutes down to a few minutes, and the output is
natively yuv420p + faststart, playable directly in browsers.
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

PRED_RE = re.compile(r"frameB_(\d+)_id_(\d+)_pred\.txt$")
CYCLE_RE = re.compile(r"frameB_(\d+)_id_(\d+)_cycle\.txt$")

# BGR, consistent with the frontend ID color scheme
PALETTE = [
    (255, 51, 102), (255, 153, 51), (255, 204, 51), (102, 204, 51),
    (51, 204, 204), (51, 153, 255), (153, 102, 255), (255, 102, 204),
    (204, 102, 51), (51, 255, 102), (0, 102, 255), (255, 0, 153),
]


def _ffmpeg_has_encoder(name: str) -> bool:
    """Whether the ffmpeg in this environment has a given encoder (a best-effort check; failures count as missing)."""
    try:
        out = subprocess.run(["ffmpeg", "-hide_banner", "-encoders"],
                             capture_output=True, text=True, timeout=15).stdout
    except Exception:
        return False
    for line in out.splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[1] == name:
            return True
    return False


def _video_codec_args() -> list:
    """Prefer libx264 (with preset); fall back to built-in mpeg4 when it is missing.

    Minimal ffmpeg builds do not compile x264, so the `-preset` AVOption does not
    exist and ffmpeg reports "Unrecognized option 'preset'" directly. Falling back to
    mpeg4 still guarantees an output video.
    """
    if _ffmpeg_has_encoder("libx264"):
        return ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20"]
    print("[render] libx264 not available; falling back to mpeg4", file=sys.stderr, flush=True)
    return ["-c:v", "mpeg4", "-q:v", "2"]


def _color(id_str: str) -> tuple:
    try:
        n = int(id_str)
    except ValueError:
        n = sum(ord(c) for c in id_str)
    return PALETTE[n % len(PALETTE)]


def _id_dir(match_dir: Path, id_str: str) -> Path:
    """The inference script creates directories as id_%02d, but the frontend may pass "1" or "01"."""
    try:
        padded = match_dir / f"id_{int(id_str):02d}"
        if padded.is_dir():
            return padded
    except ValueError:
        pass
    return match_dir / f"id_{id_str}"


def load_preds(match_dir: Path, ids: list[str], n_frames: int) -> dict:
    """frame_idx -> {id: [(x, y) | None, ...]}

    nan lines are kept as None placeholders so indices stay aligned with the line
    order of *_cycle.txt / *_mconf.txt.
    """
    per_frame: dict[int, dict[str, list]] = {}
    for id_str in ids:
        id_dir = _id_dir(match_dir, id_str)
        if not id_dir.is_dir():
            continue
        for f in id_dir.glob("frameB_*_pred.txt"):
            m = PRED_RE.match(f.name)
            if not m:
                continue
            fi = int(m.group(1))
            if fi >= n_frames:
                continue
            pts: list = []
            for line in f.read_text().splitlines():
                p = line.split()
                if len(p) < 2:
                    continue
                try:
                    x, y = float(p[0]), float(p[1])
                    # nan/inf lines must become None: otherwise int(x) later raises
                    # "cannot convert float NaN to integer", and it crashes even
                    # without cycle checks.
                    pts.append((x, y) if np.isfinite(x) and np.isfinite(y) else None)
                except ValueError:
                    pts.append(None)   # nan nan / not a number
            if any(pt is not None for pt in pts):
                per_frame.setdefault(fi, {})[id_str] = pts
    return per_frame


def load_cycles(match_dir: Path, ids: list[str], n_frames: int, thr: float,
                min_run: int = 10, median_w: int = 3) -> dict:
    """frame_idx -> {id: [bool, ...]}: True means the point is judged occluded.

    Per-frame cycle values jitter a lot, and thresholding directly makes hollow points
    flicker. So each point is first temporally median-filtered over median_w frames,
    then judged by "runs": when one contiguous over-threshold run is at least min_run
    long, the **whole run** is marked occluded (not just from the min_run-th frame
    onward); shorter runs are dropped.
    Temporal filtering is only used for the decision and never rewrites any sidecar.

    Returns an empty dict when there is no cycle sidecar, and the renderer then falls
    back to the old "all filled" behavior.
    """
    per_frame: dict[int, dict[str, list]] = {}
    for id_str in ids:
        id_dir = _id_dir(match_dir, id_str)
        if not id_dir.is_dir():
            continue
        raw: dict[int, list] = {}
        for f in id_dir.glob("frameB_*_cycle.txt"):
            m = CYCLE_RE.match(f.name)
            if not m:
                continue
            fi = int(m.group(1))
            if fi >= n_frames:
                continue
            vals = []
            for line in f.read_text().splitlines():
                tok = line.strip().split()[0] if line.strip() else "nan"
                try:
                    v = float(tok)
                    vals.append(v if np.isfinite(v) else np.nan)
                except ValueError:
                    vals.append(np.nan)   # nan = the point was already nan; treat as visible
            if vals:
                raw[fi] = vals
        if not raw:
            continue

        width = max(len(v) for v in raw.values())
        mat = np.full((n_frames, width), np.nan, dtype=np.float64)
        for fi, vals in raw.items():
            mat[fi, :len(vals)] = vals

        if median_w and median_w > 1:
            half = median_w // 2
            med = np.full_like(mat, np.nan)
            for fi in range(n_frames):
                seg = mat[max(0, fi - half):min(n_frames, fi + half + 1)]
                for c in range(width):
                    col = seg[:, c]
                    col = col[np.isfinite(col)]
                    if col.size:
                        med[fi, c] = np.median(col)
            mat = med

        occl = np.isfinite(mat) & (mat > thr)
        if min_run and min_run > 1:
            for c in range(width):
                col = occl[:, c]
                fi = 0
                while fi < n_frames:
                    if not col[fi]:
                        fi += 1
                        continue
                    start = fi
                    while fi + 1 < n_frames and col[fi + 1]:
                        fi += 1
                    if fi - start + 1 < min_run:
                        col[start:fi + 1] = False
                    fi += 1
                occl[:, c] = col

        for fi in raw:
            per_frame.setdefault(fi, {})[id_str] = occl[fi].tolist()
    return per_frame


def iter_frames(frame_files: list[Path], workers: int, prefetch: int = 24):
    """Bounded prefetch: decoding runs in parallel in a thread pool, the main thread
    consumes frames in order.

    Submitting all 15000 tasks at once would pile 140 GB of raw frames in memory, so
    the window is fixed at prefetch frames (9.4 MB/frame, about 220 MB upper bound).
    """
    with ThreadPoolExecutor(max_workers=workers) as ex:
        q: deque = deque()
        it = iter(frame_files)
        for _ in range(prefetch):
            f = next(it, None)
            if f is None:
                break
            q.append(ex.submit(cv2.imread, str(f)))
        while q:
            img = q.popleft().result()
            nf = next(it, None)
            if nf is not None:
                q.append(ex.submit(cv2.imread, str(nf)))
            yield img


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames-dir", required=True)
    ap.add_argument("--match-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ids", required=True, help="Comma-separated list of IDs")
    ap.add_argument("--fps", type=float, default=10.0)
    ap.add_argument("--thickness", type=int, default=3)
    ap.add_argument("--trail", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--progress-every", type=int, default=1000,
                    help="How many frames to render between progress lines (the web side passes 1%% of the total frame count)")
    ap.add_argument("--cycle-thr", type=float, default=12.0,
                    help="Mark a point as occluded when cycle distance > this value (832 px space)")
    ap.add_argument("--cycle-min-run", type=int, default=10,
                    help="Drop runs of over-threshold frames shorter than this; longer runs are marked entirely")
    ap.add_argument("--cycle-median", type=int, default=3,
                    help="Temporal median window (frames) applied to cycle values before thresholding; 1 disables")
    ap.add_argument("--cycle-dir", default=None,
                    help="Directory with *_cycle.txt sidecars; defaults to --match-dir "
                         "(smooth output dirs contain only predictions, so pass the raw dir)")
    ap.add_argument("--no-occlusion-hollow", action="store_true",
                    help="Ignore cycle sidecar and draw all points filled")
    ap.add_argument("--hide-occluded", action="store_true",
                    help="Do not draw points marked occluded by the cycle sidecar")
    a = ap.parse_args()

    t0 = time.time()
    frames_dir = Path(a.frames_dir)
    out_path = Path(a.out)
    match_dir = Path(a.match_dir)
    cycle_dir = Path(a.cycle_dir) if a.cycle_dir else match_dir
    ids = [s for s in a.ids.split(",") if s]
    frame_files = sorted(frames_dir.glob("*.png"))
    if not frame_files:
        print(f"ERROR: no PNG files in frames directory: {frames_dir}", file=sys.stderr)
        return 2

    preds = load_preds(match_dir, ids, len(frame_files))
    print(f"[render] parsed predictions: {sum(len(v) for v in preds.values())} frames with points, "
          f"{time.time() - t0:.1f}s", flush=True)
    if not preds:
        print("ERROR: no prediction points to draw", file=sys.stderr)
        return 3

    cycles = {} if a.no_occlusion_hollow else load_cycles(
        cycle_dir, ids, len(frame_files), float(a.cycle_thr),
        min_run=a.cycle_min_run, median_w=a.cycle_median)
    if cycles:
        n_occl = sum(sum(1 for g in v.values() for x in g if x) for v in cycles.values())
        print(f"[render] occlusion flags: {len(cycles)} frames have cycle sidecar, "
              f"{n_occl} points marked occluded "
              f"(threshold {a.cycle_thr:g}, median {a.cycle_median}, run {a.cycle_min_run})", flush=True)
    else:
        print("[render] no *_cycle.txt found; drawing all points filled", flush=True)

    first = cv2.imread(str(frame_files[0]))
    if first is None:
        print(f"ERROR: failed to read first frame: {frame_files[0]}", file=sys.stderr)
        return 4
    H, W = first.shape[:2]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    ff = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error",
         "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", str(a.fps), "-i", "-"]
        + _video_codec_args()
        + ["-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out_path)],
        stdin=subprocess.PIPE, stderr=subprocess.PIPE,
    )

    trails: dict[str, list] = {i: [] for i in ids}
    # The visualization point radius is slightly larger than the line width so it is
    # clearly visible in full-resolution video
    point_r = a.thickness + 6
    n = len(frame_files)
    blank = None
    try:
        for i, img in enumerate(iter_frames(frame_files, max(1, a.workers))):
            if img is None:
                # Fill a bad frame with a black frame so the output frame count stays
                # one-to-one with the frame sequence
                if blank is None or blank.shape[:2] != (H, W):
                    blank = np.zeros((H, W, 3), dtype="uint8")
                img = blank
            elif img.shape[:2] != (H, W):
                img = cv2.resize(img, (W, H))
            pts_this = preds.get(i, {})
            flags_this = cycles.get(i, {})
            for id_str in ids:
                col = _color(id_str)
                own_pts = pts_this.get(id_str, [])
                own_flags = flags_this.get(id_str, [])
                head = next((pt for pt in own_pts if pt is not None), None)
                if head is not None:
                    trails[id_str].append(head)
                    if a.trail > 0 and len(trails[id_str]) > a.trail:
                        trails[id_str] = trails[id_str][-a.trail:]
                if a.trail > 0 and len(trails[id_str]) >= 2:
                    for j in range(1, len(trails[id_str])):
                        p0 = (int(trails[id_str][j - 1][0]), int(trails[id_str][j - 1][1]))
                        p1 = (int(trails[id_str][j][0]), int(trails[id_str][j][1]))
                        cv2.line(img, p0, p1, col, max(1, a.thickness // 2), cv2.LINE_AA)
                # When a whole ID is marked in the current frame, it is almost certainly
                # a matching/smoothing failure rather than real occlusion; fall back to
                # hollow drawing so the entire individual does not vanish from the video.
                n_pts = len(own_pts)
                all_occluded = n_pts > 0 and all(
                    j < len(own_flags) and own_flags[j] for j in range(n_pts))
                for j, pt in enumerate(own_pts):
                    if pt is None:
                        continue
                    x, y = pt
                    c = (int(x), int(y))
                    occluded = bool(own_flags[j]) if j < len(own_flags) else False
                    if occluded and a.hide_occluded and not all_occluded:
                        continue
                    if occluded:
                        # Occluded: hollow point (draw only the ring, no fill)
                        cv2.circle(img, c, point_r, col, max(1, a.thickness - 1), cv2.LINE_AA)
                        cv2.circle(img, c, point_r, (255, 255, 255), 1, cv2.LINE_AA)
                    else:
                        cv2.circle(img, c, point_r, col, -1, cv2.LINE_AA)
                        cv2.circle(img, c, point_r, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(img, f"frame {i:05d} / {n - 1}", (10, 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
            ff.stdin.write(img.tobytes())
            every = max(1, a.progress_every)
            if (i + 1) % every == 0 or i + 1 == n:
                print(f"[render] {i + 1}/{n} frames, {time.time() - t0:.0f}s", flush=True)
    except BrokenPipeError:
        pass
    finally:
        try:
            ff.stdin.close()
        except Exception:
            pass
        err = ff.stderr.read().decode("utf-8", "replace")
        rc = ff.wait()

    if rc != 0 or not out_path.is_file():
        print(f"ERROR: ffmpeg rc={rc}: {err[-800:]}", file=sys.stderr)
        return 5

    print(f"[render] finished {n} frames -> {out_path} "
          f"({out_path.stat().st_size / 1e6:.1f} MB, {time.time() - t0:.1f}s)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
