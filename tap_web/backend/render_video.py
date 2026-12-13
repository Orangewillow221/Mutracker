"""轨迹视频渲染子进程脚本：把预测点叠加到帧序列，直接编码成 H.264 mp4。

放到子进程里跑有两个原因：避免占用 Web 服务进程，且渲染用到的 cv2/numpy
只装在流水线或 eloftr_web 环境里（Web 服务可能不是那个解释器）。

性能（mouse 2048x1536 / 15000 帧实测）：
- cv2.imread 单线程 28 ms/帧（420 s）；8 线程 6.3 ms/帧（95 s）
- 先写 mp4v 再由 ffmpeg 转码是两遍编码（53 ms/帧）；直接把 BGR 帧喂给
  libx264 单遍约 11 ms/帧，省掉整次中转
所以这里用「线程池有界预读 + ffmpeg stdin 直灌」，整段视频从十几分钟
降到几分钟，且输出天然是 yuv420p + faststart，浏览器可直接播放。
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

# BGR，与前端 ID 配色一致
PALETTE = [
    (255, 51, 102), (255, 153, 51), (255, 204, 51), (102, 204, 51),
    (51, 204, 204), (51, 153, 255), (153, 102, 255), (255, 102, 204),
    (204, 102, 51), (51, 255, 102), (0, 102, 255), (255, 0, 153),
]


def _ffmpeg_has_encoder(name: str) -> bool:
    """当前环境里的 ffmpeg 是否带某个编码器（够用即可，失败按缺失处理）。"""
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
    """优先 libx264（带 preset）；缺失时退回内建 mpeg4。

    精简版 ffmpeg 没有编译 x264，`-preset` 这个 AVOption 就不存在，
    会直接报 "Unrecognized option 'preset'"。退回 mpeg4 可保证仍能出片。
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
    """推理脚本按 id_%02d 建目录，前端可能传 "1" 也可能传 "01"。"""
    try:
        padded = match_dir / f"id_{int(id_str):02d}"
        if padded.is_dir():
            return padded
    except ValueError:
        pass
    return match_dir / f"id_{id_str}"


def load_preds(match_dir: Path, ids: list[str], n_frames: int) -> dict:
    """frame_idx -> {id: [(x, y) | None, ...]}

    nan 行保留为 None 占位，保证下标与 *_cycle.txt / *_mconf.txt 的行序一致。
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
                    # nan/inf 行必须转成 None：否则后续 int(x) 会抛
                    # "cannot convert float NaN to integer"，没有 cycle 检查时也会崩。
                    pts.append((x, y) if np.isfinite(x) and np.isfinite(y) else None)
                except ValueError:
                    pts.append(None)   # nan nan / 非数字
            if any(pt is not None for pt in pts):
                per_frame.setdefault(fi, {})[id_str] = pts
    return per_frame


def load_cycles(match_dir: Path, ids: list[str], n_frames: int, thr: float,
                min_run: int = 10, median_w: int = 3) -> dict:
    """frame_idx -> {id: [bool, ...]}：True 表示该点被判为遮挡。

    逐帧 cycle 抖动很大，直接阈值会让空心点闪。这里先对每个点在时间上做
    median_w 帧中值，再按「连续段」判定：一段连续超阈值的长度 >= min_run
    时，**整段**都标遮挡（不是只标第 min_run 帧之后）；更短的段丢弃。
    时间滤波只用于判定，不改写任何 sidecar。

    没有 cycle sidecar 时返回空 dict，渲染器就退回「全部实心」的老行为。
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
                    vals.append(np.nan)   # nan = 该点本来就是 nan，按可见处理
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
    """有界预读：解码在线程池里并行，主线程按顺序消费。

    线程池满额提交 15000 个任务会把 140 GB 原始帧堆在内存里，所以窗口固定
    为 prefetch 帧（9.4 MB/帧，约 220 MB 上限）。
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
                    help="每渲染多少帧打一行进度（Web 端按总帧数的 1%% 传入）")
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
    # 可视化点半径比线宽略大，便于在原始分辨率视频里看清
    point_r = a.thickness + 6
    n = len(frame_files)
    blank = None
    try:
        for i, img in enumerate(iter_frames(frame_files, max(1, a.workers))):
            if img is None:
                # 坏帧补黑帧，保证输出帧数与帧序列一一对应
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
                # 整只 ID 在当前帧被全部标记时，几乎必然是匹配/平滑失败而非真遮挡；
                # 这种情况退回空心绘制，避免整个个体从画面里消失。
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
                        # 遮挡：空心点（只画环，不填充）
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
