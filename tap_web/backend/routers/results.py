"""结果浏览：产物统计、指标表、轨迹清单、预测预览、下载。

产物位置由 project_paths.load_project 解析：默认在 GUI 仓库
outputs/<dataset.name>/ 下；若项目通过 web.repo_root 绑定了其他工作仓库，
则读取那个仓库的产物。
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import sys
import re
import shutil
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse, Response

from ..project_paths import load_project
from ..tasks import finish as finish_task
from ..tasks import run_with_progress
from ..tasks import start as start_task

router = APIRouter()

PRED_RE = re.compile(r"^frameB_(\d+)_id_(\d+)_pred\.txt$")
# render_video.py 的进度行："[render] 1200/15000 frames, 42s"
_RENDER_PROGRESS_RE = re.compile(r"^\[render\]\s+(\d+)/(\d+)\s+frames")


def _parse_render_progress(line: str):
    m = _RENDER_PROGRESS_RE.match(line.strip())
    if not m:
        return None
    return int(m.group(1)), int(m.group(2)), "渲染视频帧"


_FRAME_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
# 帧文件名缓存：分割预览逐帧请求，每次重新 iterdir + 排序 1.5 万个名字很浪费。
# 目录 mtime 变化（增删帧）时自动失效。
_FRAME_NAMES_CACHE: Dict[tuple, List[str]] = {}
_FRAME_NAMES_LOCK = threading.Lock()
# 叠加渲染同时最多 4 路：每路要解码原帧 + 多个 mask（数十 MB），
# 多标签页/快速拖拽时不做限制会短时间堆起大量内存。
_RENDER_SEM = threading.BoundedSemaphore(4)


def _frame_sort_key(name: str):
    m = re.fullmatch(r"0*(\d+)", Path(name).stem)
    return (0, int(m.group(1)), name) if m else (1, 0, name)


def _sorted_frame_names(frames_dir: Path) -> List[str]:
    try:
        mtime = frames_dir.stat().st_mtime_ns
    except OSError:
        mtime = 0
    key = (str(frames_dir), mtime)
    with _FRAME_NAMES_LOCK:
        hit = _FRAME_NAMES_CACHE.get(key)
    if hit is not None:
        return hit
    names = sorted(
        (p.name for p in frames_dir.iterdir()
         if p.is_file() and p.suffix.lower() in _FRAME_EXTS),
        key=_frame_sort_key,
    )
    with _FRAME_NAMES_LOCK:
        if len(_FRAME_NAMES_CACHE) >= 8:
            _FRAME_NAMES_CACHE.clear()
        _FRAME_NAMES_CACHE[key] = names
    return names


def masks_version(d: Path) -> str:
    """分割产物目录的内容版本（ETag 用）。

    目录 mtime 在「新增 mask 文件」「correct 阶段整目录替换」时都会变，
    足以让预览图在产物更新后失效；不逐文件 stat，避免 7 万+ 文件的扫描开销。
    """
    try:
        return str(d.stat().st_mtime_ns)
    except OSError:
        return "0"


# 目录统计缓存：match/segmentation 动辄十几万文件，全量 stat 一遍要几秒。
# 用「目录树 mtime 签名」判断是否需要重算——新增文件一定改变所在目录的 mtime，
# 所以只 stat 两层子目录、不扫文件，签名本身就足够便宜。
_STATS_CACHE: Dict[tuple, Dict[str, Any]] = {}
_STATS_LOCK = threading.Lock()


def _dir_sig(d: Path, max_depth: int = 2, max_children: int = 64) -> str:
    """目录树的轻量签名：只 stat 到两层子目录，用于缓存失效判断。

    产物结构最多两层：segmentation/<video>/masks、match/<video>/id_XX、
    train/<version>/checkpoints——文件增删都会改变所在目录的 mtime，所以
    统计到这一层就够，再往下只会白白扫几万个文件。

    子目录特别多时（如 preparation/val_pairs 下有十几万个子目录）不再逐个
    stat，只记父目录 mtime + 子目录数量——新增/删除条目本身会改变父目录 mtime。
    """
    try:
        st = d.stat()
    except OSError:
        return "missing"
    parts = [str(st.st_mtime_ns)]
    stack = [(str(d), 0)]
    while stack:
        cur, depth = stack.pop()
        if depth >= max_depth:
            continue
        try:
            with os.scandir(cur) as it:
                dirs = [e for e in it if e.is_dir(follow_symlinks=False)]
        except OSError:
            continue
        if len(dirs) > max_children:
            parts.append(f"{cur}:fanout{len(dirs)}")
            continue
        for e in dirs:
            try:
                parts.append(f"{e.path}:{e.stat(follow_symlinks=False).st_mtime_ns}")
                stack.append((e.path, depth + 1))
            except OSError:
                continue
    return hashlib.md5("|".join(parts).encode("utf-8", "replace")).hexdigest()


def _dir_stats(d: Path) -> tuple[int, int]:
    """单遍 scandir 递归统计文件数与总字节数（比 pathlib rglob 少建大量 Path 对象）。"""
    if not d.is_dir():
        return 0, 0
    n = 0
    total = 0
    stack = [str(d)]
    while stack:
        cur = stack.pop()
        try:
            it = os.scandir(cur)
        except OSError:
            continue
        with it:
            for e in it:
                try:
                    if e.is_dir(follow_symlinks=False):
                        stack.append(e.path)
                    elif e.is_file(follow_symlinks=False):
                        n += 1
                        total += e.stat(follow_symlinks=False).st_size
                except OSError:
                    pass
    return n, total


def _cached_stats(d: Path) -> tuple[int, int]:
    """带缓存的 _dir_stats：产物没变（目录树 mtime 未变）时直接命中。"""
    key = ("stats", str(d))
    sig = _dir_sig(d)
    with _STATS_LOCK:
        hit = _STATS_CACHE.get(key)
    if hit is not None and hit["sig"] == sig:
        return hit["n"], hit["bytes"]
    n, total = _dir_stats(d)
    with _STATS_LOCK:
        _STATS_CACHE[key] = {"sig": sig, "n": n, "bytes": total}
    return n, total


def _n_files(d: Path, pattern: str = "*") -> int:
    """带缓存的 rglob 计数（pattern 只用于区分缓存键）。"""
    key = ("count", str(d), pattern)
    sig = _dir_sig(d)
    with _STATS_LOCK:
        hit = _STATS_CACHE.get(key)
    if hit is not None and hit["sig"] == sig:
        return hit["n"]
    n = sum(1 for f in d.rglob(pattern) if f.is_file()) if d.is_dir() else 0
    with _STATS_LOCK:
        _STATS_CACHE[key] = {"sig": sig, "n": n}
    return n


@router.get("/{project}/artifacts")
def list_artifacts(project: str):
    ref = load_project(project)
    stage_dirs = {
        "segment": ref.out / "segmentation",
        "prepare": ref.out / "preparation",
        "train": ref.log_dir,
        "infer": ref.match_dir,
        "eval": ref.metrics_dir,
    }
    result = {}
    for key, d in stage_dirs.items():
        n_files, n_bytes = _cached_stats(d)
        result[key] = {
            "path": str(d),
            "exists": d.is_dir(),
            "n_files": n_files,
            "size_mb": round(n_bytes / 1e6, 1),
        }
    return {"dataset_name": ref.name, "outputs_root": str(ref.out),
            "repo_root": str(ref.repo), "artifacts": result}


@router.get("/{project}/metrics")
def get_metrics(project: str):
    ref = load_project(project)
    metrics_dir = ref.metrics_dir
    if not metrics_dir.is_dir():
        return {"summary": None, "rows": [], "columns": [], "metrics_dir": str(metrics_dir),
                "message": "eval stage has not run yet"}

    summary = None
    for f in sorted(metrics_dir.rglob("summary.json")):
        try:
            summary = json.loads(f.read_text())
        except Exception:
            pass

    rows: List[Dict[str, Any]] = []
    columns: List[str] = []
    csv_file = next(iter(metrics_dir.rglob("per_video.csv")), None)
    if csv_file is not None:
        with open(csv_file, newline="", encoding="utf-8") as fh:
            r = csv.DictReader(fh)
            columns = r.fieldnames or []
            rows = list(r)

    return {"summary": summary, "rows": rows, "columns": columns,
            "metrics_dir": str(metrics_dir), "csv_file": str(csv_file) if csv_file else None}


@router.get("/{project}/trajectories")
def list_trajectories(project: str):
    """按测试视频汇总预测文件数量与 ID 列表。"""
    ref = load_project(project)
    ds = ref.raw.get("dataset") or {}
    # 与其它接口保持一致：新格式 videos，旧格式 train_videos / test_videos
    videos = ds.get("videos") or (ds.get("train_videos") or []) + (ds.get("test_videos") or [])
    result = []
    for v in videos:
        vname = v.get("name", "?")
        # 有平滑产物时展示平滑版；原始预测仍在 match/<video>
        vdir = ref.match_dir_for(vname)
        ids = sorted([d.name.replace("id_", "") for d in vdir.iterdir() if d.is_dir()]) \
            if vdir.is_dir() else []
        result.append({
            "video": vname,
            "exists": vdir.is_dir(),
            "ids": ids,
            "n_pred_files": _n_files(vdir, "*_pred.txt"),
            "dir": str(vdir),
            "smoothed": vdir != ref.match_dir / vname,
        })
    return {"match_dir": str(ref.match_dir), "videos": result}


@router.get("/{project}/pred_list")
def list_pred_files(project: str, video: str, id: str = ""):
    """列出某测试视频（可指定 ID）的逐帧预测帧号。

    长视频 5 个 ID × 15000 帧时，逐文件回一条 JSON 会有 7 万多条记录、几 MB，
    浏览器解析和建索引都很慢。这里按 ID 分组只回帧号数组；文件名由前端按
    frameB_<index:06d>_id_<id:02d>_pred.txt 拼出（与 run_match.py 的写出规则一致）。
    """
    ref = load_project(project)
    vdir = ref.match_dir_for(video)
    if not vdir.is_dir():
        return {"video": video, "id": id, "ids": [], "indices": []}

    id_dirs = [vdir / f"id_{id}"] if id else sorted(vdir.glob("id_*"))
    groups: List[Dict[str, Any]] = []
    all_idx = set()
    for d in id_dirs:
        if not d.is_dir():
            continue
        idx: List[int] = []
        try:
            with os.scandir(d) as it:
                for e in it:
                    if not e.is_file(follow_symlinks=False):
                        continue
                    m = PRED_RE.match(e.name)
                    if m:
                        idx.append(int(m.group(1)))
        except OSError:
            continue
        if not idx:
            continue
        idx.sort()
        dir_id = d.name[len("id_"):]
        try:
            id_str = str(int(dir_id))
        except ValueError:
            id_str = dir_id
        groups.append({"id": id_str, "dir_id": dir_id, "indices": idx})
        all_idx.update(idx)
    return {"video": video, "id": id, "ids": groups, "indices": sorted(all_idx)}


@router.get("/{project}/preview/{video}/{id}/{filename}")
def preview_pred(project: str, video: str, id: str, filename: str):
    ref = load_project(project)
    f = ref.match_dir_for(video) / f"id_{id}" / filename
    if not f.is_file():
        raise HTTPException(404, f"File not found: {f}")
    return FileResponse(f, media_type="text/plain")


_CYCLE_RE = re.compile(r"^frameB_(\d+)_id_(\d+)_cycle\.txt$")
# 预览与渲染共用同一套时间去抖参数
_CYCLE_MEDIAN = 3
_CYCLE_MIN_RUN = 10


def _read_cycle_values(path: Path) -> List[float]:
    vals: List[float] = []
    for line in path.read_text().splitlines():
        tok = line.strip().split()[0] if line.strip() else "nan"
        try:
            v = float(tok)
        except ValueError:
            v = float("nan")
        vals.append(v if math.isfinite(v) else float("nan"))
    return vals


def _median(values) -> float:
    xs = sorted(v for v in values if math.isfinite(v))
    n = len(xs)
    if not n:
        return float("nan")
    return xs[n // 2] if n % 2 else 0.5 * (xs[n // 2 - 1] + xs[n // 2])


# 预览端需要“整段长度”才能判定，所以按 ID 缓存整条中值序列；
# 以加载时刻对比被请求文件的 mtime 判断是否重算过。
_CYCLE_CACHE: Dict[str, tuple] = {}
_CYCLE_CACHE_LOCK = threading.Lock()


def _load_cycle_series(id_dir: Path):
    """读入一个 ID 的全部 cycle 值并做 _CYCLE_MEDIAN 帧中值。

    返回 (med, present, loaded_at)：med[f] 为第 f 帧各点中值，present 为
    实际存在 sidecar 的帧号集合。
    """
    raw: Dict[int, List[float]] = {}
    for p in id_dir.glob("frameB_*_cycle.txt"):
        m = _CYCLE_RE.match(p.name)
        if not m:
            continue
        raw[int(m.group(1))] = _read_cycle_values(p)
    if not raw:
        return None
    n = max(raw) + 1
    width = max(len(v) for v in raw.values())
    rows = [[float("nan")] * width for _ in range(n)]
    for fi, vals in raw.items():
        rows[fi][:len(vals)] = vals
    half = _CYCLE_MEDIAN // 2
    med: List[List[float]] = [[float("nan")] * width for _ in range(n)]
    for fi in range(n):
        lo = max(0, fi - half)
        hi = min(n, fi + half + 1)
        for c in range(width):
            med[fi][c] = _median(rows[k][c] for k in range(lo, hi))
    return med, set(raw), time.time()


@router.get("/{project}/preview_cycle/{video}/{id}/{filename}")
def preview_cycle(project: str, video: str, id: str, filename: str,
                  thr: Optional[float] = None):
    """循环一致性 sidecar（每行一个回投距离，nan 允许）。

    与渲染器保持一致的时间去抖：先做 _CYCLE_MEDIAN 帧中值，再按「连续段」
    判定——一段连续超阈值的长度 >= _CYCLE_MIN_RUN 时整段都算遮挡，更短的段
    丢弃。未判定为遮挡的点返回 nan，前端按可见处理。
    没有 cycle 产物时返回 404，前端据此退回「全部实心」。
    """
    ref = load_project(project)
    # cycle 现在跟平滑点一起写在 <video>_smooth；老数据仍在原始目录，逐个兜底
    f = ref.match_dir_for(video) / f"id_{id}" / filename
    if not f.is_file():
        f = ref.match_dir / video / f"id_{id}" / filename
    if not f.is_file():
        raise HTTPException(404, f"File not found: {f}")

    m = _CYCLE_RE.match(filename)
    if not m:
        return FileResponse(f, media_type="text/plain")
    if thr is None:
        infer_cfg = ref.raw.get("inference") or {}
        try:
            thr = float(infer_cfg.get("cycle_thr", 12))
        except (TypeError, ValueError):
            thr = 12.0

    fr = int(m.group(1))
    key = str(f.parent)
    with _CYCLE_CACHE_LOCK:
        cached = _CYCLE_CACHE.get(key)
    if cached is not None:
        med, present, loaded_at = cached
        try:
            stale = f.stat().st_mtime > loaded_at
        except OSError:
            stale = True
        if stale:
            cached = None
    if cached is None:
        with _CYCLE_CACHE_LOCK:
            cached = _CYCLE_CACHE.get(key)
            if cached is None or f.stat().st_mtime > cached[2]:
                loaded = _load_cycle_series(f.parent)
                if loaded is None:
                    return FileResponse(f, media_type="text/plain")
                if len(_CYCLE_CACHE) > 32:
                    _CYCLE_CACHE.clear()
                _CYCLE_CACHE[key] = loaded
                cached = loaded
    med, present, _ = cached
    if fr >= len(med):
        return FileResponse(f, media_type="text/plain")

    width = len(med[fr])
    out = []
    for c in range(width):
        v = med[fr][c]
        if not (math.isfinite(v) and v > thr):
            out.append(float("nan"))
            continue
        lo = fr
        while lo - 1 >= 0 and math.isfinite(med[lo - 1][c]) and med[lo - 1][c] > thr:
            lo -= 1
        hi = fr
        while hi + 1 < len(med) and math.isfinite(med[hi + 1][c]) and med[hi + 1][c] > thr:
            hi += 1
        out.append(v if (hi - lo + 1) >= _CYCLE_MIN_RUN else float("nan"))
    body = "\n".join("nan" if not math.isfinite(v) else f"{v:.6f}" for v in out) + "\n"
    return Response(body, media_type="text/plain")


@router.get("/{project}/download")
def download_file(project: str, path: str):
    ref = load_project(project)
    out = ref.out
    p = (out / path).resolve()
    if out.resolve() not in p.parents and p != out.resolve():
        raise HTTPException(400, "path escapes outside outputs/")
    if not p.is_file():
        raise HTTPException(404, f"File not found: {p}")
    return FileResponse(p, filename=p.name)


@router.get("/{project}/download_zip")
def download_stage_zip(project: str, stage: str):
    ref = load_project(project)
    out = ref.out
    dirs = {
        "segment": out / "segmentation",
        "prepare": out / "preparation",
        "train": ref.log_dir,
        "infer": ref.match_dir,
        "eval": ref.metrics_dir,
    }
    stage_dir = dirs.get(stage)
    if stage_dir is None:
        raise HTTPException(400, f"Unknown stage: {stage}")
    if not stage_dir.is_dir():
        raise HTTPException(404, f"Artifacts for stage {stage} not found: {stage_dir}")
    zip_path = out / f"{stage}.zip"
    shutil.make_archive(str(zip_path.with_suffix("")), "zip", root_dir=str(stage_dir))
    return FileResponse(zip_path, filename=zip_path.name)


# ── 轨迹视频渲染 ──

def _color_for(id_str: str) -> str:
    """给每个 ID 一个稳定的 24-bit 颜色（十六进制）。"""
    try:
        n = int(id_str)
    except ValueError:
        n = sum(ord(c) for c in id_str)
    # 从 24 色高饱和调色板里挑
    palette = [
        "#ff3366", "#ff9933", "#ffcc33", "#66cc33",
        "#33cccc", "#3399ff", "#9966ff", "#ff66cc",
        "#cc6633", "#33ff66", "#0066ff", "#ff0099",
    ]
    return palette[n % len(palette)]


@router.post("/{project}/render_video")
def render_trajectory_video(project: str, body: Dict[str, Any]):
    """把某测试视频所有 ID 的预测叠加到帧上，ffmpeg 合成为 mp4。

    body:
      video: str  — 测试视频名（frames 必须是逐帧 png 目录）
      ids: 可选 [str] — 指定 ID 列表，缺省全部
      fps: 可选 float  — 缺省从帧名数量估算，或 10
      thickness: 可选 int — 点半径+线宽，缺省 3
      trail: 可选 int — 轨迹保留多少帧历史，0 表示仅当前帧点
    返回 out_path 与 size_kb，FileResponse 由后续端点提供下载。
    """
    import os
    import subprocess

    ref = load_project(project)
    vname = body.get("video")
    if not vname:
        raise HTTPException(400, "video is required")
    video_cfg = None
    _ds = ref.raw.get("dataset") or {}
    for v in (_ds.get("videos") or (_ds.get("train_videos") or []) + (_ds.get("test_videos") or [])):
        if v.get("name") == vname:
            video_cfg = v; break
    if video_cfg is None:
        raise HTTPException(404, f"Test video not found: {vname}")

    frames_dir = Path(video_cfg.get("frames", ""))
    if not frames_dir.is_dir():
        raise HTTPException(404, f"Frames directory not found: {frames_dir}")
    frame_files = sorted(frames_dir.glob("*.png"))
    if not frame_files:
        raise HTTPException(404, f"No PNG files in frames directory: {frames_dir}")

    # 读预测文件（有平滑产物时用 <video>_smooth；cycle sidecar 也优先跟着它）
    match_dir = ref.match_dir_for(vname)
    if not match_dir.is_dir():
        raise HTTPException(404, f"Prediction directory not found: {match_dir} (run infer first)")
    all_ids = sorted([d.name.replace("id_", "") for d in match_dir.iterdir() if d.is_dir()])
    want_ids = body.get("ids") or all_ids
    # 只做一次廉价的「有没有点」检查（不解析 txt，解析在渲染子进程里做一遍就够）
    n_pred = sum(1 for id_str in want_ids for _ in (match_dir / f"id_{id_str}").glob("frameB_*_pred.txt"))
    if not n_pred:
        raise HTTPException(400, f"{vname} has no prediction points to draw ({len(frame_files)} frames, {len(want_ids)} IDs)")

    # 输出路径：outputs/<dataset>/rendered/<video>.mp4
    out_dir = ref.out / "rendered"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{vname}.mp4"

    thickness = int(body.get("thickness") or 3)
    trail = int(body.get("trail") or 0)
    fps = float(body.get("fps") or 10)
    # 遮挡空心：有 *_cycle.txt 时默认生效，阈值来自 inference.cycle_thr
    infer_cfg = ref.raw.get("inference") or {}
    try:
        cycle_thr = float(body.get("cycle_thr", infer_cfg.get("cycle_thr", 12)))
    except (TypeError, ValueError):
        cycle_thr = 12.0
    hollow = bool(body.get("hollow_occluded", True))
    hide_occluded = bool(body.get("hide_occluded", False))

    # 渲染逻辑在 backend/render_video.py（子进程）：线程池预读 + ffmpeg 直灌编码。
    # 帧数多（mouse 15000 帧 @2048x1536）时单线程 imread 就要 7 分钟，
    # 并行读 + 单遍 H.264 可压到几分钟。
    script_path = Path(__file__).resolve().parents[1] / "render_video.py"
    cmd = [
        ref.python() or sys.executable,
        str(script_path),
        "--frames-dir", str(frames_dir),
        "--match-dir", str(match_dir),
        # 平滑目录里有 cycle 就用它；老数据没有时退回原始目录
        "--cycle-dir", str(match_dir if any(match_dir.glob("id_*/*_cycle.txt")) else ref.match_dir / vname),
        "--out", str(out_path),
        "--ids", ",".join(want_ids),
        "--fps", str(fps),
        "--thickness", str(thickness),
        "--trail", str(trail),
        "--cycle-thr", str(cycle_thr),
    ]
    if hide_occluded:
        cmd.append("--hide-occluded")
    elif not hollow:
        cmd.append("--no-occlusion-hollow")
    # 每 ~1% 打一行进度，前端轮询显示进度条（15000 帧时约 100 行）
    cmd += ["--progress-every", str(max(1, len(frame_files) // 100))]

    task_key = f"{project}:render"
    start_task(task_key, f"Rendering {vname}", video=vname, total=len(frame_files))
    try:
        rc, raw = run_with_progress(
            cmd, task_key, timeout=1800.0,
            env={**os.environ, "PYTHONUNBUFFERED": "1"},
            parse=_parse_render_progress,
        )
    except subprocess.TimeoutExpired:
        finish_task(task_key, False, "timeout")
        raise HTTPException(504, "Rendering timed out (1800s)")

    if rc != 0 or not out_path.is_file():
        finish_task(task_key, False, raw[-300:])
        raise HTTPException(500, f"Rendering failed rc={rc}: {raw[-800:]}")

    finish_task(task_key, True)
    size_kb = out_path.stat().st_size // 1024
    return {
        "video": vname, "out_path": str(out_path),
        "size_kb": size_kb, "n_frames": len(frame_files),
        "fps": fps, "ids": want_ids, "trail": trail,
    }


@router.get("/{project}/rendered/{video}")
def download_rendered_video(project: str, video: str):
    ref = load_project(project)
    p = ref.out / "rendered" / f"{video}.mp4"
    if not p.is_file():
        raise HTTPException(404, f"Not found: {p}; POST /render_video first")
    return FileResponse(p, filename=p.name, media_type="video/mp4")


# ── 分割 mask 可视化 ──

def _mask_palette(n: int) -> List[tuple]:
    """BGR 调色板，与前端 ID_COLORS 一一对应（标注点与 mask 同色，便于标注）。"""
    palette = [
        (68, 68, 239), (246, 130, 59), (94, 197, 34), (8, 179, 234),
        (247, 85, 168), (22, 115, 249), (166, 184, 20), (153, 72, 236),
        (241, 102, 99), (22, 204, 132),
    ]
    return [palette[i % len(palette)] for i in range(n)]


@router.get("/{project}/seg_overlay/{video}/{filename}")
def segmentation_overlay(project: str, video: str, filename: str, request: Request,
                          role: str = "train", alpha: float = 0.5):
    """原尺寸叠加图，供标注/修正视图使用。

    ⚠ 必须与原帧同分辨率：前端按 `img.naturalWidth` 换算点击坐标，
    底图一旦缩小，存下的修正点就会被压缩到缩略图坐标系，SAM3 prompt 全部错位。
    需要小图请看 seg_thumb（只读预览专用）。
    """
    return _overlay(project, video, filename, request, role, alpha, 0)


@router.get("/{project}/seg_thumb/{video}/{filename}")
def segmentation_thumbnail(project: str, video: str, filename: str, request: Request,
                           role: str = "train", alpha: float = 0.5, w: int = 1280):
    """缩小版叠加图，**仅用于只读的分割预览弹窗**（拖动预览更轻）。

    ⚠ 禁止用于标注/修正视图，原因见 segmentation_overlay 的说明。
    """
    return _overlay(project, video, filename, request, role, alpha, max(int(w), 0))


def _overlay(project: str, video: str, filename: str, request: Request,
             role: str, alpha: float, max_width: int):
    """把某帧的所有 ID mask 叠加到原始帧上，返回彩色叠加图（PNG bytes）。

    max_width=0 保持原分辨率；>0 时先把原图与 mask 缩到该宽度再渲染。

    渲染在 Web 进程内完成（cv2 装在 eloftr_web 环境，逻辑见 overlay_render.py），
    不再为每次请求起子进程。

    缓存：用 masks 目录 mtime 作 ETag + `no-cache`（每次回源校验）。
    产物没变直接 304（省掉子进程渲染）；correct/segment 改了产物则自动换新图，
    不会再出现「任务跑完了预览还是旧图」。
    """
    from fastapi.responses import Response

    ref = load_project(project)

    # 找帧目录
    frames_dir: Path | None = None
    for v in (ref.raw.get("dataset") or {}).get("videos") or (ref.raw.get("dataset") or {}).get("train_videos", []) + (ref.raw.get("dataset") or {}).get("test_videos", []):
        if v.get("name") == video:
            frames_dir = Path(v.get("frames", ""))
            break
    if frames_dir is None or not frames_dir.is_dir():
        for rl in ("train", "test"):
            for v in (ref.raw.get("dataset") or {}).get(f"{rl}_videos", []) or []:
                if v.get("name") == video:
                    frames_dir = Path(v.get("frames", "")); break
            if frames_dir and frames_dir.is_dir(): break
    if frames_dir is None or not frames_dir.is_dir():
        raise HTTPException(404, f"Frames directory for {video} not found")

    frame_path = frames_dir / filename
    if not frame_path.is_file():
        raise HTTPException(404, f"Frame not found: {frame_path}")

    masks_dir = ref.out / "segmentation" / video / "masks"
    if not masks_dir.is_dir():
        raise HTTPException(404, f"Segmentation artifacts not found: {masks_dir} (run segment first)")
    # 尺寸参与缓存键：不缩时保持与原实现完全一致的 ETag（已缓存的 304 继续有效）
    _wtag = f"-w{max_width}" if max_width else ""
    etag = f'"{masks_version(masks_dir)}-{alpha}{_wtag}"'
    if request is not None and request.headers.get("if-none-match") == etag:
        return Response(status_code=304, headers={"ETag": etag, "Cache-Control": "no-cache"})
    # mask 文件名里的帧号是 SAM3 处理帧的【排序位置】（永远 0 起），跟帧文件
    # 叫 00000 还是 00001 无关。所以按排序位置配对，不能拿 stem int 直接比。
    # 同样这也顺手拒绝 filename 带 "../" 之类的越界写法（不在排序表里）。
    import re as _re
    _mask_re = _re.compile(r"^frame_(\d+)_id_(\d+)\.png$")
    # 帧名列表按目录 mtime 缓存：预览播放时每帧都会请求一次，
    # 不能每次都 iterdir + 排序 1.5 万个文件名（会产生大量临时对象）。
    sorted_names = _sorted_frame_names(frames_dir)
    try:
        frame_idx = sorted_names.index(Path(filename).name)
    except ValueError:
        raise HTTPException(400, f"Frame is not in the frames directory: {filename}")

    # 只查该帧对应的 mask 文件，不再每个请求都把整个 masks 目录
    # （万帧级视频是 7 万+ 文件）扫一遍并缓存到字典里。
    all_masks = []
    for pat in (f"frame_{frame_idx:06d}_id_*.png", f"frame_{frame_idx}_id_*.png"):
        for f in masks_dir.glob(pat):
            mm = _mask_re.match(f.name)
            if mm:
                all_masks.append((int(mm.group(2)), f))
        if all_masks:
            break
    all_masks.sort(key=lambda x: x[0])
    if not all_masks:
        raise HTTPException(404, f"No mask found for frame {filename} in {video} (mask idx {frame_idx})")

    # 进程内渲染：cv2 装在 eloftr_web 环境里，省掉每次请求起子进程 + import cv2
    # 的约 0.3s 固定开销（渲染逻辑见 tap_web/backend/overlay_render.py）。
    try:
        from ..overlay_render import render_overlay
    except ImportError as e:
        raise HTTPException(
            500, f"Preview rendering requires cv2; start the service in the eloftr_web environment ({e})")

    try:
        # 限流：渲染过程中解码的原帧/掩码都是数十 MB 级，并发过高会把内存顶上去
        with _RENDER_SEM:
            png = render_overlay(
                str(frame_path),
                [str(p) for _, p in all_masks],
                [str(i) for i, _ in all_masks],
                float(max(0.0, min(1.0, alpha))),
                max_width, video, filename,
            )
    except RuntimeError as e:
        raise HTTPException(500, f"Rendering failed: {e}")

    return Response(content=png, media_type="image/png",
                    headers={"Cache-Control": "no-cache", "ETag": etag})


@router.get("/{project}/seg_frames")
def list_seg_frames(project: str, video: str, role: str = "train"):
    """列出某个已分割视频可用的帧号与对应的帧文件名。"""
    ref = load_project(project)
    masks_dir = ref.out / "segmentation" / video / "masks"
    if not masks_dir.is_dir():
        raise HTTPException(404, f"Segmentation artifacts not found: {masks_dir}")
    import re as _re
    frame_re = _re.compile(r"^frame_(\d+)_id_\d+\.png$")
    frame_idx = set()
    for f in masks_dir.iterdir():
        m = frame_re.match(f.name)
        if m:
            frame_idx.add(int(m.group(1)))
    frame_idx = sorted(frame_idx)
    # 从原始帧目录恢复对应文件名。
    # ⚠ SAM3 永远按文件名排序依次处理帧，mask frame_idx 0 = 排序第 1 个帧文件、
    #   mask frame_idx 1 = 排序第 2 个……跟帧文件叫啥名（00000 还是 00001）完全无关。
    #   所以必须按【排序位置】配对，不能按 stem int 匹配。
    frames_dir: Path | None = None
    for v in (ref.raw.get("dataset") or {}).get("videos") or (ref.raw.get("dataset") or {}).get("train_videos", []) + (ref.raw.get("dataset") or {}).get("test_videos", []):
        if v.get("name") == video:
            frames_dir = Path(v.get("frames", ""))
            break
    exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
    frame_filenames = []
    if frames_dir and frames_dir.is_dir():
        sorted_frames = sorted(
            f.name for f in frames_dir.iterdir()
            if f.is_file() and f.suffix.lower() in exts
        )
        # mask frame_idx i 对应 sorted_frames[i]（如果 sorted_frames 够长）
        frame_filenames = [
            sorted_frames[i] if 0 <= i < len(sorted_frames) else None
            for i in frame_idx
        ]
    # 不截断：长视频帧数可达上万，前端的翻页/拖动条按 n_frames 走，
    # 截断会让 idx>=1000 的帧取不到文件名而无法预览。
    return {"video": video, "role": role, "n_frames": len(frame_idx),
            "frames": frame_idx, "frame_filenames": frame_filenames}
