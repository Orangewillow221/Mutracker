"""Results browsing: artifact statistics, metrics table, trajectory list, prediction preview, downloads.

Artifact locations are resolved by project_paths.load_project: by default under the
GUI repo's outputs/<dataset.name>/; if the project is bound to another working repo
via web.repo_root, artifacts are read from that repo.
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
# render_video.py's progress line: "[render] 1200/15000 frames, 42s"
_RENDER_PROGRESS_RE = re.compile(r"^\[render\]\s+(\d+)/(\d+)\s+frames")


def _parse_render_progress(line: str):
    m = _RENDER_PROGRESS_RE.match(line.strip())
    if not m:
        return None
    return int(m.group(1)), int(m.group(2)), "Rendering video frames"


_FRAME_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
# Frame filename cache: segmentation preview requests one frame at a time, and re-running
# iterdir + sorting 15k names on each request is wasteful.
# Automatically invalidated when the directory mtime changes (frames added/removed).
_FRAME_NAMES_CACHE: Dict[tuple, List[str]] = {}
_FRAME_NAMES_LOCK = threading.Lock()
# At most 4 concurrent overlay renders: each decodes the original frame + several masks
# (tens of MB), so limiting this avoids piling up memory with many tabs / fast dragging.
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
    """Content version of the segmentation artifact directory (used for the ETag).

    The directory mtime changes both when mask files are added and when the correct
    stage replaces the whole directory, which is enough for preview images to be
    invalidated after artifacts update; no per-file stat, avoiding the cost of scanning
    70k+ files.
    """
    try:
        return str(d.stat().st_mtime_ns)
    except OSError:
        return "0"


# Directory statistics cache: match/segmentation often hold 100k+ files, and a full stat
# pass takes seconds.
# A "directory tree mtime signature" decides whether to recompute -- adding a file always
# changes the mtime of its directory, so only two levels of subdirectories are stat'ed
# without scanning files, keeping the signature itself cheap.
_STATS_CACHE: Dict[tuple, Dict[str, Any]] = {}
_STATS_LOCK = threading.Lock()


def _dir_sig(d: Path, max_depth: int = 2, max_children: int = 64) -> str:
    """Lightweight signature of a directory tree: stat only two subdirectory levels, used for cache invalidation.

    The artifact structure is at most two levels deep: segmentation/<video>/masks,
    match/<video>/id_XX, train/<version>/checkpoints -- adding or removing files changes
    the mtime of the containing directory, so this level is enough; going deeper would
    only scan tens of thousands of files for nothing.

    When there are very many subdirectories (e.g. preparation/val_pairs with 100k+
    children) they are no longer stat'ed individually; only the parent mtime + child
    count is recorded -- adding/removing entries itself changes the parent's mtime.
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
    """Count files and total bytes recursively with a single scandir pass (creates far fewer Path objects than pathlib rglob)."""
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
    """Cached _dir_stats: hits directly when the artifacts are unchanged (directory tree mtime unchanged)."""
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
    """Cached rglob count (pattern is only used to distinguish cache keys)."""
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
    """Summarize prediction file counts and ID lists per test video."""
    ref = load_project(project)
    ds = ref.raw.get("dataset") or {}
    # Consistent with the other endpoints: new format videos, old format train_videos / test_videos
    videos = ds.get("videos") or (ds.get("train_videos") or []) + (ds.get("test_videos") or [])
    result = []
    for v in videos:
        vname = v.get("name", "?")
        # Show the smoothed version when smoothed output exists; raw predictions remain in match/<video>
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
    """List the per-frame prediction frame numbers of a test video (optionally for one ID).

    For a long video with 5 IDs x 15000 frames, returning one JSON record per file would
    mean 70k+ records and several MB, which is slow for the browser to parse and index.
    So only frame-number arrays are returned, grouped by ID; the frontend assembles the
    filenames as frameB_<index:06d>_id_<id:02d>_pred.txt (matching run_match.py's output rule).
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
# Preview and rendering share the same temporal despiking parameters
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


# The preview needs the whole-clip length to decide, so the entire median series is cached per ID;
# whether to recompute is decided by comparing the requested file's mtime against the load time.
_CYCLE_CACHE: Dict[str, tuple] = {}
_CYCLE_CACHE_LOCK = threading.Lock()


def _load_cycle_series(id_dir: Path):
    """Read all cycle values of one ID and apply a _CYCLE_MEDIAN-frame median.

    Returns (med, present, loaded_at): med[f] is the median of each point at frame f,
    and present is the set of frame numbers that actually have a sidecar.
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
    """Cycle consistency sidecar (one back-projection distance per line, nan allowed).

    Temporal despiking consistent with the renderer: first apply a _CYCLE_MEDIAN-frame
    median, then judge by "runs" -- a contiguous over-threshold run of length >=
    _CYCLE_MIN_RUN marks the whole run occluded, while shorter runs are dropped. Points
    not judged occluded return nan, which the frontend treats as visible.
    Returns 404 when there are no cycle artifacts, and the frontend then falls back to "all filled".
    """
    ref = load_project(project)
    # cycle values are now written alongside smoothed points in <video>_smooth; old data is still in the raw directory, fall back per file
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


# ── Trajectory video rendering ──


def _color_for(id_str: str) -> str:
    """Give each ID a stable 24-bit color (hex)."""
    try:
        n = int(id_str)
    except ValueError:
        n = sum(ord(c) for c in id_str)
    # Pick from a 24-color high-saturation palette
    palette = [
        "#ff3366", "#ff9933", "#ffcc33", "#66cc33",
        "#33cccc", "#3399ff", "#9966ff", "#ff66cc",
        "#cc6633", "#33ff66", "#0066ff", "#ff0099",
    ]
    return palette[n % len(palette)]


@router.post("/{project}/render_video")
def render_trajectory_video(project: str, body: Dict[str, Any]):
    """Overlay the predictions of all IDs of a test video onto the frames and synthesize an mp4 with ffmpeg.

    body:
      video: str  — test video name (frames must be a per-frame png directory)
      ids: optional [str] — explicit ID list, all IDs when absent
      fps: optional float  — defaults to an estimate from the frame count, or 10
      thickness: optional int — point radius + line width, default 3
      trail: optional int — how many frames of trajectory history to keep, 0 means current frame points only
    Returns out_path and size_kb; a later endpoint serves the FileResponse download.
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

    # Read prediction files (use <video>_smooth when smoothed output exists; cycle sidecar follows it preferentially)
    match_dir = ref.match_dir_for(vname)
    if not match_dir.is_dir():
        raise HTTPException(404, f"Prediction directory not found: {match_dir} (run infer first)")
    all_ids = sorted([d.name.replace("id_", "") for d in match_dir.iterdir() if d.is_dir()])
    want_ids = body.get("ids") or all_ids
    # Only one cheap "are there any points" check (do not parse the txt files; parsing once in the render subprocess is enough)
    n_pred = sum(1 for id_str in want_ids for _ in (match_dir / f"id_{id_str}").glob("frameB_*_pred.txt"))
    if not n_pred:
        raise HTTPException(400, f"{vname} has no prediction points to draw ({len(frame_files)} frames, {len(want_ids)} IDs)")

    # Output path: outputs/<dataset>/rendered/<video>.mp4
    out_dir = ref.out / "rendered"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{vname}.mp4"

    thickness = int(body.get("thickness") or 3)
    trail = int(body.get("trail") or 0)
    fps = float(body.get("fps") or 10)
    # Hollow occluded points: enabled by default when *_cycle.txt exists, the threshold comes from inference.cycle_thr
    infer_cfg = ref.raw.get("inference") or {}
    try:
        cycle_thr = float(body.get("cycle_thr", infer_cfg.get("cycle_thr", 12)))
    except (TypeError, ValueError):
        cycle_thr = 12.0
    hollow = bool(body.get("hollow_occluded", True))
    hide_occluded = bool(body.get("hide_occluded", False))

    # Rendering logic lives in backend/render_video.py (a subprocess): thread-pool prefetch + direct feed to ffmpeg encoding.
    # With many frames (mouse 15000 frames @2048x1536) single-threaded imread alone takes 7
    # minutes, while parallel reads + single-pass H.264 bring it down to a few minutes.
    script_path = Path(__file__).resolve().parents[1] / "render_video.py"
    cmd = [
        ref.python() or sys.executable,
        str(script_path),
        "--frames-dir", str(frames_dir),
        "--match-dir", str(match_dir),
        # Use the smoothing directory when it has cycle files; fall back to the raw directory for old data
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
    # Print one progress line every ~1% so the frontend poll shows a progress bar (~100 lines for 15000 frames)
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
    # The rendered mp4 is overwritten on every re-render under the same URL; forbid
    # browser caching so a new render always plays fresh even if the page is not reloaded
    return FileResponse(p, filename=p.name, media_type="video/mp4",
                        headers={"Cache-Control": "no-store"})


# ── Segmentation mask visualization ──

def _mask_palette(n: int) -> List[tuple]:
    """BGR palette, one-to-one with the frontend ID_COLORS (annotation points share the mask color, easing annotation)."""
    palette = [
        (68, 68, 239), (246, 130, 59), (94, 197, 34), (8, 179, 234),
        (247, 85, 168), (22, 115, 249), (166, 184, 20), (153, 72, 236),
        (241, 102, 99), (22, 204, 132),
    ]
    return [palette[i % len(palette)] for i in range(n)]


@router.get("/{project}/seg_overlay/{video}/{filename}")
def segmentation_overlay(project: str, video: str, filename: str, request: Request,
                          role: str = "train", alpha: float = 0.5):
    """Full-size overlay image, used by the annotation/correction views.

    WARNING: it must have the same resolution as the original frame -- the frontend maps
    click coordinates via `img.naturalWidth`, so once the base image is downscaled, saved
    correction points get squeezed into thumbnail coordinates and every SAM3 prompt is
    misaligned.
    Look at seg_thumb for a small image (read-only previews only).
    """
    return _overlay(project, video, filename, request, role, alpha, 0)


@router.get("/{project}/seg_thumb/{video}/{filename}")
def segmentation_thumbnail(project: str, video: str, filename: str, request: Request,
                           role: str = "train", alpha: float = 0.5, w: int = 1280):
    """Downscaled overlay image, **for read-only segmentation preview dialogs only** (lighter while dragging).

    WARNING: forbidden in the annotation/correction views, see the note in segmentation_overlay.
    """
    return _overlay(project, video, filename, request, role, alpha, max(int(w), 0))


def _overlay(project: str, video: str, filename: str, request: Request,
             role: str, alpha: float, max_width: int):
    """Blend all ID masks of one frame onto the original frame and return a color overlay (PNG bytes).

    max_width=0 keeps the original resolution; >0 first downscales the image and masks to
    that width, then renders.

    Rendering happens inside the web process (cv2 is installed in the mutracker_web
    environment; logic in overlay_render.py), so no subprocess is spawned per request.

    Caching: the masks directory mtime is used as the ETag plus `no-cache` (revalidate on
    every request).
    If artifacts are unchanged it returns 304 directly (skipping subprocess rendering);
    if correct/segment changed the artifacts, a fresh image is served automatically, so
    "the job finished but the preview is still the old image" no longer happens.
    """
    from fastapi.responses import Response

    ref = load_project(project)

    # Find the frames directory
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
    # The size participates in the cache key: when not downscaling, keep the ETag exactly
    # identical to the original implementation (previously cached 304s stay valid)
    _wtag = f"-w{max_width}" if max_width else ""
    etag = f'"{masks_version(masks_dir)}-{alpha}{_wtag}"'
    if request is not None and request.headers.get("if-none-match") == etag:
        return Response(status_code=304, headers={"ETag": etag, "Cache-Control": "no-cache"})
    # The frame number in mask filenames is the [sorted position] of the frame SAM3
    # processed (always 0-based) and has nothing to do with whether the frame file is
    # named 00000 or 00001. So match by sorted position, never by comparing stem ints.
    # This also conveniently rejects out-of-bounds filenames containing "../" (they are
    # not in the sorted list).
    import re as _re
    _mask_re = _re.compile(r"^frame_(\d+)_id_(\d+)\.png$")
    # The frame name list is cached by directory mtime: preview playback requests one frame
    # at a time, and iterdir + sorting 15k filenames on every request is not acceptable
    # (it would create a lot of temporary objects).
    sorted_names = _sorted_frame_names(frames_dir)
    try:
        frame_idx = sorted_names.index(Path(filename).name)
    except ValueError:
        raise HTTPException(400, f"Frame is not in the frames directory: {filename}")

    # Only look up the mask files for this frame instead of scanning and caching the whole
    # masks directory (70k+ files for a 10k-frame video) on every request.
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

    # In-process rendering: cv2 is installed in the mutracker_web environment, saving the
    # ~0.3s fixed cost of spawning a subprocess + import cv2 per request (rendering logic
    # in tap_web/backend/overlay_render.py).
    try:
        from ..overlay_render import render_overlay
    except ImportError as e:
        raise HTTPException(
            500, f"Preview rendering requires cv2; start the service in the mutracker_web environment ({e})")

    try:
        # Throttling: decoded original frames/masks are tens of MB each while rendering, and too much concurrency would push memory up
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
    """List the available frame numbers of a segmented video and the corresponding frame filenames."""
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
    # Recover the corresponding filenames from the raw frames directory.
    # WARNING: SAM3 always processes frames in filename sort order, so mask frame_idx 0 =
    #   the 1st frame file in sort order, mask frame_idx 1 = the 2nd ... completely
    #   independent of what the frame files are named (00000 or 00001).
    #   So pairing must use [sorted position], never stem int matching.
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
        # mask frame_idx i corresponds to sorted_frames[i] (if sorted_frames is long enough)
        frame_filenames = [
            sorted_frames[i] if 0 <= i < len(sorted_frames) else None
            for i in frame_idx
        ]
    # No truncation: a long video can have 10k+ frames and the frontend's paging/slider
    # follows n_frames; truncating would leave frames with idx>=1000 without filenames and
    # unable to preview.
    return {"video": video, "role": role, "n_frames": len(frame_idx),
            "frames": frame_idx, "frame_filenames": frame_filenames}
