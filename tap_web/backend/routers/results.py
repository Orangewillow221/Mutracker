"""结果浏览：产物统计、指标表、轨迹清单、预测预览、下载。

产物位置由 project_paths.load_project 解析：默认在 GUI 仓库
outputs/<dataset.name>/ 下；若项目通过 web.repo_root 绑定了其他工作仓库，
则读取那个仓库的产物。
"""
from __future__ import annotations

import csv
import json
import sys
import re
import shutil
from pathlib import Path
from typing import Any, Dict, List

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse, Response

from ..project_paths import load_project

router = APIRouter()

PRED_RE = re.compile(r"^frameB_(\d+)_id_(\d+)_pred\.txt$")


def masks_version(d: Path) -> str:
    """分割产物目录的内容版本（ETag 用）。

    目录 mtime 在「新增 mask 文件」「correct 阶段整目录替换」时都会变，
    足以让预览图在产物更新后失效；不逐文件 stat，避免 7 万+ 文件的扫描开销。
    """
    try:
        return str(d.stat().st_mtime_ns)
    except OSError:
        return "0"


def _n_files(d: Path, pattern: str = "*") -> int:
    if not d.is_dir():
        return 0
    return sum(1 for _ in d.rglob(pattern) if _.is_file())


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
        result[key] = {
            "path": str(d),
            "exists": d.is_dir(),
            "n_files": _n_files(d),
            "size_mb": round(sum(f.stat().st_size for f in d.rglob("*") if f.is_file()) / 1e6, 1)
            if d.is_dir() else 0,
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
        vdir = ref.match_dir / vname
        ids = sorted([d.name.replace("id_", "") for d in vdir.iterdir() if d.is_dir()]) \
            if vdir.is_dir() else []
        result.append({
            "video": vname,
            "exists": vdir.is_dir(),
            "ids": ids,
            "n_pred_files": _n_files(vdir, "*_pred.txt"),
            "dir": str(vdir),
        })
    return {"match_dir": str(ref.match_dir), "videos": result}


@router.get("/{project}/pred_list")
def list_pred_files(project: str, video: str, id: str = ""):
    """列出某测试视频（可指定 ID）的逐帧预测文件。

    返回的 index 是推理时使用的帧号（frameB_<index>_id_<id>_pred.txt）。
    """
    ref = load_project(project)
    vdir = ref.match_dir / video
    if not vdir.is_dir():
        return {"video": video, "id": id, "frames": []}

    id_dirs = [vdir / f"id_{id}"] if id else sorted(vdir.glob("id_*"))
    frames = []
    for d in id_dirs:
        if not d.is_dir():
            continue
        for f in d.glob("frameB_*_pred.txt"):
            m = PRED_RE.match(f.name)
            if not m:
                continue
            frames.append({
                "index": int(m.group(1)),
                "id": str(int(m.group(2))),
                "file": f.name,
                "dir_id": d.name.replace("id_", ""),
            })
    frames.sort(key=lambda x: (x["id"], x["index"]))
    return {"video": video, "id": id, "frames": frames}


@router.get("/{project}/preview/{video}/{id}/{filename}")
def preview_pred(project: str, video: str, id: str, filename: str):
    ref = load_project(project)
    f = ref.match_dir / video / f"id_{id}" / filename
    if not f.is_file():
        raise HTTPException(404, f"File not found: {f}")
    return FileResponse(f, media_type="text/plain")


@router.get("/{project}/preview_cycle/{video}/{id}/{filename}")
def preview_cycle(project: str, video: str, id: str, filename: str):
    """循环一致性 sidecar（每行一个回投距离，nan 允许）。

    没有 cycle 产物时返回 404，前端据此退回「全部实心」。
    """
    ref = load_project(project)
    f = ref.match_dir / video / f"id_{id}" / filename
    if not f.is_file():
        raise HTTPException(404, f"File not found: {f}")
    return FileResponse(f, media_type="text/plain")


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

    # 读预测文件
    match_dir = ref.match_dir / vname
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
        cycle_thr = float(body.get("cycle_thr", infer_cfg.get("cycle_thr", 8)))
    except (TypeError, ValueError):
        cycle_thr = 8.0
    hollow = bool(body.get("hollow_occluded", True))

    # 渲染逻辑在 backend/render_video.py（子进程）：线程池预读 + ffmpeg 直灌编码。
    # 帧数多（mouse 15000 帧 @2048x1536）时单线程 imread 就要 7 分钟，
    # 并行读 + 单遍 H.264 可压到几分钟。
    script_path = Path(__file__).resolve().parents[1] / "render_video.py"
    cmd = [
        ref.python() or sys.executable,
        str(script_path),
        "--frames-dir", str(frames_dir),
        "--match-dir", str(match_dir),
        "--out", str(out_path),
        "--ids", ",".join(want_ids),
        "--fps", str(fps),
        "--thickness", str(thickness),
        "--trail", str(trail),
        "--cycle-thr", str(cycle_thr),
    ]
    if not hollow:
        cmd.append("--no-occlusion-hollow")
    try:
        proc = subprocess.run(
            cmd, capture_output=True, text=True, timeout=1800,
            env={**os.environ, "PYTHONUNBUFFERED": "1"},
        )
    except subprocess.TimeoutExpired:
        raise HTTPException(504, "Rendering timed out (1800s)")

    if proc.returncode != 0 or not out_path.is_file():
        raise HTTPException(500, f"Rendering failed rc={proc.returncode}: {proc.stderr[-800:]}")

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
    # 用正则精确匹配帧号（先把 filename 里的帧号转 int，再和 mask 里的帧号 int 比较，避免位数差异的子串误匹配）
    # ⚠ 帧文件命名不一定从 0 开始（很多视频是 00001.png ~ 01060.png），
    #   但 SAM3 内部帧索引永远从 0 起——mask 文件名 frame_00000_id_*.png 一定对应
    #   帧文件排序位置的第一个（而不管它叫 00000 还是 00001）。
    #   所以：若 stem int 匹配不到任何 mask，再尝试 stem int - 1。
    import re as _re
    _frame_re = _re.compile(r"^(\d+)")
    _mask_re = _re.compile(r"^frame_(\d+)_id_(\d+)\.png$")
    m_frame = _frame_re.match(Path(filename).stem)
    if not m_frame:
        raise HTTPException(400, f"Could not extract a frame index from {filename}")
    frame_idx = int(m_frame.group(1))
    # 预扫一遍 mask 文件名，拿所有存在的 mask frame_idx（也顺手找 mask 文件）
    mask_by_idx: Dict[int, list] = {}
    for f in masks_dir.iterdir():
        mm = _mask_re.match(f.name)
        if mm:
            mask_by_idx.setdefault(int(mm.group(1)), []).append((int(mm.group(2)), f))
    for k in mask_by_idx:
        mask_by_idx[k].sort(key=lambda x: x[0])
    # 优先用 stem int；没有则 fallback stem int - 1（帧文件 1-based vs SAM3 0-based）
    candidate_indices = [frame_idx]
    if frame_idx - 1 >= 0:
        candidate_indices.append(frame_idx - 1)
    all_masks = None
    for ci in candidate_indices:
        if ci in mask_by_idx:
            all_masks = mask_by_idx[ci]
            frame_idx = ci  # 规范化：后续渲染用正确的 mask idx
            break
    if all_masks is None:
        raise HTTPException(404, f"No mask found for frame {filename} in {video} (tried idx {candidate_indices})")

    # 进程内渲染：cv2 装在 eloftr_web 环境里，省掉每次请求起子进程 + import cv2
    # 的约 0.3s 固定开销（渲染逻辑见 tap_web/backend/overlay_render.py）。
    try:
        from ..overlay_render import render_overlay
    except ImportError as e:
        raise HTTPException(
            500, f"Preview rendering requires cv2; start the service in the eloftr_web environment ({e})")

    try:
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
