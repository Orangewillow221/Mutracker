"""项目管理路由：CRUD + 视频导入 + project.yaml 读写。"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path

import yaml
from fastapi import APIRouter, HTTPException

from ..configs import Workspace, write_default_project_yaml

router = APIRouter()


def _probe_duration(src: Path) -> float:
    """视频时长（秒）；拿不到返回 0。"""
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "csv=p=0", str(src)],
            capture_output=True, text=True, timeout=60,
        )
        return float((out.stdout or "0").strip() or 0)
    except Exception:
        return 0.0


def _default_extract_workers() -> int:
    return max(1, min(8, (os.cpu_count() or 4) // 2))


def _extract_frames(src: Path, frames_dir: Path, fps, workers: int, timeout: int) -> None:
    """把视频抽帧成 frames_dir/%05d.png。

    PNG 编码是 CPU 瓶颈，长视频按时间切成 N 段并行编码（实测 2048x1536 上约 5x），
    各段写入临时目录后按段序重排成连续编号，保证帧序与视频一致。
    """
    vf = ["-vf", f"fps={fps}"] if fps else []
    n = int(workers or 0) or _default_extract_workers()
    dur = _probe_duration(src)

    if n <= 1 or dur <= 5:
        cmd = ["ffmpeg", "-y", "-threads", "0", "-i", str(src)] + vf + [str(frames_dir / "%05d.png")]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        if proc.returncode != 0:
            raise HTTPException(500, f"ffmpeg failed: {proc.stderr[-500:]}")
        return

    part_root = frames_dir.parent / f".parts_{frames_dir.name}"
    shutil.rmtree(part_root, ignore_errors=True)
    procs, dirs = [], []
    try:
        for i in range(n):
            d = part_root / f"{i:02d}"
            d.mkdir(parents=True, exist_ok=True)
            s = dur * i / n
            t = dur / n if i < n - 1 else dur - s
            cmd = ["ffmpeg", "-y", "-threads", "0",
                   "-ss", f"{s:.3f}", "-t", f"{t:.3f}", "-i", str(src)] + vf \
                  + [str(d / "%05d.png")]
            procs.append(subprocess.Popen(cmd, stdout=subprocess.DEVNULL,
                                          stderr=subprocess.PIPE, text=True))
            dirs.append(d)

        errs = []
        for p in procs:
            try:
                _, err = p.communicate(timeout=timeout)
            except subprocess.TimeoutExpired:
                p.kill()
                raise HTTPException(504, "ffmpeg frame extraction timed out (1h)")
            if p.returncode != 0:
                errs.append((err or "")[-300:])
        if errs:
            raise HTTPException(500, "ffmpeg failed: " + errs[0])

        counter = 1
        for d in dirs:
            for f in sorted(d.glob("*.png")):
                f.rename(frames_dir / f"{counter:05d}.png")
                counter += 1
    finally:
        shutil.rmtree(part_root, ignore_errors=True)


def _get_workspace() -> Workspace:
    # 从 app.configs 拿默认 workspace（app.main() 可能已注入自定义路径）
    from .. import configs as _cfg
    return Workspace(_cfg.DEFAULT_WORKSPACE)


@router.get("")
def list_projects():
    ws = _get_workspace()
    names = ws.list_projects()
    out = []
    for n in names:
        paths = ws.get_project(n)
        assert paths is not None
        cfg = yaml.safe_load(paths.cfg.read_text()) or {}
        ds = cfg.get("dataset", {})
        # 统一视频列表：优先 videos；旧 yaml 只有 train+test 时合并
        videos = ds.get("videos") or ds.get("train_videos", []) + ds.get("test_videos", [])
        n_frames_total = 0
        for v in videos:
            f = v.get("frames", "")
            if Path(f).is_dir():
                n_frames_total += len(list(Path(f).iterdir()))
        out.append({
            "name": n,
            "root": str(paths.root),
            "videos": len(videos),
            "n_frames_total": n_frames_total,
            "ids": ds.get("ids", []),
        })
    return {"projects": out}


@router.post("")
def create_project(body: dict):
    name = body.get("name", "").strip()
    if not name:
        raise HTTPException(400, "name cannot be empty")
    # 创建时只建一个占位 ID；实际个体数在标注页增删（保存会写回 dataset.ids）
    ids = body.get("ids") or [1]
    ws = _get_workspace()
    try:
        paths = ws.create_project(name)
    except FileExistsError as e:
        raise HTTPException(409, str(e))
    write_default_project_yaml(paths, name=name, ids=ids)
    return {"ok": True, "root": str(paths.root)}


@router.get("/{name}")
def get_project(name: str):
    ws = _get_workspace()
    paths = ws.get_project(name)
    if paths is None:
        raise HTTPException(404, f"Project not found: {name}")
    cfg = yaml.safe_load(paths.cfg.read_text()) or {}
    # 把路径转成可序列化字符串
    return {
        "name": name,
        "root": str(paths.root),
        "cfg_path": str(paths.cfg),
        "raw": cfg,
    }


@router.put("/{name}/config")
def update_project_config(name: str, body: dict):
    """整块覆盖 project.yaml。"""
    ws = _get_workspace()
    paths = ws.get_project(name)
    if paths is None:
        raise HTTPException(404, f"Project not found: {name}")
    paths.cfg.write_text(yaml.safe_dump(body, allow_unicode=True, sort_keys=False))
    return {"ok": True}


@router.delete("/{name}")
def delete_project(name: str):
    ws = _get_workspace()
    ok = ws.delete_project(name)
    if not ok:
        raise HTTPException(404, f"Project not found: {name}")
    return {"ok": True}


@router.post("/{name}/videos")
def import_video(name: str, body: dict):
    """把一段视频/帧目录加入项目。

    body:
      source_frames:  绝对路径，帧目录（必需）
      role:           train | test
      video_name:     视频短名（可选，默认用目录名）
      prompt_points:  绝对路径（train 必需）
      anchor_points:  绝对路径（test 必需）
      anchor_frame:   int（默认 0）
      gt:             测试视频 GT CSV（可选）
    """
    ws = _get_workspace()
    paths = ws.get_project(name)
    if paths is None:
        raise HTTPException(404, f"Project not found: {name}")

    src = Path(body.get("source_frames", ""))
    role = body.get("role", "test")
    video_name = body.get("video_name") or src.name

    if not src.is_dir():
        raise HTTPException(400, f"source_frames is not a directory: {src}")
    if role not in ("train", "test"):
        raise HTTPException(400, "role must be train or test")

    cfg = yaml.safe_load(paths.cfg.read_text()) or {}
    videos_key = f"{role}_videos"
    cfg.setdefault("dataset", {}).setdefault(videos_key, [])

    entry: dict = {
        "name": video_name,
        "frames": str(src),  # GUI 模式用绝对路径，避免相对解析歧义
    }
    # 标注文件路径：无论 train/test 都预填，文件由「标注」页保存时创建。
    # 不校验存在性，否则新加的视频无法先建条目再标注。
    pp = body.get("prompt_points") or str(
        paths.annotations / f"{role}_{video_name}_prompt_points.json")
    ap = body.get("anchor_points") or str(
        paths.annotations / f"{role}_{video_name}_anchor_points.json")
    entry["prompt_points"] = str(pp)
    entry["anchor_points"] = str(ap)
    if body.get("anchor_frame") is not None:
        entry["anchor_frame"] = int(body["anchor_frame"])
    if body.get("gt"):
        gt = Path(body["gt"])
        if not gt.exists():
            raise HTTPException(400, f"gt does not exist: {gt}")
        entry["gt"] = str(gt)

    # 检查重名
    existing_names = [v.get("name") for v in cfg["dataset"][videos_key]]
    if video_name in existing_names:
        raise HTTPException(409, f"{role} already has a video with this name: {video_name}")

    cfg["dataset"][videos_key].append(entry)
    paths.cfg.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False))
    return {"ok": True, "video": entry}


@router.delete("/{name}/videos/{role}/{video_name}")
def remove_video(name: str, role: str, video_name: str):
    ws = _get_workspace()
    paths = ws.get_project(name)
    if paths is None:
        raise HTTPException(404, f"Project not found: {name}")
    cfg = yaml.safe_load(paths.cfg.read_text()) or {}
    videos = cfg.get("dataset", {}).get(f"{role}_videos", [])
    before = len(videos)
    videos = [v for v in videos if v.get("name") != video_name]
    if len(videos) == before:
        raise HTTPException(404, f"Not found: {role}/{video_name}")
    cfg["dataset"][f"{role}_videos"] = videos
    paths.cfg.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False))
    return {"ok": True}


@router.post("/{name}/videos/import_file")
def import_video_file(name: str, body: dict):
    """从视频文件抽帧并加入项目。

    body:
      video_path:  绝对路径，视频文件（mp4/avi/...，必需）
      role:        train | test
      video_name:  视频短名（可选，默认用文件名去后缀）
      fps:         抽帧帧率（可选，默认原始帧率）

    帧落到 <workspace>/<project>/data/<video_name>/frames/%05d.png，
    已存在非空帧目录时跳过抽帧直接登记。
    """
    ws = _get_workspace()
    paths = ws.get_project(name)
    if paths is None:
        raise HTTPException(404, f"Project not found: {name}")

    src = Path(body.get("video_path", ""))
    role = body.get("role", "test")
    if not src.is_file():
        raise HTTPException(400, f"video_path is not a file: {src}")
    if role not in ("train", "test"):
        raise HTTPException(400, "role must be train or test")

    video_name = body.get("video_name") or src.stem
    if not re.fullmatch(r"[\w\-.]+", video_name):
        raise HTTPException(400, f"video_name contains invalid characters: {video_name}")

    frames_dir = paths.data / video_name / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    n_frames = sum(1 for _ in frames_dir.glob("*.png"))

    if n_frames == 0:
        _extract_frames(src, frames_dir, body.get("fps"),
                        int(body.get("workers") or 0), timeout=3600)
        n_frames = sum(1 for _ in frames_dir.glob("*.png"))
        if n_frames == 0:
            raise HTTPException(500, "ffmpeg finished but produced no frames")

    # 复用 import_video 的登记逻辑
    return import_video(name, {
        "source_frames": str(frames_dir),
        "role": role,
        "video_name": video_name,
        "gt": body.get("gt"),
    }) | {"n_frames": n_frames}
