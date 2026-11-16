"""标注相关路由：帧列表、单帧图片、点文件读写、标注保存。

前端标注工作台的核心交互：
  GET  /list_frames       -> 返回帧目录下所有帧文件名（按字典序，可排序）
  GET  /frame             -> 返回 JPEG 文件（给 <img src> 用）
  GET  /prompt_points     -> 读 prompt_points.json
  POST /prompt_points     -> 保存 prompt_points.json（前端标注完 PUT 回传）
  GET  /anchor_points     -> 同上
  POST /anchor_points     -> 同上
"""
from __future__ import annotations

import io
import json
from pathlib import Path
from typing import List, Optional

import yaml
from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import Response

from ..configs import Workspace
from ..project_paths import load_project

router = APIRouter()


def _resolve_video_frames(project_name: str, video_name: str, role: str = "video") -> Path:
    """根据项目 config 拿到视频的 frames 目录（相对路径按配置目录/工作仓库解析）。"""
    ref = load_project(project_name)
    ds = ref.raw.get("dataset", {})
    videos = ds.get("videos") or ds.get("train_videos", []) + ds.get("test_videos", [])
    for v in videos:
        if v.get("name") == video_name:
            return ref.resolve(str(v["frames"]))
    raise HTTPException(404, f"Video not found: {video_name}")


_KINDS = ("prompt_points", "anchor_points", "shared_template_points")
_KIND_DESC = "prompt_points / anchor_points / shared_template_points"


def _resolve_annotation_file(project_name: str, video_name: str, kind: str, role: str = "video") -> Path:
    """kind: prompt_points | anchor_points | shared_template_points。config 里没写就默认存项目 annotations/。"""
    ref = load_project(project_name)
    ds = ref.raw.get("dataset", {})
    videos = ds.get("videos") or ds.get("train_videos", []) + ds.get("test_videos", [])
    for v in videos:
        if v.get("name") == video_name:
            key = kind  # prompt_points / anchor_points
            if v.get(key):
                return ref.resolve(str(v[key]))
            # 默认：放到项目 annotations/<role>_<video_name>_<kind>.json
            # 必须和 tap/stages 的读取位置一致（项目目录下的 annotations/）
            return ref.cfg_dir / "annotations" / f"{role}_{video_name}_{key}.json"
    raise HTTPException(404, f"Video not found: {video_name}")


@router.get("/{project_name}/{role}/{video_name}/list_frames")
def list_frames(project_name: str, role: str, video_name: str):
    frames_dir = _resolve_video_frames(project_name, video_name, role)
    if not frames_dir.is_dir():
        raise HTTPException(404, f"Frames directory not found: {frames_dir}")

    exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
    files = sorted(
        [f.name for f in frames_dir.iterdir() if f.is_file() and f.suffix.lower() in exts]
    )
    return {
        "frames_dir": str(frames_dir),
        "n_frames": len(files),
        "first": files[0] if files else None,
        "last": files[-1] if files else None,
        "frames": files,
    }


@router.get("/{project_name}/{role}/{video_name}/frame")
def get_frame(project_name: str, role: str, video_name: str,
              filename: str = Query(..., description="Frame filename, e.g. 000001.png")):
    frames_dir = _resolve_video_frames(project_name, video_name, role)
    f = frames_dir / filename
    if not f.is_file():
        raise HTTPException(404, f"Frame not found: {f}")
    # 注意：不用 FileResponse。它按 64KB 分块流式写回，经代理（VSCode 端口转发等）
    # 转发时多 chunk 响应有挂起的实测案例；一次性读入内存返回可避免。
    # 单帧通常 <1MB，内存开销可忽略。
    return Response(content=f.read_bytes(),
                    media_type=f"image/{f.suffix.lower().lstrip('.')}",
                    headers={"Cache-Control": "private, max-age=3600"})


@router.get("/{project_name}/{role}/{video_name}/{kind}")
def get_annotation(project_name: str, role: str, video_name: str, kind: str):
    if kind not in _KINDS:
        raise HTTPException(400, f"kind must be one of {_KIND_DESC}")
    p = _resolve_annotation_file(project_name, video_name, kind, role)
    if not p.exists():
        return {"exists": False, "path": str(p), "data": None}
    try:
        data = json.loads(p.read_text())
    except json.JSONDecodeError as e:
        raise HTTPException(500, f"JSON parse failed: {e}")
    return {"exists": True, "path": str(p), "data": data}


@router.post("/{project_name}/{role}/{video_name}/apply_prompt_to_anchor")
def apply_prompt_to_anchor(project_name: str, role: str, video_name: str):
    """把 prompt_points 原样复制成 anchor_points。

    分割 prompt 和推理 anchor 常常就是同一套点，逐点重画一遍很麻烦。
    注意这条要注册在通用的 /{kind} 之前，否则会被当成 kind 解析。
    """
    src = _resolve_annotation_file(project_name, video_name, "prompt_points", role)
    if not src.is_file():
        raise HTTPException(404, f"Prompt points file not found: {src}")
    try:
        pdata = json.loads(src.read_text())
    except json.JSONDecodeError as e:
        raise HTTPException(500, f"Prompt points JSON parse failed: {e}")

    id_points = pdata.get("id_points") or {}
    if not id_points:
        raise HTTPException(400, "Prompt points are empty; cannot apply to anchor")
    frame = int(pdata.get("ann_frame_idx", pdata.get("frame", 0)))

    body = {"frame": frame, "id_points": id_points}
    save_annotation(project_name, role, video_name, "anchor_points", body)
    dst = _resolve_annotation_file(project_name, video_name, "anchor_points", role)
    return {
        "ok": True,
        "frame": frame,
        "n_ids": len(id_points),
        "n_points": sum(len(v) for v in id_points.values()),
        "path": str(dst),
    }


@router.post("/{project_name}/{role}/{video_name}/{kind}")
def save_annotation(project_name: str, role: str, video_name: str, kind: str, body: dict):
    if kind not in _KINDS:
        raise HTTPException(400, f"kind must be one of {_KIND_DESC}")
    # 单模板标注只允许一只动物（空表示已清空，删除该 ID 时会出现）
    if kind == "shared_template_points":
        idp = body.get("id_points") or {}
        if len(idp) > 1:
            raise HTTPException(
                400, f"Single-template annotation may contain at most 1 ID; got {len(idp)} ({sorted(idp)})")
    p = _resolve_annotation_file(project_name, video_name, kind, role)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(body, ensure_ascii=False, indent=2))

    # 回写 project.yaml：统一 videos / 旧 train_videos / test_videos 都找一遍，
    # 总是指向实际写入的文件，避免出现"标注保存了但流水线仍报不存在"。
    ws = Workspace()
    paths = ws.get_project(project_name)
    cfg = yaml.safe_load(paths.cfg.read_text()) or {}
    ds = cfg.setdefault("dataset", {})
    for lst in ("videos", "train_videos", "test_videos"):
        for v in ds.get(lst) or []:
            if v.get("name") == video_name:
                v[kind] = str(p)
    paths.cfg.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False))

    return {"ok": True, "path": str(p)}
