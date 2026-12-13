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
import math
import mimetypes
import re
from pathlib import Path
from typing import List, Optional

import yaml
from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import Response

from ..configs import Workspace
from ..project_paths import load_project

router = APIRouter()

_PRED_RE = re.compile(r"^frameB_(\d+)_id_(\d+)_pred\.txt$")


@router.get("/{project}/{role}/{video}/ids")
def get_video_ids(project: str, role: str, video: str):
    """当前视频自己的实例 ID。

    优先读视频条目的 ids；没有就扫描该视频的分割 mask 命名；最后才用项目级 ids。
    不同视频个体数不同时，前端按这个接口显示 ID 按钮。
    """
    if not video or "/" in video or "\\" in video or video in (".", ".."):
        raise HTTPException(400, "Invalid video name")
    ref = load_project(project)
    ds = ref.raw.get("dataset", {}) or {}
    videos = ds.get("videos") or (ds.get("train_videos") or []) + (ds.get("test_videos") or [])
    for vv in videos:
        if isinstance(vv, dict) and vv.get("name") == video and vv.get("ids"):
            ids = sorted({int(x) for x in vv["ids"]})
            if ids:
                return {"ids": ids, "source": "video"}
    for sub in ("masks_swapfix", "masks"):
        d = ref.out / "segmentation" / video / sub
        if not d.is_dir():
            continue
        found = set()
        for p in d.glob("frame_*_id_*.png"):
            m = re.search(r"_id_(\d+)\.png$", p.name)
            if m:
                found.add(int(m.group(1)))
        if found:
            return {"ids": sorted(found), "source": "masks"}
    ids = sorted({int(x) for x in (ds.get("ids") or [])})
    return {"ids": ids, "source": "project"}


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
    # .jpg 必须是 image/jpeg；image/jpg 不是标准 MIME，部分浏览器会一直不触发 load
    media_type = mimetypes.guess_type(f.name)[0] or "application/octet-stream"
    return Response(content=f.read_bytes(),
                    media_type=media_type,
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


def _count_frames(project_name: str, role: str, video_name: str) -> int:
    frames_dir = _resolve_video_frames(project_name, video_name, role)
    exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
    return sum(1 for f in frames_dir.iterdir() if f.is_file() and f.suffix.lower() in exts)


def _validate_points_body(body: dict, kind: str, n_frames: int) -> int:
    """严格校验标注请求：单帧、帧号在范围内、至少一个点、坐标有限。

    历史文件里出现多帧结构（frames / frame_points）时也一律拒绝，
    避免"看起来都保存了、实际只有一帧生效"。
    """
    for key in ("frames", "frame_points", "multi_frame"):
        if key in body:
            raise HTTPException(400, f"multi-frame annotation ('{key}') is not supported; "
                                     f"annotate exactly one seed frame")
    fkey = "ann_frame_idx" if kind == "prompt_points" else "frame"
    present = [k for k in ("ann_frame_idx", "frame") if k in body]
    if not present:
        raise HTTPException(400, f"missing '{fkey}' (single seed frame)")
    fkey = present[0]
    try:
        frame = int(body[fkey])
    except (TypeError, ValueError):
        raise HTTPException(400, f"'{fkey}' must be an integer, got {body[fkey]!r}")
    if len(present) == 2:
        try:
            other = int(body[present[1]])
        except (TypeError, ValueError):
            raise HTTPException(400, f"'{present[1]}' must be an integer, got {body[present[1]]!r}")
        if other != frame:
            raise HTTPException(400, f"conflicting seed frames "
                                     f"({present[0]}={frame} vs {present[1]}={other})")
    if not (0 <= frame < n_frames):
        raise HTTPException(400, f"frame {frame} out of range "
                                 f"(video has {n_frames} frames, valid 0..{n_frames - 1})")
    idp = body.get("id_points")
    if not isinstance(idp, dict) or not idp:
        raise HTTPException(400, "'id_points' must be a non-empty object")
    n_nonempty = 0
    for k, v in idp.items():
        try:
            oid = int(k)
        except (TypeError, ValueError):
            raise HTTPException(400, f"ID key {k!r} is not an integer")
        if not isinstance(v, list):
            raise HTTPException(400, f"ID {oid}: points must be a list")
        for i, pt in enumerate(v):
            if not (isinstance(pt, (list, tuple)) and len(pt) == 2):
                raise HTTPException(400, f"ID {oid} point #{i}: expected [x, y], got {pt!r}")
            try:
                x, y = float(pt[0]), float(pt[1])
            except (TypeError, ValueError):
                raise HTTPException(400, f"ID {oid} point #{i}: coordinates must be numbers")
            if not (math.isfinite(x) and math.isfinite(y)):
                raise HTTPException(400, f"ID {oid} point #{i}: non-finite coordinate")
        if v:
            n_nonempty += 1
    if n_nonempty == 0:
        raise HTTPException(400, "annotation contains no points at all")
    return frame


@router.post("/{project_name}/{role}/{video_name}/{kind}")
def save_annotation(project_name: str, role: str, video_name: str, kind: str, body: dict):
    if kind not in _KINDS:
        raise HTTPException(400, f"kind must be one of {_KIND_DESC}")
    _validate_points_body(body, kind, _count_frames(project_name, role, video_name))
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


# ---------------------------------------------------------------------------
# 结果修正：推理完成后，按帧读写 frameB_<F>_id_<I>_pred.txt
#
# 路径前缀特意与 <kind> 分开（/pred/points/... 与 /pred/save/...），
# 否则会被通用的 GET/POST /{kind} 抢走并报 400。
# ---------------------------------------------------------------------------

def _pred_dir(project_name: str, video_name: str) -> Path:
    """原始预测目录（修正时作为镜像目标，保证重建平滑后修正不丢）。"""
    return load_project(project_name).match_dir / video_name


def _view_dir(project_name: str, video_name: str) -> Path:
    """标注页展示/修正用的目录：有平滑产物就与结果页保持一致，优先 <video>_smooth。"""
    return load_project(project_name).match_dir_for(video_name)


def _find_pred(d: Path, frame: int, id_str: str) -> Optional[Path]:
    """定位某一帧某一 ID 的预测文件（目录用 id_%02d，文件名也允许不补零）。"""
    try:
        want = int(id_str)
    except ValueError:
        return None
    for id_dir in d.glob("id_*"):
        for p in id_dir.glob("frameB_*_pred.txt"):
            m = _PRED_RE.match(p.name)
            if m and int(m.group(1)) == frame and int(m.group(2)) == want:
                return p
    return None


def _read_rows(p: Path) -> List[Optional[List[float]]]:
    rows: List[Optional[List[float]]] = []
    for line in p.read_text().splitlines():
        tok = line.split()
        if len(tok) < 2:
            continue
        try:
            x, y = float(tok[0]), float(tok[1])
        except ValueError:
            rows.append(None)          # nan nan = 该点无效
            continue
        # float("nan") 不报错，但 NaN 不能进 JSON，统一转 None
        rows.append(None if (math.isnan(x) or math.isnan(y)) else [x, y])
    return rows


@router.get("/pred/points/{project_name}/{role}/{video_name}")
def get_pred_points(project_name: str, role: str, video_name: str,
                    frame: int = Query(..., ge=0, description="0-based logical frame index")):
    """返回该帧所有 ID 的预测点；nan 行给 null，行序与 anchor 关键点一致。

    展示目录与结果页一致：有 <video>_smooth 时读平滑版，否则回退原始预测。
    预测文件名里的帧号是逻辑帧号（推理时已用 --output_frame_offset 减掉
    帧目录的起始偏移），所以这里直接按 frame 匹配，不能再加偏移。
    """
    d = _view_dir(project_name, video_name)
    if not d.is_dir():
        return {"frame": frame, "dir": str(d), "exists": False, "ids": {}, "edited": [],
                "available": None, "smoothed": False}

    # 整段视频有哪些帧有预测（用于告诉用户该跳到哪一帧，避免在 anchor 之前空看）
    have = sorted({int(m.group(1)) for id_dir in d.glob("id_*")
                   for p in id_dir.glob("frameB_*_pred.txt")
                   if (m := _PRED_RE.match(p.name))})
    available = [have[0], have[-1]] if have else None

    ids: dict = {}
    edited: List[str] = []
    for id_dir in sorted(d.glob("id_*")):
        for p in id_dir.glob("frameB_*_pred.txt"):
            m = _PRED_RE.match(p.name)
            if not m or int(m.group(1)) != frame:
                continue
            key = str(int(m.group(2)))
            ids[key] = _read_rows(p)
            bak = p.with_name(p.name + ".orig")
            # 重新推理会覆盖 pred；只有备份仍新于 pred 时才算"手工改过"
            if bak.exists() and bak.stat().st_mtime_ns >= p.stat().st_mtime_ns:
                edited.append(key)
            elif bak.exists():
                bak.unlink()          # pred 被推理重写过，旧备份作废
                stale = p.with_name(p.name.replace("_pred.txt", "_cycle.txt") + ".orig")
                if stale.exists():
                    stale.unlink()
            break
    return {"frame": frame, "dir": str(d), "exists": bool(ids), "ids": ids, "edited": edited,
            "available": available, "smoothed": d.name.endswith("_smooth")}


@router.post("/pred/save/{project_name}/{role}/{video_name}")
def save_result_points(project_name: str, role: str, video_name: str, body: dict):
    """把手工修正后的点写回预测文件。

    body = {"frame": F, "ids": {"1": [[x, y] | null, ...]}, "restore": false}
    - 展示目录与结果页一致：有 <video>_smooth 时读写平滑版，否则读写原始预测；
    - 展示的是平滑版时，同一帧也镜像写回原始预测，之后重建平滑时修正不会丢；
    - 行数必须与预测文件一致（不能借修正增删关键点）；
    - 首次改写会留下 <pred>.orig，restore=true 时用它还原；
    - 被改写的行同时把 cycle sidecar 置 0，避免手工放正的点仍被判为遮挡。
    """
    frame = int(body.get("frame", -1))
    if frame < 0:
        raise HTTPException(400, "frame is required")
    raw_d = _pred_dir(project_name, video_name)
    d = _view_dir(project_name, video_name)
    if not d.is_dir():
        raise HTTPException(404, f"No predictions for video {video_name}: {d}")
    mirror_raw = d != raw_d

    def _apply(p: Path, rows: List[Optional[List[float]]], changed: List[int]) -> None:
        """写一帧预测（含 .orig 备份），并把 cycle sidecar 中被改的行置 0。"""
        bak = p.with_name(p.name + ".orig")
        cyc = p.with_name(p.name.replace("_pred.txt", "_cycle.txt"))
        cbak = cyc.with_name(cyc.name + ".orig")
        if not bak.exists():
            bak.write_text(p.read_text())
            if cyc.is_file():
                cbak.write_text(cyc.read_text())
        out = []
        for r in rows:
            if r is None:
                out.append("nan nan")
            else:
                out.append(f"{float(r[0]):.4f} {float(r[1]):.4f}")
        p.write_text("\n".join(out) + "\n")
        # 保存后让备份比 pred 新，作为"这是一次手工修改"的时间戳标记
        bak.touch()
        if cyc.is_file():
            lines = cyc.read_text().splitlines()
            if len(lines) == len(rows):
                for i in changed:
                    lines[i] = "0.0000"
                cyc.write_text("\n".join(lines) + "\n")

    def _restore(p: Path) -> bool:
        bak = p.with_name(p.name + ".orig")
        if not bak.is_file():
            return False
        if bak.stat().st_mtime_ns < p.stat().st_mtime_ns:
            bak.unlink()          # 推理已重写过 pred，旧备份作废
            return False
        p.write_bytes(bak.read_bytes())
        bak.unlink()
        cyc = p.with_name(p.name.replace("_pred.txt", "_cycle.txt"))
        cbak = cyc.with_name(cyc.name + ".orig")
        if cbak.is_file():
            cyc.write_bytes(cbak.read_bytes())
            cbak.unlink()
        return True

    id_rows = body.get("ids") or {}
    restore = bool(body.get("restore"))

    written, restored = [], []
    for id_str, rows in id_rows.items():
        p = _find_pred(d, frame, str(id_str))
        if p is None:
            raise HTTPException(404, f"No prediction for frame {frame}, id {id_str}")
        raw_p = None
        if mirror_raw:
            raw_p = _find_pred(raw_d, frame, str(id_str))
            if raw_p == p:
                raw_p = None

        if restore:
            ok = _restore(p)
            if raw_p is not None:
                ok = _restore(raw_p) or ok
            if ok:
                restored.append(str(id_str))
            continue

        old = _read_rows(p)
        if len(rows) != len(old):
            raise HTTPException(
                400, f"id {id_str}: expected {len(old)} rows (one per anchor keypoint), got {len(rows)}")

        changed = [i for i, (a, b) in enumerate(zip(rows, old))
                   if (a is None) != (b is None)
                   or (a is not None and b is not None
                       and (abs(float(a[0]) - b[0]) > 1e-6 or abs(float(a[1]) - b[1]) > 1e-6))]
        if not changed:
            continue               # 内容没变：不写盘、也不建 .orig 备份

        _apply(p, rows, changed)
        if raw_p is not None:
            _apply(raw_p, rows, changed)
        written.append(str(id_str))

    return {"ok": True, "frame": frame, "written": written, "restored": restored,
            "smoothed": d.name.endswith("_smooth")}
