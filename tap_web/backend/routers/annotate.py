"""Annotation routes: frame listing, single-frame images, point file read/write, annotation saving.

Core interactions of the frontend annotation workbench:
  GET  /list_frames       -> return all frame filenames in the frames directory (lexicographic, sortable)
  GET  /frame             -> return a JPEG file (for <img src>)
  GET  /prompt_points     -> read prompt_points.json
  POST /prompt_points     -> save prompt_points.json (the frontend PUTs it back after annotating)
  GET  /anchor_points     -> same as above
  POST /anchor_points     -> same as above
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
    """Instance IDs of the current video itself.

    Prefer the ids on the video entry; otherwise scan the segmentation mask names of
    that video; only then fall back to the project-level ids.
    When different videos have different individual counts, the frontend uses this
    endpoint to render the ID buttons.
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
    """Get the video's frames directory from the project config (relative paths resolved against the config dir / working repo)."""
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
    """kind: prompt_points | anchor_points | shared_template_points. When the config does not specify it, the project annotations/ directory is used."""
    ref = load_project(project_name)
    ds = ref.raw.get("dataset", {})
    videos = ds.get("videos") or ds.get("train_videos", []) + ds.get("test_videos", [])
    for v in videos:
        if v.get("name") == video_name:
            key = kind  # prompt_points / anchor_points
            if v.get(key):
                return ref.resolve(str(v[key]))
            # Default: store in the project annotations/<role>_<video_name>_<kind>.json
            # Must match where tap/stages reads from (annotations/ under the project dir)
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
    # Note: FileResponse is deliberately not used. It streams back in 64 KB chunks, and
    # there are measured cases of multi-chunk responses hanging when proxied (VSCode
    # port forwarding, etc.); reading it into memory once and returning it avoids that.
    # A single frame is usually <1MB, so the memory cost is negligible.
    # .jpg must be image/jpeg; image/jpg is not a standard MIME type and some browsers
    # never fire load for it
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
    """Copy prompt_points as-is into anchor_points.

    Segmentation prompts and inference anchors are often the same set of points, and
    redrawing them point by point is tedious.
    Note this must be registered before the generic /{kind}, otherwise it would be
    parsed as a kind.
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
    """Strictly validate the annotation request: single frame, frame number in range, at least one point, finite coordinates.

    Historical files containing multi-frame structures (frames / frame_points) are
    rejected outright, to avoid "it looks like everything was saved but only one frame
    actually took effect".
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
    # Single-template annotation allows only one animal (empty means it has been cleared, which happens when deleting that ID)
    if kind == "shared_template_points":
        idp = body.get("id_points") or {}
        if len(idp) > 1:
            raise HTTPException(
                400, f"Single-template annotation may contain at most 1 ID; got {len(idp)} ({sorted(idp)})")
    p = _resolve_annotation_file(project_name, video_name, kind, role)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(body, ensure_ascii=False, indent=2))

    # Write back to project.yaml: look in videos / legacy train_videos / test_videos so
    # it always points at the file actually written, avoiding "annotation saved but the
    # pipeline still reports it missing".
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
# Result correction: after inference, read/write frameB_<F>_id_<I>_pred.txt per frame
#
# The path prefix is deliberately separated from <kind> (/pred/points/... and
# /pred/save/...), otherwise the generic GET/POST /{kind} would capture them and
# return 400.
# ---------------------------------------------------------------------------

def _pred_dir(project_name: str, video_name: str) -> Path:
    """Raw prediction directory (used as the mirror target when correcting, so corrections survive smoothing rebuilds)."""
    return load_project(project_name).match_dir / video_name


def _view_dir(project_name: str, video_name: str) -> Path:
    """Directory used for display/correction on the annotation page: consistent with the results page, preferring <video>_smooth when smoothed output exists."""
    return load_project(project_name).match_dir_for(video_name)


def _find_pred(d: Path, frame: int, id_str: str) -> Optional[Path]:
    """Locate the prediction file of a given frame and ID (directories use id_%02d, filenames may also omit padding)."""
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
            rows.append(None)          # nan nan = this point is invalid
            continue
        # float("nan") does not raise, but NaN cannot go into JSON, so it becomes None uniformly
        rows.append(None if (math.isnan(x) or math.isnan(y)) else [x, y])
    return rows


@router.get("/pred/points/{project_name}/{role}/{video_name}")
def get_pred_points(project_name: str, role: str, video_name: str,
                    frame: int = Query(..., ge=0, description="0-based logical frame index")):
    """Return the predicted points of all IDs for this frame; nan rows become null, with row order matching the anchor keypoints.

    The display directory matches the results page: read the smoothed version when
    <video>_smooth exists, otherwise fall back to raw predictions.
    The frame number in prediction filenames is the logical frame number (inference
    already subtracted the frames-directory start offset via --output_frame_offset),
    so matching is done directly against frame here without adding an offset.
    """
    d = _view_dir(project_name, video_name)
    if not d.is_dir():
        return {"frame": frame, "dir": str(d), "exists": False, "ids": {}, "edited": [],
                "available": None, "smoothed": False}

    # Which frames of the whole video have predictions (so the user knows which frame to jump to instead of looking before the anchor)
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
            # Re-inference overwrites pred; only a backup newer than pred means "manually edited"
            if bak.exists() and bak.stat().st_mtime_ns >= p.stat().st_mtime_ns:
                edited.append(key)
            elif bak.exists():
                bak.unlink()          # pred was rewritten by inference, so the old backup is void
                stale = p.with_name(p.name.replace("_pred.txt", "_cycle.txt") + ".orig")
                if stale.exists():
                    stale.unlink()
            break
    return {"frame": frame, "dir": str(d), "exists": bool(ids), "ids": ids, "edited": edited,
            "available": available, "smoothed": d.name.endswith("_smooth")}


@router.post("/pred/save/{project_name}/{role}/{video_name}")
def save_result_points(project_name: str, role: str, video_name: str, body: dict):
    """Write manually corrected points back into the prediction files.

    body = {"frame": F, "ids": {"1": [[x, y] | null, ...]}, "restore": false}
    - The display directory matches the results page: read/write the smoothed version
      when <video>_smooth exists, otherwise the raw predictions;
    - When displaying the smoothed version, the same frame is also mirrored into the
      raw predictions, so corrections are not lost when smoothing is rebuilt;
    - The row count must match the prediction file (corrections cannot add or remove keypoints);
    - The first rewrite leaves a <pred>.orig, which restore=true uses to revert;
    - Rewritten rows also zero the cycle sidecar so manually placed points are not
      still judged occluded.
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
        """Write one frame of predictions (with a .orig backup) and zero the edited rows in the cycle sidecar."""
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
        # After saving, make the backup newer than pred as a "this was a manual edit" timestamp marker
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
            bak.unlink()          # inference has already rewritten pred, so the old backup is void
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
            continue               # content unchanged: do not write to disk and do not create a .orig backup

        _apply(p, rows, changed)
        if raw_p is not None:
            _apply(raw_p, rows, changed)
        written.append(str(id_str))

    return {"ok": True, "frame": frame, "written": written, "restored": restored,
            "smoothed": d.name.endswith("_smooth")}
