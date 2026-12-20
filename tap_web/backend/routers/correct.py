"""Read/write segmentation correction points (frame-level extra prompts).

Storage: <project>/annotations/video_<video>_correct_points.json
  {
    "corrections": [
      {"frame_idx": 120,
       "id_points":  {"3": [[x, y], ...]},   # positive points
       "neg_points": {"3": [[x, y], ...]}}   # negative points
    ]
  }

Correction points are consumed by segmentation/sam3_kit/sam3_correct_frame.py
after a stage=correct job is triggered from the "Run" page.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from fastapi import APIRouter, HTTPException

router = APIRouter()


def _corr_path(project: str, video: str) -> Path:
    from ..project_paths import load_project
    ref = load_project(project)
    return ref.cfg_dir / "annotations" / f"video_{video}_correct_points.json"


def _load(p: Path) -> List[Dict[str, Any]]:
    if not p.is_file():
        return []
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    items = d.get("corrections") if isinstance(d, dict) else None
    if items is None:
        items = [d] if isinstance(d, dict) and "frame_idx" in d else []
    out = []
    for it in items:
        if not isinstance(it, dict):
            continue
        out.append({
            "frame_idx": int(it.get("frame_idx", it.get("ann_frame_idx", 0))),
            "id_points": {str(k): [[float(x), float(y)] for x, y in v]
                          for k, v in (it.get("id_points") or {}).items()},
            "neg_points": {str(k): [[float(x), float(y)] for x, y in v]
                           for k, v in (it.get("neg_points") or {}).items()},
        })
    out.sort(key=lambda x: x["frame_idx"])
    return out


def _save(p: Path, items: List[Dict[str, Any]]) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = {"corrections": sorted(items, key=lambda x: x["frame_idx"])}
    p.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


@router.get("/{project}/{video}")
def get_corrections(project: str, video: str):
    p = _corr_path(project, video)
    return {"exists": p.is_file(), "path": str(p), "corrections": _load(p)}


@router.post("/{project}/{video}")
def upsert_correction(project: str, video: str, body: Dict[str, Any]):
    """Add or overwrite the correction points of one frame. body: {frame_idx, id_points, neg_points}"""
    frame_idx = body.get("frame_idx")
    if frame_idx is None:
        raise HTTPException(400, "frame_idx is required")
    pos = body.get("id_points") or {}
    neg = body.get("neg_points") or {}
    if not pos and not neg:
        raise HTTPException(400, "id_points and neg_points cannot both be empty")

    p = _corr_path(project, video)
    items = [it for it in _load(p) if it["frame_idx"] != int(frame_idx)]
    items.append({
        "frame_idx": int(frame_idx),
        "id_points": {str(k): [[float(x), float(y)] for x, y in v] for k, v in pos.items()},
        "neg_points": {str(k): [[float(x), float(y)] for x, y in v] for k, v in neg.items()},
    })
    _save(p, items)
    return {"ok": True, "path": str(p), "corrections": _load(p)}


@router.delete("/{project}/{video}/{frame_idx}")
def delete_correction(project: str, video: str, frame_idx: int):
    p = _corr_path(project, video)
    items = [it for it in _load(p) if it["frame_idx"] != int(frame_idx)]
    if p.is_file():
        _save(p, items)
    return {"ok": True, "corrections": _load(p)}


@router.delete("/{project}/{video}")
def clear_corrections(project: str, video: str):
    p = _corr_path(project, video)
    if p.is_file():
        p.unlink()
    return {"ok": True, "corrections": []}
