"""Pipeline status: readiness/completion, blockers and artifact counts for each stage.

The GUI's "Run" page decides button availability from this and tells the user
directly what is missing.

A project can be bound to another working repo via project.yaml's `web.repo_root`;
in that case artifacts, training logs and generated dataset configs are resolved
against that repo.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse, JSONResponse

from ..anchor_select import (
    compute_geom_rows,
    geom_cache_signature,
    load_geom_cache,
    save_geom_cache,
    top_entries,
)
from ..discover import get_worker
from ..jobs import get_job_manager, pipeline_python, sleep_env
from ..project_paths import load_project
from ..tasks import finish as finish_task
from ..tasks import run_with_progress
from ..tasks import start as start_task
from ..tasks import update as update_task

router = APIRouter()

# Anchor selection background task: task_key ("<project>:anchor") -> the parameter signature currently running.
# Only one runs at a time per project; duplicate requests with identical parameters reuse it.
_ANCHOR_LOCK = threading.Lock()
_ANCHOR_RUNNING: Dict[str, str] = {}

# Auto-segmentation progress: project -> {running, done, pct, label, error}
# The request itself blocks synchronously, so the frontend polls this separately for live progress.
_SEED_PROGRESS: Dict[str, Dict[str, Any]] = {}


def _set_seed_progress(project: str, **kw):
    with _ANCHOR_LOCK:
        cur = dict(_SEED_PROGRESS.get(project) or {})
        cur.update(kw)
        _SEED_PROGRESS[project] = cur


def _get_seed_progress(project: str) -> Dict[str, Any]:
    with _ANCHOR_LOCK:
        cur = dict(_SEED_PROGRESS.get(project) or {})
    cur.setdefault("running", False)
    cur.setdefault("done", False)
    cur.setdefault("pct", 0)
    cur.setdefault("label", "")
    return cur

# Progress lines of the dense anchor selection subprocess (anchor_select.py writes them to stderr):
#   "[anchor] GPU matching scores 12/30"
_ANCHOR_PROGRESS_RE = re.compile(r"^\[anchor\]\s+(.+?)\s+(\d+)/(\d+)\s*$")


def _parse_anchor_progress(line: str):
    m = _ANCHOR_PROGRESS_RE.match(line.strip())
    if not m:
        return None
    return int(m.group(2)), int(m.group(3)), m.group(1)


# tb_reader progress line: "[tb] parsing version_0 0/2"
_TB_PROGRESS_RE = re.compile(r"^\[tb\]\s+(.+?)\s+(\d+)/(\d+)\s*$")

_REPO_ROOT = Path(__file__).resolve().parents[3]


def _as_bool(v, default: bool = False) -> bool:
    """YAML switches may be written as true / "true" / 1 / "no", etc."""
    if v is None:
        return default
    if isinstance(v, str):
        return v.strip().lower() not in ("0", "false", "no", "off", "")
    return bool(v)


def _count(pattern: Path, glob: str) -> int:
    d = pattern
    if not d.is_dir():
        return 0
    return sum(1 for _ in d.glob(glob))


def _path_size(p: Path) -> int:
    if p.is_file():
        try:
            return p.stat().st_size
        except OSError:
            return 0
    total = 0
    for f in p.rglob("*"):
        if f.is_file():
            try:
                total += f.stat().st_size
            except OSError:
                pass
    return total


# Which stages' completion markers must also be cleared when a stage's artifacts are deleted.
# If markers are not cleared, downstream stages are silently skipped as "completed" after
# the upstream rerun and keep using stale data.
_CLEAR_MARKERS = {
    "segment": ["segment", "prepare", "train"],
    "prepare": ["prepare", "train"],
    "train": ["train"],
    "infer": [],
    "cycle": [],
    "smooth": [],
}


_PER_VIDEO_STAGES = ("segment", "infer", "cycle", "smooth")


def _project_sam3_ckpt(ref, project: str) -> Path:
    """Resolve the SAM3 weight path from the current project settings (the same source as "run segmentation").

    Raise 400 directly when the path does not exist -- consistent with the segmentation
    stage's blocker behavior, without silently swapping in other weights, so
    auto-discovery uses exactly the same weights as segmentation.
    """
    seg_cfg = ref.raw.get("segmentation") or {}
    ckpt = ref.resolve(str(seg_cfg.get("sam3_ckpt", "checkpoints/sam3.pt")))
    if not ckpt.is_file():
        raise HTTPException(400,
            f"SAM3 checkpoint for project '{project}' not found: {ckpt}\n"
            f"  Fix the path in settings ('Segment: SAM3 weights'), "
            f"or download: hf download facebook/sam3 sam3.pt --local-dir checkpoints")
    return ckpt


def _video_names(ref) -> List[str]:
    ds = ref.raw.get("dataset", {}) or {}
    videos = ds.get("videos") or (ds.get("train_videos") or []) + (ds.get("test_videos") or [])
    return [str(v.get("name")) for v in videos if v.get("name")]


def _prepare_targets(ref) -> List[Path]:
    """All prepare artifacts: materials/validation set/backgrounds/manifest + the auto-generated dataset config.

    prepare is generated over the whole training set, so a mask change in any video
    affects it; clearing segment therefore requires deleting the entire directory, not
    just one video.
    """
    return [
        ref.out / "preparation",
        ref.repo / "configs" / "data" / f"generated_{ref.name}.py",
    ]


def _has_stage_artifacts(ref, stage: str) -> bool:
    """Whether any video still has artifacts for this stage (used to decide whether to clear completion markers after per-video clearing)."""
    if stage == "segment":
        seg = ref.out / "segmentation"
        return seg.is_dir() and any(seg.glob("*/masks*/frame_*.png"))
    if stage == "infer":
        # <video>_smooth is smoothed output and does not count as infer artifacts (otherwise the marker could never be cleared)
        return ref.match_dir.is_dir() and any(
            p.is_dir() and not p.name.endswith("_smooth") for p in ref.match_dir.iterdir())
    if stage == "cycle":
        return ref.match_dir.is_dir() and any(ref.match_dir.glob("*/*_cycle.txt"))
    if stage == "smooth":
        return ref.match_dir.is_dir() and any(ref.match_dir.glob("*_smooth"))
    return True


def _clear_one_video(ref, stage: str, vname: str) -> Dict[str, Any]:
    """Delete only one video's artifacts for this stage, leaving other videos untouched."""
    if "/" in vname or "\\" in vname or vname in (".", ".."):
        raise HTTPException(400, f"Invalid video name: {vname}")
    known = _video_names(ref)
    if vname not in known:
        raise HTTPException(404, f"No such video in project: {vname} (available: {', '.join(known)})")
    if stage not in _PER_VIDEO_STAGES:
        raise HTTPException(400, f"{stage} is a project-level artifact and cannot be cleared per video")

    targets: List[Path] = []
    if stage == "segment":
        targets.append(ref.out / "segmentation" / vname)
        # The masks changed, so the whole prepare dataset is invalidated (it is generated
        # over the whole training set and cannot be deleted per video)
        targets.extend(_prepare_targets(ref))
    elif stage == "infer":
        targets.append(ref.match_dir / vname)
        # Deleting raw predictions also invalidates the smoothed output generated from
        # them (<vname>_smooth must not be touched if it is itself another video's directory)
        if f"{vname}_smooth" not in known:
            targets.append(ref.match_dir / f"{vname}_smooth")
        targets.extend([ref.match_dir / f"{vname}.log", ref.match_dir / f"{vname}.cycle.log"])
        rendered = ref.out / "rendered"
        if rendered.is_dir():
            for pat in (f"{vname}.mp4", f"{vname}_*.mp4"):
                targets.extend(sorted(rendered.glob(pat)))
    else:  # cycle / smooth
        if stage == "cycle":
            d = ref.match_dir / vname
            if d.is_dir():
                targets.extend(sorted(d.glob("*_cycle.txt")))
        if stage == "smooth":
            out = f"{vname}_smooth"
            if out in known:
                raise HTTPException(
                    409, f"Smooth output directory {out} for video '{vname}' collides with another video; rename a video first")
            targets.append(ref.match_dir / out)

    allowed = [ref.out.resolve(), ref.match_dir.resolve(),
               (ref.repo / "configs" / "data").resolve()]
    deleted: List[str] = []
    freed = 0
    for p in targets:
        if not p.exists():
            continue
        rp = p.resolve()
        if not any(root == rp or root in rp.parents for root in allowed):
            raise HTTPException(500, f"Refusing to delete path outside project: {rp}")
        freed += _path_size(rp)
        if rp.is_dir():
            shutil.rmtree(rp)
        else:
            rp.unlink()
        deleted.append(str(rp))

    # Clear markers only when no video has artifacts left for this stage, otherwise the
    # completion state of other videos would be lost.
    # segment is the exception: clearing a single video means that video must be
    # re-segmented and the prepare artifacts were deleted as a whole directory, so the
    # segment/prepare/train completion markers must all be invalidated.
    cleared_markers: List[str] = []
    markers = ref.out / ".markers"
    if markers.is_dir() and (stage == "segment" or not _has_stage_artifacts(ref, stage)):
        for st in _CLEAR_MARKERS[stage]:
            for f in sorted(markers.glob(f"{st}*.done")):
                try:
                    f.unlink()
                    cleared_markers.append(f.name)
                except OSError:
                    pass

    return {
        "stage": stage,
        "video": vname,
        "deleted": deleted,
        "cleared_markers": cleared_markers,
        "freed_mb": round(freed / 1e6, 1),
    }


@router.post("/{project}/clear")
def clear_stage(project: str, stage: str, video: Optional[str] = None):
    """Delete a stage's artifacts so it can be rerun.

    Only that stage's own artifacts and related completion markers are deleted;
    downstream artifacts are left in place, but their .done markers are cleared so
    downstream stages are not silently skipped after rerunning the upstream.

    When video is given, only that video's artifacts are deleted (segmentation /
    inference / occlusion), leaving other videos unaffected.
    """
    ref = load_project(project)
    if stage not in _CLEAR_MARKERS:
        raise HTTPException(400, f"Unknown stage: {stage} (available: {sorted(_CLEAR_MARKERS)})")

    active = get_job_manager().active_for(project)
    if active is not None:
        raise HTTPException(409, f"A job is running ({active.id} / {active.stage}); cancel it or wait for it to finish")

    if (video or "").strip():
        return _clear_one_video(ref, stage, video.strip())

    targets: List[Path] = []
    if stage == "segment":
        targets.append(ref.out / "segmentation")
        # The segmentation artifacts are gone, so the prepare dataset must be rebuilt too
        targets.extend(_prepare_targets(ref))
    elif stage == "prepare":
        targets.extend(_prepare_targets(ref))
    elif stage == "train":
        targets.append(ref.log_dir)
    elif stage == "infer":
        targets.append(ref.match_dir)
        targets.append(ref.out / "rendered")
    elif stage == "cycle":
        # Delete only the occlusion sidecars, never touch pred/mconf
        n = 0
        for f in ref.match_dir.rglob("*_cycle.txt"):
            f.unlink()
            n += 1
        return {"stage": stage, "deleted": [f"{n} *_cycle.txt files"], "cleared_markers": [],
                "freed_mb": 0}
    elif stage == "smooth":
        # Skip directories named like existing videos: those may be another video's prediction directory rather than smoothed output
        known = set(_video_names(ref))
        targets.extend(p for p in sorted(ref.match_dir.glob("*_smooth")) if p.name not in known)

    allowed = [ref.out.resolve(), ref.log_dir.resolve(), (ref.repo / "configs" / "data").resolve()]

    deleted: List[str] = []
    freed = 0
    for p in targets:
        if not p.exists():
            continue
        rp = p.resolve()
        if not any(root == rp or root in rp.parents for root in allowed):
            raise HTTPException(500, f"Refusing to delete path outside project: {rp}")
        freed += _path_size(rp)
        if rp.is_dir():
            shutil.rmtree(rp)
        else:
            rp.unlink()
        deleted.append(str(rp))

    markers = ref.out / ".markers"
    cleared_markers: List[str] = []
    if markers.is_dir():
        for st in _CLEAR_MARKERS[stage]:
            for f in sorted(markers.glob(f"{st}*.done")):
                try:
                    f.unlink()
                    cleared_markers.append(f.name)
                except OSError:
                    pass

    return {
        "stage": stage,
        "deleted": deleted,
        "cleared_markers": cleared_markers,
        "freed_mb": round(freed / 1e6, 1),
    }


@router.post("/{project}/shared_template")
def set_shared_template(project: str, body: Dict[str, Any]):
    """Toggle "single model, multiple instances" inference: annotate only one animal for all animals of the same shape.

    When enabled, the default shared_template_points path of each video is also written
    into project.yaml, so the user only needs to annotate one animal in the
    "single template" section of the annotation page.
    """
    import yaml

    enabled = _as_bool(body.get("enabled"))
    ref = load_project(project)
    cfg = yaml.safe_load(ref.cfg_path.read_text(encoding="utf-8")) or {}
    inf = cfg.setdefault("inference", {})
    inf["shared_template"] = bool(enabled)

    ds = cfg.setdefault("dataset", {})
    for lst in ("videos", "train_videos", "test_videos"):
        for v in ds.get(lst) or []:
            if not v.get("name"):
                continue
            if not v.get("shared_template_points"):
                role = v.get("role") or "video"
                v["shared_template_points"] = str(
                    ref.cfg_dir / "annotations" /
                    f"{role}_{v['name']}_shared_template_points.json")
    ref.cfg_path.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False),
                            encoding="utf-8")
    return {"ok": True, "shared_template": bool(enabled)}


@router.get("/{project}/status")
def stage_status(project: str, videos: Optional[str] = None):
    """When videos is a comma-separated list of video names, "not ready" is judged only
    against those videos, so running with a subset of videos selected in the frontend
    is not blocked by missing annotations on other videos.
    """
    videos_param = videos
    ref = load_project(project)
    raw = ref.raw
    ds = raw.get("dataset", {}) or {}
    out_root = ref.out

    # Unified video list: prefer videos; merge train+test when the old yaml only has those
    all_videos = ds.get("videos") or ds.get("train_videos", []) + ds.get("test_videos", [])
    videos = all_videos
    sel = {s.strip() for s in (videos_param or "").split(",") if s.strip()}
    eval_videos = [v for v in all_videos if v.get("name") in sel] if sel else all_videos
    # The training set only includes role=train videos; role=test videos are only segmented + inferred
    if ds.get("videos"):
        train_names = [v.get("name", "?") for v in videos
                       if str(v.get("role") or "train").strip().lower() == "train"]
    else:
        train_names = [v.get("name", "?") for v in (ds.get("train_videos") or [])]
    if not train_names:                       # fall back to all videos when none is marked train (legacy configs)
        train_names = [v.get("name", "?") for v in videos]
    infer_only_names = [v.get("name", "?") for v in videos
                        if v.get("name", "?") not in set(train_names)]

    seg_cfg = raw.get("segmentation", {}) or {}
    sam3 = ref.resolve(str(seg_cfg.get("sam3_ckpt", "checkpoints/sam3.pt")))
    match_dir = ref.match_dir
    log_dir = ref.log_dir

    py_pipeline = ref.python() or pipeline_python()

    stages: List[Dict[str, Any]] = []

    # ── 1. segment ──
    blockers: List[str] = []
    if not sam3.is_file():
        blockers.append(f"SAM3 weights not found: {sam3}")
    seg_counts = {}
    for v in videos:
        vname = v.get("name", "?")
        n = _count(out_root / "segmentation" / vname / "masks", "frame_*_id_*.png")
        seg_counts[vname] = {"masks": n}
    # Judge readiness/completion only for the videos selected this time
    for v in eval_videos:
        vname = v.get("name", "?")
        pp = v.get("prompt_points")
        if not pp:
            blockers.append(f"{vname}: prompt_points not configured")
        elif not ref.resolve(str(pp)).is_file():
            blockers.append(f"{vname}: missing prompt annotation (save it on the Annotate page)")
    seg_done = bool(eval_videos) and all(seg_counts.get(v.get("name", "?"), {}).get("masks", 0) > 0
                                         for v in eval_videos)
    stages.append({
        "key": "segment", "label": "Segment",
        "ready": not blockers and bool(eval_videos),
        "done": seg_done,
        "blockers": blockers,
        "detail": seg_counts,
        "hint": "Generate per-frame masks for each video; videos that already have masks are skipped automatically",
    })

    # ── 2. prepare ──
    material = out_root / "preparation" / "material"
    n_pairs = _count(material, "*_mask.png")
    gen_cfg = ref.repo / "configs" / "data" / f"generated_{ref.name}.py"
    # Already-exported manifest: adding a training video requires an incremental export
    # (train/infer run prepare automatically first)
    frames_of = {str(v.get("name", "?")): str(v.get("frames", "")) for v in videos}
    pending_videos: List[str] = []
    try:
        from tap.stages.prepare import plan_prepare
        prep_plan = plan_prepare(
            material, out_root / "preparation",
            [{"name": n, "frames": frames_of.get(n, "")} for n in train_names],
            gen_cfg.is_file(),
        )
        prepare_done = bool(prep_plan["ready"])
        pending_videos = [str(n) for n in prep_plan["pending"]]
    except ImportError:          # in rare cases tap is not on sys.path, fall back to the old weak check
        prepare_done = n_pairs > 0 and gen_cfg.is_file()
    # prepare only consumes training videos: role=test videos do not enter material/the training set
    train_seg_missing = [n for n in train_names
                         if seg_counts.get(n, {}).get("masks", 0) <= 0]
    train_seg_done = bool(train_names) and not train_seg_missing
    blockers = [] if train_seg_done else [f"Training videos not segmented yet: {', '.join(train_seg_missing)}"]
    stages.append({
        "key": "prepare", "label": "Prepare dataset",
        "ready": train_seg_done,
        "done": prepare_done,
        "blockers": blockers,
        "detail": {"material_pairs": n_pairs, "dataset_config": str(gen_cfg),
                   "dataset_config_exists": gen_cfg.is_file(),
                   "train_videos": train_names,
                   "infer_only_videos": infer_only_names,
                   "pending_videos": pending_videos},
        "hint": "Crop materials, extract backgrounds, synthesize validation pairs, and generate the dataset config; training videos only. "
                "Videos already exported are skipped, so adding a training video only exports the new one"
                + (f" (pending: {', '.join(pending_videos)})" if pending_videos else "")
                + (f" (infer-only: {', '.join(infer_only_names)})" if infer_only_names else ""),
    })

    # ── 3. train ──
    ckpts = sorted(log_dir.glob("version_*/checkpoints/epoch=*.ckpt")) if log_dir.is_dir() else []
    # Imported external inference ckpt (inference.ckpt set to a concrete path): training can be skipped and infer run directly
    ic = ref.raw.get("inference", {}) or {}
    ic_ckpt = str(ic.get("ckpt") or "best").strip()
    external_ckpt = ref.resolve(ic_ckpt) if ic_ckpt and ic_ckpt != "best" else None
    if external_ckpt is not None and not external_ckpt.is_file():
        external_ckpt = None
    blockers = []
    if not (n_pairs > 0 and gen_cfg.is_file()):
        blockers.append("prepare stage is not complete yet")
    if not Path(py_pipeline).is_file():
        blockers.append(f"Pipeline interpreter not found: {py_pipeline}")
    stages.append({
        "key": "train", "label": "Train",
        "ready": not blockers,
        "done": bool(ckpts),
        "blockers": blockers,
        "detail": {"n_ckpts": len(ckpts), "latest": str(ckpts[-1]) if ckpts else None,
                   "log_dir": str(log_dir),
                   "imported_ckpt": str(external_ckpt) if external_ckpt else None},
        "hint": "Training takes a while; if epoch checkpoints already exist, retraining can be skipped"
                + (f" | Imported ckpt is set ({external_ckpt.name}); infer can run directly without training"
                   if external_ckpt else ""),
    })

    # ── 4. infer ──
    legacy_shared = _as_bool(ic.get("shared_template"))
    mode = str(ic.get("shared_template_mode") or "").strip().lower()

    def _pts_key(v: dict) -> str:
        """Which annotation is used for inference: on/off forces it; in auto mode use the single template if the video has a single-template annotation file."""
        if mode == "on" or (not mode and legacy_shared):
            return "shared_template_points"
        if mode == "off":
            return "anchor_points"
        p = v.get("shared_template_points")
        return "shared_template_points" if (p and ref.resolve(str(p)).is_file()) else "anchor_points"

    # Training artifacts or a usable imported external ckpt both mean inference weights are ready (the latter can skip training)
    ckpt_available = bool(ckpts) or external_ckpt is not None
    blockers = [] if ckpt_available else ["train stage is not complete yet (no checkpoint)"]
    inf_counts = {}
    for v in videos:
        vname = v.get("name", "?")
        inf_counts[vname] = (sum(1 for _ in (match_dir / vname).rglob("*_pred.txt"))
                             if (match_dir / vname).is_dir() else 0)
    for v in eval_videos:
        vname = v.get("name", "?")
        pts_key = _pts_key(v)
        ap = v.get(pts_key)
        if not ap:
            blockers.append(f"{vname}: {pts_key} not configured"
                            + (" (single-template mode needs only one annotated animal)" if pts_key == "shared_template_points" else ""))
        elif not ref.resolve(str(ap)).is_file():
            blockers.append(f"{vname}: missing {pts_key} annotation (save it on the Annotate page)")
        if _count(out_root / "segmentation" / vname / "masks", "frame_*_id_*.png") == 0:
            blockers.append(f"{vname}: missing segmentation masks")
    single_note = any(_pts_key(v) == "shared_template_points" for v in eval_videos)

    def _ann_ok(key: str) -> bool:
        return bool(eval_videos) and all(
            bool(v.get(key)) and ref.resolve(str(v.get(key))).is_file()
            for v in eval_videos)

    # The infer stage has two independent buttons: multi-template uses per-ID anchors,
    # single-template uses one animal's template.
    # Report each annotation's readiness separately so button colors/hints are not
    # misjudged by the automatic mode.
    mode_ready = {"multi": _ann_ok("anchor_points"),
                  "single": _ann_ok("shared_template_points")}
    stages.append({
        "key": "infer", "label": "Infer (keypoint propagation)",
        "ready": not blockers,
        "done": bool(eval_videos) and all(inf_counts.get(v.get("name", "?"), 0) > 0
                                          for v in eval_videos),
        "blockers": blockers,
        "detail": {"pred_files": inf_counts, "match_dir": str(match_dir),
                   "shared_template": single_note,
                   "mode_ready": mode_ready,
                   "shared_template_mode": mode or ("on" if legacy_shared else "off"),
                   "ckpt": str(external_ckpt) if external_ckpt else (str(ckpts[-1]) if ckpts else None),
                   "ckpt_source": "imported" if external_ckpt else ("trained" if ckpts else None)},
        "hint": (f"Uses the imported ckpt {external_ckpt.name}; training can be skipped. " if external_ckpt else "")
                + "Pick the button matching your annotation: multi-template uses per-animal anchors "
                  "(Label all animals), single-template uses one animal's template (Label one animal)",
    })

    # ── 5. cycle (optional post-processing) ──
    infer_done = bool(eval_videos) and all(inf_counts.get(v.get("name", "?"), 0) > 0
                                           for v in eval_videos)
    cyc_counts = {}
    for v in videos:
        vname = v.get("name", "?")
        n_cyc = 0
        n_pred = 0
        vdir = match_dir / vname
        if vdir.is_dir():
            n_cyc = sum(1 for _ in vdir.rglob("*_cycle.txt"))
            n_pred = sum(1 for _ in vdir.rglob("*_pred.txt"))
        cyc_counts[vname] = {"cycle_files": n_cyc, "pred_files": n_pred}
    cyc_on = _as_bool(ic.get("cycle_check", True))
    stages.append({
        "key": "cycle", "label": "Occlusion check (cycle consistency)",
        "enabled": cyc_on,
        "ready": infer_done,
        "done": infer_done and all(cyc_counts.get(v.get("name", "?"), {}).get("cycle_files", -1)
                                   >= cyc_counts.get(v.get("name", "?"), {}).get("pred_files", 0) > 0
                                   for v in eval_videos),
        "blockers": [] if infer_done else ["infer stage is not complete yet"],
        "detail": cyc_counts,
        "hint": ("Disabled in Settings (inference.cycle_check=false); inference will skip the occlusion check"
                 if not cyc_on else
                 "Occlusion check runs automatically at the end of the infer job (after smoothing); points with a large back-projection distance are marked occluded and drawn hollow in visualizations"),
    })

    # ── 6. smooth (runs automatically after inference, written separately to <video>_smooth) ──
    sm_counts = {}
    for v in videos:
        vname = v.get("name", "?")
        sdir = match_dir / f"{vname}_smooth"
        n_sm = sum(1 for _ in sdir.rglob("*_pred.txt")) if sdir.is_dir() else 0
        sm_counts[vname] = {"smooth_files": n_sm, "pred_files": inf_counts.get(vname, 0)}
    stages.append({
        "key": "smooth", "label": "Trajectory smoothing",
        "ready": infer_done,
        "done": infer_done and all(sm_counts.get(v.get("name", "?"), {}).get("smooth_files", -1)
                                   >= sm_counts.get(v.get("name", "?"), {}).get("pred_files", 0) > 0
                                   for v in eval_videos),
        "blockers": [] if infer_done else ["infer stage is not complete yet"],
        "detail": sm_counts,
        "hint": "Runs automatically after inference (infer job includes it); writes match/<video>_smooth "
                "with despike/adaptive Gaussian time smoothing (chain spatial smoothing is off by default "
                "and can be enabled via postprocess.spatial_smooth), leaving raw predictions untouched",
    })

    # ── Currently running job ──
    jm = get_job_manager()
    active = jm.active_for(project)
    for s in stages:
        s["active_job"] = None
    if active is not None:
        jm.refresh_progress(active)
        for s in stages:
            if s["key"] == active.stage or active.stage == "all":
                s["active_job"] = active.id

    return {
        "project": project,
        "dataset_name": ref.name,
        "repo_root": str(ref.repo),
        "outputs_root": str(out_root),
        "python": py_pipeline,
        "stages": stages,
        "active_job": active.to_dict() if active else None,
    }


_TB_READER = Path(__file__).resolve().parent.parent / "tb_reader.py"


@router.get("/{project}/train_curve")
def train_curve(project: str):
    """Read the scalar metrics under logs/tb_logs/<name>/version_*/events and return them so the frontend can plot.

    The web service's own python has no tensorboard, so tb_reader.py is executed via
    subprocess with pipeline_python; it parses tfevents and writes the result as JSON
    (a temp file), printing a progress line per run while parsing so the frontend can
    show a progress bar.
    """
    ref = load_project(project)
    log_dir = ref.log_dir
    if not log_dir.is_dir():
        return {"runs": [], "log_dir": str(log_dir), "error": "log_dir not found (training has not started yet)"}

    py = ref.python() or pipeline_python()
    if not Path(py).is_file():
        raise HTTPException(500, f"pipeline python not found: {py}")

    # Large events files (val images written into tfevents, up to ~1GB) take ~100s to
    # parse the first time; tb_reader has an on-disk cache, so repeat visits take
    # milliseconds. The second argument is the re-parse interval during training.
    task_key = f"{project}:tb"
    start_task(task_key, "Parsing training logs (~1 min on first run)")
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"

    def _parse_tb_progress(line: str):
        m = _TB_PROGRESS_RE.match(line.strip())
        if not m:
            return None
        return int(m.group(2)), int(m.group(3)), m.group(1)

    try:
        with tempfile.TemporaryDirectory() as td:
            out_json = Path(td) / "curves.json"
            try:
                rc, raw = run_with_progress(
                    [py, str(_TB_READER), str(log_dir), "300", str(out_json)],
                    task_key, env=env, timeout=600.0, parse=_parse_tb_progress,
                )
            except subprocess.TimeoutExpired:
                finish_task(task_key, False, "timeout")
                raise HTTPException(504, "Timed out parsing tfevents (600s)")

            if rc != 0:
                finish_task(task_key, False, raw[-300:])
                raise HTTPException(500, f"tb_reader failed: {raw[-500:]}")
            if not out_json.is_file():
                finish_task(task_key, False, "no output")
                raise HTTPException(500, f"tb_reader produced no output; tail: {raw[-300:]}")
            try:
                data = json.loads(out_json.read_text(encoding="utf-8"))
            except json.JSONDecodeError as e:
                finish_task(task_key, False, "invalid json")
                raise HTTPException(500, f"tb_reader output is not valid JSON: {e}; tail: {raw[-300:]}")
    except HTTPException:
        raise
    except Exception as e:
        finish_task(task_key, False, repr(e))
        raise

    finish_task(task_key, True)
    data["log_dir"] = str(log_dir)
    return data


def _parse_ids(raw_cfg: Dict[str, Any]) -> List[int]:
    """Get the id list from project.yaml: dataset.ids or dataset.id_list."""
    ds = raw_cfg.get("dataset", {}) or {}
    ids = ds.get("ids") or ds.get("id_list")
    if isinstance(ids, list):
        return [int(x) for x in ids]
    if isinstance(ids, (str, int)):
        return [int(ids)]
    # Fallback: scan the segmentation.masks naming
    return []


def _frame_offset(frames_dir: Path) -> int:
    """Consistent with inference's _frame_number_offset."""
    nums: List[int] = []
    for p in Path(frames_dir).iterdir():
        if not p.is_file():
            continue
        ext = p.suffix.lower()
        if ext not in (".png", ".jpg", ".jpeg", ".bmp"):
            continue
        m = re.fullmatch(r"0*(\d+)", p.stem)
        if m:
            nums.append(int(m.group(1)))
    return min(nums) if nums else 0


@router.post("/{project}/suggest_anchor")
def suggest_anchor(project: str, body: Dict[str, Any]):
    """AI-recommended starting anchor frame for inference (runs asynchronously; geom results are cached on disk).

    body:
      video: str  — video name (dataset.videos[*].name)
      method: "geom" | "dense"  — anchor selection method; default "geom"
      top_n: int  — how many frames to return; default 5
      gpu_id: str  — which GPU the dense mode uses; default "0"
      refresh: bool  — geom ignores the cache and recomputes; default false

    Returns:
      - 200: cache hit, with recommendations directly (in descending score order);
      - 202: {state:"running", task_key}, computing in the background; the recommendation
        list is in the `result` of the done snapshot at
        /api/tasks/progress?key=<task_key>.
    """
    ref = load_project(project)
    vname = body.get("video")
    if not vname:
        raise HTTPException(400, "video is required")

    ds = ref.raw.get("dataset") or {}
    videos = ds.get("videos") or (ds.get("train_videos") or []) + (ds.get("test_videos") or [])
    video_cfg = None
    for v in videos:
        if v.get("name") == vname:
            video_cfg = v; break
    if video_cfg is None:
        raise HTTPException(404, f"Video not found: {vname}")

    frames_dir = ref.resolve(str(video_cfg.get("frames", "")))
    if not frames_dir.is_dir():
        raise HTTPException(404, f"Frames directory not found: {frames_dir}")

    masks_dir = ref.out / "segmentation" / vname / "masks"
    # Compatible with masks_swapfix (use it first if it exists and is newer than masks)
    masks_swap = ref.out / "segmentation" / vname / "masks_swapfix"
    if masks_swap.is_dir() and (not masks_dir.is_dir() or masks_swap.stat().st_mtime > masks_dir.stat().st_mtime):
        masks_dir = masks_swap

    if not masks_dir.is_dir() or not any(masks_dir.glob("frame_*_id_*.png")):
        raise HTTPException(404, f"Missing segmentation artifacts: {ref.out / 'segmentation' / vname}")

    ids = _parse_ids(ref.raw)
    if not ids:
        # Fallback: scan the ids from the masks
        seen = set()
        for f in masks_dir.glob("frame_*_id_*.png"):
            m = re.match(r"frame_\d+_id_(\d+)\.png", f.name)
            if m:
                seen.add(int(m.group(1)))
        ids = sorted(seen)
    if not ids:
        raise HTTPException(400, "Could not determine any ID")

    frame_off = _frame_offset(frames_dir)
    top_n = int(body.get("top_n") or 5)
    method = str(body.get("method") or "geom").strip().lower()

    # Anchor selection is a minutes-scale computation (a full geom pass over a large
    # dataset takes a dozen-plus minutes), so the HTTP request must not block on it:
    # submit it to a background thread and return 202 + task_key immediately; the
    # frontend polls /api/tasks/progress, and the completed snapshot carries `result`
    # (the recommendation list). geom results are additionally cached to disk by
    # "frames dir / masks dir mtime + IDs", so repeated clicks over the same
    # segmentation artifacts hit the cache directly.
    task_key = f"{project}:anchor"

    if method == "geom":
        cache_path = ref.out / ".cache" / f"anchor_geom_{vname}.json"
        sig = geom_cache_signature(frames_dir, masks_dir, ids)
        cached = None if body.get("refresh") else load_geom_cache(cache_path, sig)
        if cached is not None:
            return {
                "video": vname, "method": method, "ids": ids,
                "frame_index_offset": frame_off,
                "frames_dir": str(frames_dir), "masks_dir": str(masks_dir),
                "recommendations": top_entries(cached, top_n),
                "cached": True,
            }

        def _work() -> None:
            ok, err, result = True, None, []
            try:
                rows = compute_geom_rows(
                    frames_dir, masks_dir, ids,
                    progress=lambda label, cur, total: update_task(
                        task_key, cur=cur, total=total, label=label),
                )
                save_geom_cache(cache_path, sig, rows)
                result = top_entries(rows, top_n)
            except Exception as e:          # a background thread must not raise into the request
                ok, err = False, repr(e)
            finally:
                with _ANCHOR_LOCK:
                    _ANCHOR_RUNNING.pop(task_key, None)
                finish_task(task_key, ok, err, result=result)

        sig_key = json.dumps(sig, sort_keys=True)

    elif method == "dense":
        # dense needs a ckpt and a model config (these checks run on the request thread so errors return immediately)
        ckpts = sorted(ref.log_dir.glob("version_*/checkpoints/epoch=*.ckpt")) if ref.log_dir.is_dir() else []
        if not ckpts:
            raise HTTPException(400, "dense mode requires a trained ckpt, but none was found under log_dir")
        training = ref.raw.get("training") or {}
        backbone = str(training.get("backbone") or "repvgg").strip().lower()
        # dense only uses backbone weights for whole-image matching, so it must use the
        # plain config without keypoint constraints, otherwise the sparse/constrained
        # matcher produces no matches at all with empty keypoints
        cfg_name = "eloftr_full_hrnet" if backbone.startswith("hrnet") else "eloftr_full"
        cfg_path = _REPO_ROOT / "configs" / "loftr" / f"{cfg_name}.py"
        if not cfg_path.is_file():
            raise HTTPException(404, f"Model config not found: {cfg_path}")
        ckpt_path = ckpts[-1]
        gpu = str(body.get("gpu_id") or "0")
        # dense depends on torch, which the web service environment usually lacks, so it runs in the pipeline environment as a subprocess
        py = ref.python() or pipeline_python()
        if not py:
            raise HTTPException(500, "pipeline python not found; set TAP_PYTHON")
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = gpu
        env["PYTHONUNBUFFERED"] = "1"

        def _work() -> None:
            ok, err, result = True, None, []
            try:
                with tempfile.TemporaryDirectory() as td:
                    out_json = Path(td) / "dense.json"
                    cmd = [
                        py, str(_REPO_ROOT / "tap_web" / "backend" / "anchor_select.py"),
                        "--frames-dir", str(frames_dir),
                        "--masks-dir", str(masks_dir),
                        "--ids", ",".join(str(i) for i in ids),
                        "--cfg", str(cfg_path),
                        "--ckpt", str(ckpt_path),
                        "--top-n", str(top_n),
                        "--device", "cuda",
                        "--out", str(out_json),
                    ]
                    try:
                        # The subprocess prints "[anchor] stage cur/total" per line, used for the frontend progress bar
                        rc, raw = run_with_progress(
                            cmd, task_key, env=env, timeout=1800.0,
                            parse=_parse_anchor_progress,
                        )
                    except subprocess.TimeoutExpired:
                        raise RuntimeError("dense anchor select timed out after 1800s")
                    if rc != 0 or not out_json.is_file():
                        if "No module named 'torch'" in raw:
                            raise RuntimeError(
                                f"dense mode needs torch, but the pipeline interpreter ({py}) has none; "
                                "start the web service with TAP_PYTHON pointing to the eloftr_sam3 env, "
                                "or set web.python in project.yaml")
                        tail = raw.strip().splitlines()[-6:]
                        raise RuntimeError("dense anchor select failed: " + " | ".join(tail))
                    result = json.loads(out_json.read_text(encoding="utf-8")).get("rows", [])
            except Exception as e:
                ok, err = False, str(e)
            finally:
                with _ANCHOR_LOCK:
                    _ANCHOR_RUNNING.pop(task_key, None)
                finish_task(task_key, ok, err, result=result)

        sig_key = json.dumps({
            "method": "dense", "video": vname, "ids": ids,
            "top_n": top_n, "gpu": gpu, "masks_dir": str(masks_dir),
        }, sort_keys=True)

    else:
        raise HTTPException(400, f"Unknown method: {method} (available: geom / dense)")

    # Only one anchor selection task per project at a time; an identical request (double click) reuses the running one
    with _ANCHOR_LOCK:
        running = _ANCHOR_RUNNING.get(task_key)
        if running is not None and running != sig_key:
            raise HTTPException(
                409, "Another anchor selection is already running for this project; wait for it to finish")
        started = running is None
        if started:
            _ANCHOR_RUNNING[task_key] = sig_key

    if started:
        start_task(task_key, "Preparing…", video=vname, method=method)
        threading.Thread(target=_work, name=f"tap-anchor-{project}", daemon=True).start()

    return JSONResponse(status_code=202, content={
        "state": "running", "task_key": task_key, "video": vname, "method": method})


@router.post("/{project}/discover_instances")
def discover_instances(project: str, body: Dict[str, Any]):
    """Automatically discover similar instances in a single frame.

    Uses one animal's sample box as a visual prompt: prefer the bounding box of an
    existing segmentation mask; when there is no mask, first segment the sample animal
    from the annotated points and take its bounding box.
    SAM3 then produces, in one forward pass, the masks, scores and representative
    points of all similar individuals in this frame.
    The animal count is decided by the mode of the detection results, and dataset.ids
    is synced to 1..N.
    These are only candidates and no annotation file is written; prompt_points is
    written by the normal save flow only after the frontend confirms.

    body:
      video: str        — video name
      frame: int        — 0-based logical frame number (= index after sorting the frames directory)
      source_id: int    — which ID's mask to use as the sample (when this frame has segmentation artifacts)
      points: [[x,y]]   — when there is no mask, first segment the sample animal from these points
      conf_thr: float   — confidence threshold, default 0.5
      min_area: int     — discard masks smaller than this, default 50
      gpu_id: str       — which GPU to run on, default "0"
    """
    ref = load_project(project)
    vname = body.get("video")
    if not vname:
        raise HTTPException(400, "video is required")
    frame = int(body.get("frame") or 0)

    ds = ref.raw.get("dataset") or {}
    videos = ds.get("videos") or (ds.get("train_videos") or []) + (ds.get("test_videos") or [])
    video_cfg = next((v for v in videos if v.get("name") == vname), None)
    if video_cfg is None:
        raise HTTPException(404, f"Video not found: {vname}")
    frames_dir = ref.resolve(str(video_cfg.get("frames", "")))
    if not frames_dir.is_dir():
        raise HTTPException(404, f"Frames directory not found: {frames_dir}")

    # The mask is only a sample source; when absent the worker first segments the sample animal from the annotated points
    masks_dir = ref.out / "segmentation" / vname / "masks"
    swap = ref.out / "segmentation" / vname / "masks_swapfix"
    if swap.is_dir() and (not masks_dir.is_dir() or swap.stat().st_mtime > masks_dir.stat().st_mtime):
        masks_dir = swap

    overlay = ref.out / "discover" / f"{vname}_f{frame:06d}.png"
    payload = {
        "frames_dir": str(frames_dir),
        "frame": frame,
        "masks_dir": str(masks_dir) if masks_dir.is_dir() else None,
        "source_id": body.get("source_id"),
        "points": body.get("points") or None,
        "conf_thr": float(body.get("conf_thr") or 0.5),
        "min_area": int(body.get("min_area") or 50),
        "overlay_out": str(overlay),
    }
    gpu = str(body.get("gpu_id") or "0")
    ckpt = _project_sam3_ckpt(ref, project)
    try:
        res = get_worker(pipeline_python(), gpu, str(ckpt)).request(payload)
    except TimeoutError as e:
        raise HTTPException(504, str(e))
    except Exception as e:  # the worker crashed: include the log path to ease debugging
        raise HTTPException(500, f"Auto-discovery failed: {type(e).__name__}: {e}")
    if not res.get("ok"):
        raise HTTPException(500, f"Auto-discovery failed: {res.get('error')}")

    res["preview_url"] = f"/api/pipeline/{project}/discover_preview/{vname}/{frame}"
    return res


@router.get("/{project}/discover_preview/{video}/{frame}")
def discover_preview(project: str, video: str, frame: int):
    """Return the auto-discovered overlay preview image (mask coloring + numbering)."""
    if Path(video).name != video:
        raise HTTPException(400, "Invalid video name")
    ref = load_project(project)
    p = ref.out / "discover" / f"{video}_f{frame:06d}.png"
    if not p.is_file():
        raise HTTPException(404, "Preview image not found")
    return FileResponse(str(p), media_type="image/png")


@router.get("/{project}/auto_seed_progress")
def auto_seed_progress(project: str):
    """Live progress of auto segmentation (the frontend polls every 0.7s; no GPU needed)."""
    return _get_seed_progress(project)


@router.post("/{project}/auto_seed")
def auto_seed(project: str, body: Dict[str, Any]):
    """One-click auto segmentation: let a text prompt pick the wording automatically + pick frames + generate seed points, written straight into prompt_points.

    body (all optional):
      video: str        — video name
      n_ids: int        — number of animals; default 0 (decided automatically by the mode of the detection results, not preset)
      prompt: str       — fixed prompt; default "auto" (chosen automatically)
      min_score: float  — lower bound on instance score, default 0.4
      max_frames: int   — maximum number of frames to scan, default 25
      gpu_id: str       — default "0"
    """
    from .annotate import save_annotation

    ref = load_project(project)
    vname = body.get("video")
    if not vname:
        raise HTTPException(400, "video is required")
    ds = ref.raw.get("dataset") or {}
    videos = ds.get("videos") or (ds.get("train_videos") or []) + (ds.get("test_videos") or [])
    video_cfg = next((v for v in videos if v.get("name") == vname), None)
    if video_cfg is None:
        raise HTTPException(404, f"Video not found: {vname}")
    frames_dir = ref.resolve(str(video_cfg.get("frames", "")))
    if not frames_dir.is_dir():
        raise HTTPException(404, f"Frames directory not found: {frames_dir}")

    n_ids = int(body.get("n_ids") or 0)   # 0 = decided by the detection results, project dataset.ids is not read
    overlay = ref.out / "discover" / f"{vname}_auto_seed.png"
    payload = {
        "action": "auto_seed",
        "frames_dir": str(frames_dir),
        "n_ids": n_ids,
        "prompt": (body.get("prompt") or "auto"),
        "min_score": float(body.get("min_score") or 0.4),
        "max_frames": int(body.get("max_frames") or 25),
        "overlay_out": str(overlay),
    }
    gpu = str(body.get("gpu_id") or "0")
    ckpt = _project_sam3_ckpt(ref, project)

    def _on_progress(p):
        _set_seed_progress(project, pct=float(p.get("pct") or 0),
                           label=str(p.get("label") or ""))

    _set_seed_progress(project, running=True, done=False, error=None,
                       pct=0, label="Starting worker and loading model (first run may take 1–2 min)")
    try:
        res = get_worker(pipeline_python(), gpu, str(ckpt)).request(
            payload, timeout=900, on_progress=_on_progress)
    except TimeoutError as e:
        _set_seed_progress(project, running=False, done=True, error=str(e),
                           label="Auto segmentation timed out")
        raise HTTPException(504, str(e))
    except Exception as e:
        _set_seed_progress(project, running=False, done=True, error=str(e),
                           label="Auto segmentation failed")
        raise HTTPException(500, f"Auto-seed failed: {type(e).__name__}: {e}")
    if not res.get("ok"):
        _set_seed_progress(project, running=False, done=True,
                           error=str(res.get("error")),
                           label="Auto segmentation failed")
        raise HTTPException(500, f"Auto-seed failed: {res.get('error')}")
    _set_seed_progress(project, running=False, done=True, pct=100,
                       label="Auto segmentation complete")

    ann = {"ann_frame_idx": int(res["ann_frame_idx"]), "id_points": res["id_points"]}
    save_annotation(project, "video", vname, "prompt_points", ann)

    # The animal count is decided by detection: only the "current video" ids are updated,
    # and the project-level dataset.ids is the union of all videos' ids.
    # Different videos may have different individual counts, so the current video's 1..N
    # must not overwrite the whole project.
    import yaml
    new_ids = list(range(1, int(res["n_ids"]) + 1))
    try:
        cfg = yaml.safe_load(ref.cfg_path.read_text()) or {}
        ds = cfg.setdefault("dataset", {})
        videos = ds.get("videos") or (ds.get("train_videos") or []) + (ds.get("test_videos") or [])
        videos = [vv for vv in videos if isinstance(vv, dict)]
        touched = False
        for vv in videos:
            if vv.get("name") == vname:
                vv["ids"] = list(new_ids)
                touched = True
        all_ids = sorted({int(i) for vv in videos for i in (vv.get("ids") or [])})
        if touched and all_ids:
            ds["ids"] = all_ids          # only a fallback for legacy code; each video's own ids are authoritative
        elif not videos:
            ds["ids"] = new_ids          # keep the original behavior for very old projects without a videos list
        ref.cfg_path.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False))
        res["synced_ids"] = new_ids
    except Exception as e:
        extra = f" (but syncing video ids failed: {e})"
        res["warning"] = (res.get("warning") or "") + extra

    res["preview_url"] = f"/api/pipeline/{project}/auto_seed_preview/{vname}"
    return res


@router.get("/{project}/auto_seed_preview/{video}")
def auto_seed_preview(project: str, video: str):
    if Path(video).name != video:
        raise HTTPException(400, "Invalid video name")
    ref = load_project(project)
    p = ref.out / "discover" / f"{video}_auto_seed.png"
    if not p.is_file():
        raise HTTPException(404, "Preview image not found")
    return FileResponse(str(p), media_type="image/png")
