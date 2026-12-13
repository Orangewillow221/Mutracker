"""流水线状态：每个阶段的就绪/完成情况、阻塞原因、产物统计。

GUI 的「运行」页据此决定按钮是否可用，并把缺什么直接告诉用户。

项目可以通过 project.yaml 的 `web.repo_root` 绑定到另一个工作仓库，
此时产物、训练日志、生成的数据集配置都按那个仓库解析。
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

# 选锚后台任务：task_key（"<project>:anchor"）→ 正在运行的参数签名。
# 同一个项目同时只跑一个；参数完全相同的重复请求直接复用。
_ANCHOR_LOCK = threading.Lock()
_ANCHOR_RUNNING: Dict[str, str] = {}

# 自动分割进度：project → {running, done, pct, label, error}
# 请求本身是同步阻塞的，前端另开轮询读取这里的实时进度。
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

# dense 选锚子进程的进度行（anchor_select.py 写到 stderr）：
#   "[anchor] GPU 匹配打分 12/30"
_ANCHOR_PROGRESS_RE = re.compile(r"^\[anchor\]\s+(.+?)\s+(\d+)/(\d+)\s*$")


def _parse_anchor_progress(line: str):
    m = _ANCHOR_PROGRESS_RE.match(line.strip())
    if not m:
        return None
    return int(m.group(2)), int(m.group(3)), m.group(1)


# tb_reader 的进度行："[tb] 解析 version_0 0/2"
_TB_PROGRESS_RE = re.compile(r"^\[tb\]\s+(.+?)\s+(\d+)/(\d+)\s*$")

_REPO_ROOT = Path(__file__).resolve().parents[3]


def _as_bool(v, default: bool = False) -> bool:
    """YAML 开关可能是 true / "true" / 1 / "no" 等写法。"""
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


# 删除某阶段产物时，需要一并清除哪些阶段的完成标记。
# 标记不清的话，重跑上游后下游会被「已完成」静默跳过，用的是旧数据。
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
    """解析当前项目设置里的 SAM3 权重路径（与「运行分割」同一来源）。

    路径不存在时直接抛 400——和分割阶段的 blocker 行为一致，
    不会悄悄换成别的权重，保证自动发现用的权重跟分割完全相同。
    """
    seg_cfg = ref.raw.get("segmentation") or {}
    ckpt = ref.resolve(str(seg_cfg.get("sam3_ckpt", "checkpoints/sam3.pt")))
    if not ckpt.is_file():
        raise HTTPException(400,
            f"项目 {project} 的 SAM3 权重不存在: {ckpt}\n"
            f"  请到设置页「分割 SAM3 权重」修正路径，"
            f"或下载: hf download facebook/sam3 sam3.pt --local-dir checkpoints")
    return ckpt


def _video_names(ref) -> List[str]:
    ds = ref.raw.get("dataset", {}) or {}
    videos = ds.get("videos") or (ds.get("train_videos") or []) + (ds.get("test_videos") or [])
    return [str(v.get("name")) for v in videos if v.get("name")]


def _prepare_targets(ref) -> List[Path]:
    """prepare 的全部产物：素材/验证集/背景/清单 + 自动生成的数据集配置。

    prepare 是按整个训练集生成的，任一视频的 mask 变化都会影响它，
    因此清空 segment 时需要整目录删除，不能只删某个视频。
    """
    return [
        ref.out / "preparation",
        ref.repo / "configs" / "data" / f"generated_{ref.name}.py",
    ]


def _has_stage_artifacts(ref, stage: str) -> bool:
    """该阶段是否还剩任何视频的产物（按视频清空后据此决定要不要清完成标记）。"""
    if stage == "segment":
        seg = ref.out / "segmentation"
        return seg.is_dir() and any(seg.glob("*/masks*/frame_*.png"))
    if stage == "infer":
        # <video>_smooth 是平滑产物，不算 infer 的产物（否则清空后标记永远清不掉）
        return ref.match_dir.is_dir() and any(
            p.is_dir() and not p.name.endswith("_smooth") for p in ref.match_dir.iterdir())
    if stage == "cycle":
        return ref.match_dir.is_dir() and any(ref.match_dir.glob("*/*_cycle.txt"))
    if stage == "smooth":
        return ref.match_dir.is_dir() and any(ref.match_dir.glob("*_smooth"))
    return True


def _clear_one_video(ref, stage: str, vname: str) -> Dict[str, Any]:
    """只删某个视频在该阶段的产物，其他视频原样保留。"""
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
        # mask 变了，整个 prepare 数据集都失效（按训练集整体生成，无法只删单视频）
        targets.extend(_prepare_targets(ref))
    elif stage == "infer":
        targets.append(ref.match_dir / vname)
        # 原始预测删了，基于它生成的平滑产物也一并失效（<vname>_smooth 若本身是
        # 另一个视频目录则不能碰）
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
                    409, f"{vname} 的平滑目录名 {out} 与另一个视频重名，拒绝删除；请先重命名视频")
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

    # 只有该阶段所有视频都没产物了才清标记，否则其他视频的完成状态会丢。
    # segment 例外：单视频清理后该视频必须重分割，且 prepare 产物已整目录删除，
    # 所以 segment/prepare/train 的完成标记都要失效。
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
    """删除某阶段的产物，使其可以重跑。

    只删除该阶段自己的产物 + 相关完成标记；下游产物保留不动，
    但下游的 .done 标记会被清掉，避免重跑上游后下游被静默跳过。

    传 video 时只删这个视频的产物（分割 / 推理 / 遮挡），其他视频不受影响。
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
        # 分割产物没了，prepare 数据集必须一起重建
        targets.extend(_prepare_targets(ref))
    elif stage == "prepare":
        targets.extend(_prepare_targets(ref))
    elif stage == "train":
        targets.append(ref.log_dir)
    elif stage == "infer":
        targets.append(ref.match_dir)
        targets.append(ref.out / "rendered")
    elif stage == "cycle":
        # 只删遮挡 sidecar，绝不碰 pred/mconf
        n = 0
        for f in ref.match_dir.rglob("*_cycle.txt"):
            f.unlink()
            n += 1
        return {"stage": stage, "deleted": [f"{n} *_cycle.txt files"], "cleared_markers": [],
                "freed_mb": 0}
    elif stage == "smooth":
        # 跳过与现有视频同名的目录：那可能是另一个视频的预测目录而不是平滑产物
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
    """开关「单模型、多实例」推理：所有形态相同的动物只标一只。

    开启后会顺带把每个视频的 shared_template_points 默认路径写进 project.yaml，
    用户只要去标注页「单模板」板块标一只即可。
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
    """videos 传视频名（逗号分隔）时，只按这些视频判断「未就绪」，
    这样在前端只勾选一部分视频运行时不会被其他视频的缺失标注挡住。
    """
    videos_param = videos
    ref = load_project(project)
    raw = ref.raw
    ds = raw.get("dataset", {}) or {}
    out_root = ref.out

    # 统一视频列表：优先 videos；旧 yaml 只有 train+test 时合并
    all_videos = ds.get("videos") or ds.get("train_videos", []) + ds.get("test_videos", [])
    videos = all_videos
    sel = {s.strip() for s in (videos_param or "").split(",") if s.strip()}
    eval_videos = [v for v in all_videos if v.get("name") in sel] if sel else all_videos
    # 训练集只包含 role=train 的视频；role=test 的视频只分割 + 推理
    if ds.get("videos"):
        train_names = [v.get("name", "?") for v in videos
                       if str(v.get("role") or "train").strip().lower() == "train"]
    else:
        train_names = [v.get("name", "?") for v in (ds.get("train_videos") or [])]
    if not train_names:                       # 没有标记 train 时退回全部（兼容老配置）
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
    # 只对本次选中的视频判断就绪/完成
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
    # 已导出清单：新增训练视频后 prepare 需要补导（train/infer 会自动先跑 prepare）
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
    except ImportError:          # 极端情况下 tap 不在 sys.path，退回旧的弱判断
        prepare_done = n_pairs > 0 and gen_cfg.is_file()
    # prepare 只吃训练视频：role=test 的视频不进 material/训练集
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
    # 已导入的外部推理 ckpt（inference.ckpt 填具体路径）：可跳过训练直接推理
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
        """推理用哪份标注：on/off 强制；auto 时该视频有单模板标注文件就用单模板。"""
        if mode == "on" or (not mode and legacy_shared):
            return "shared_template_points"
        if mode == "off":
            return "anchor_points"
        p = v.get("shared_template_points")
        return "shared_template_points" if (p and ref.resolve(str(p)).is_file()) else "anchor_points"

    # 有训练产物，或已导入可用的外部 ckpt，都算推理权重就绪（后者可跳过训练）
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

    # 推理阶段有两个独立按钮：多模板用逐 ID anchor，单模板用单只动物模板。
    # 分开报告各自的标注就绪情况，避免按钮颜色/提示按自动模式误判。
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

    # ── 5. cycle（可选后处理）──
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

    # ── 6. smooth（推理后自动执行，另写 <video>_smooth）──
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

    # ── 运行中的任务 ──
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
    """读取 logs/tb_logs/<name>/version_*/events 下的 scalar 指标，返回给前端画图。

    Web 服务自身 python 没装 tensorboard，所以通过 subprocess 调 pipeline_python
    执行 tb_reader.py，由它解析 tfevents 并把结果写成 JSON（临时文件），
    解析期间逐 run 打进度行，供前端显示进度条。
    """
    ref = load_project(project)
    log_dir = ref.log_dir
    if not log_dir.is_dir():
        return {"runs": [], "log_dir": str(log_dir), "error": "log_dir not found (training has not started yet)"}

    py = ref.python() or pipeline_python()
    if not Path(py).is_file():
        raise HTTPException(500, f"pipeline python not found: {py}")

    # 大 events 文件（val 图像写进 tfevents，可达 ~1GB）首次解析要 100s 级；
    # tb_reader 内部有磁盘缓存，重复访问毫秒级。第二个参数为训练中的重解析间隔。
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
    """从 project.yaml 拿 id 列表：dataset.ids 或 dataset.id_list。"""
    ds = raw_cfg.get("dataset", {}) or {}
    ids = ds.get("ids") or ds.get("id_list")
    if isinstance(ids, list):
        return [int(x) for x in ids]
    if isinstance(ids, (str, int)):
        return [int(ids)]
    # 兜底：从 segmentation.masks 命名里扫一下
    return []


def _frame_offset(frames_dir: Path) -> int:
    """和 inference 的 _frame_number_offset 一致。"""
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
    """AI 推荐推理起始锚帧（异步执行，geom 结果带磁盘缓存）。

    body:
      video: str  — 视频名（dataset.videos[*].name）
      method: "geom" | "dense"  — 选锚方法；默认 "geom"
      top_n: int  — 返回前几帧；默认 5
      gpu_id: str  — dense 模式用哪张卡；默认 "0"
      refresh: bool  — geom 忽略缓存重算；默认 false

    返回：
      - 200：命中缓存，直接带 recommendations（按 score 降序）；
      - 202：{state:"running", task_key}，后台计算中；推荐列表在
        /api/tasks/progress?key=<task_key> 的 done 快照的 result 里。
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
    # 兼容 masks_swapfix（如果存在且比 masks 新就优先用它）
    masks_swap = ref.out / "segmentation" / vname / "masks_swapfix"
    if masks_swap.is_dir() and (not masks_dir.is_dir() or masks_swap.stat().st_mtime > masks_dir.stat().st_mtime):
        masks_dir = masks_swap

    if not masks_dir.is_dir() or not any(masks_dir.glob("frame_*_id_*.png")):
        raise HTTPException(404, f"Missing segmentation artifacts: {ref.out / 'segmentation' / vname}")

    ids = _parse_ids(ref.raw)
    if not ids:
        # 兜底：从 masks 里扫 id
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

    # 选锚是分钟级计算（大数据集全量 geom 要十几分钟），不能让 HTTP 请求死等：
    # 提交到后台线程后立即返回 202 + task_key，前端轮询 /api/tasks/progress，
    # 完成后的快照里带 result（推荐列表）。geom 结果另按「帧目录/mask 目录 mtime
    # + ID」缓存到磁盘，同一份分割产物下重复点击直接命中。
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
            except Exception as e:          # 后台线程不能把异常抛给请求
                ok, err = False, repr(e)
            finally:
                with _ANCHOR_LOCK:
                    _ANCHOR_RUNNING.pop(task_key, None)
                finish_task(task_key, ok, err, result=result)

        sig_key = json.dumps(sig, sort_keys=True)

    elif method == "dense":
        # dense 需要 ckpt 和 model config（这些校验放请求线程，能立刻返回错误）
        ckpts = sorted(ref.log_dir.glob("version_*/checkpoints/epoch=*.ckpt")) if ref.log_dir.is_dir() else []
        if not ckpts:
            raise HTTPException(400, "dense mode requires a trained ckpt, but none was found under log_dir")
        training = ref.raw.get("training") or {}
        backbone = str(training.get("backbone") or "repvgg").strip().lower()
        # dense 只用 backbone 权重做全图匹配，必须用不带关键点约束的 plain config，
        # 否则稀疏/约束匹配器在空 keypoints 下不会产生任何匹配
        cfg_name = "eloftr_full_hrnet" if backbone.startswith("hrnet") else "eloftr_full"
        cfg_path = _REPO_ROOT / "configs" / "loftr" / f"{cfg_name}.py"
        if not cfg_path.is_file():
            raise HTTPException(404, f"Model config not found: {cfg_path}")
        ckpt_path = ckpts[-1]
        gpu = str(body.get("gpu_id") or "0")
        # dense 依赖 torch，Web 服务所在环境通常没有，改在流水线环境以子进程执行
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
                        # 子进程逐行输出 "[anchor] 阶段 cur/total"，用于前端进度条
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

    # 同项目同时只允许一个选锚任务；完全相同的请求（连点）复用正在跑的那次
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
    """单帧自动发现同类实例。

    用一只动物的样例框作为 visual prompt：优先取已有分割 mask 的外接框；
    没有 mask 时先由标注点分割出样例动物，再取它的外接框。
    让 SAM3 一次前向给出这一帧上所有同类个体的掩码、分数和代表点。
    动物数量由检出结果的众数决定，并把 dataset.ids 同步成 1..N。
    只是候选，不写任何标注文件；前端确认后才由常规保存流程写入 prompt_points。

    body:
      video: str        — 视频名
      frame: int        — 0 起逻辑帧号（= 帧目录排序后的下标）
      source_id: int    — 用哪个 ID 的 mask 当样例（该帧有分割产物时）
      points: [[x,y]]   — 没有 mask 时，先由这些点分割出样例动物
      conf_thr: float   — 置信度阈值，默认 0.5
      min_area: int     — 丢弃过小掩码，默认 50
      gpu_id: str       — 跑在哪张卡，默认 "0"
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

    # mask 只作为样例来源；没有时由 worker 先用标注点分割样例动物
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
    except Exception as e:  # worker 崩了：把日志路径带上便于排查
        raise HTTPException(500, f"Auto-discovery failed: {type(e).__name__}: {e}")
    if not res.get("ok"):
        raise HTTPException(500, f"Auto-discovery failed: {res.get('error')}")

    res["preview_url"] = f"/api/pipeline/{project}/discover_preview/{vname}/{frame}"
    return res


@router.get("/{project}/discover_preview/{video}/{frame}")
def discover_preview(project: str, video: str, frame: int):
    """返回自动发现的叠加预览图（掩码着色 + 编号）。"""
    if Path(video).name != video:
        raise HTTPException(400, "Invalid video name")
    ref = load_project(project)
    p = ref.out / "discover" / f"{video}_f{frame:06d}.png"
    if not p.is_file():
        raise HTTPException(404, "Preview image not found")
    return FileResponse(str(p), media_type="image/png")


@router.get("/{project}/auto_seed_progress")
def auto_seed_progress(project: str):
    """自动分割的实时进度（前端 0.7s 轮询；不依赖 GPU）。"""
    return _get_seed_progress(project)


@router.post("/{project}/auto_seed")
def auto_seed(project: str, body: Dict[str, Any]):
    """一键自动分割：文字提示自动挑词 + 挑帧 + 生成种子点，直接写入 prompt_points。

    body（全部可选）：
      video: str        — 视频名
      n_ids: int        — 动物数；默认 0（由检出结果的众数自动决定，不预设）
      prompt: str       — 固定提示词；默认 "auto"（自动挑选）
      min_score: float  — 实例分数下限，默认 0.4
      max_frames: int   — 最多扫描多少帧，默认 25
      gpu_id: str       — 默认 "0"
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

    n_ids = int(body.get("n_ids") or 0)   # 0 = 由检出结果决定，不读项目 dataset.ids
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

    # 动物数由检出决定：只更新「当前视频」的 ids，项目级 dataset.ids 取所有视频的并集。
    # 不同视频个体数可以不同，不能再用当前视频的 1..N 覆盖全项目。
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
            ds["ids"] = all_ids          # 仅作老代码兜底；视频自己的 ids 才是权威
        elif not videos:
            ds["ids"] = new_ids          # 极老项目没有 videos 列表时保持原行为
        ref.cfg_path.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False))
        res["synced_ids"] = new_ids
    except Exception as e:
        extra = f"（但同步视频 ids 失败：{e}）"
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
