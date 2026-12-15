"""Stage 2: training video mask -> flat material -> simulated val pairs -> generate dataset config.

material is **append-only**: re-exporting the same video writes the same frames again (duplicate data),
so an export manifest `preparation/material/export_manifest.json` is maintained here, recording
per video "which material indices have already been exported", and only newly added videos or those whose
frame directory changed are exported.
"""
from __future__ import annotations

import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..config import ProjectConfig
from ..util import log, run_cmd, stage_done, mark_done, config_fingerprint, parse_only

PREP_DIR = Path(__file__).resolve().parents[2] / "preparation"
PREPARE = PREP_DIR / "prepare_multimouse_from_sam3.py"
FLATTEN = PREP_DIR / "flatten_multimouse_material.py"
GENVAL = PREP_DIR / "generate_val_set.py"
EXTRACT_BG = PREP_DIR / "extract_background.py"
REPO = Path(__file__).resolve().parents[2]

_DATASET_CFG_TEMPLATE = '''"""Auto-generated, do not edit manually. mutracker project {name}"""

from configs.data.base import cfg

cfg.DATASET.TRAINVAL_DATA_SOURCE = "MegaDepth"
cfg.DATASET.TRAIN_DATA_ROOT = r"{material}"
cfg.DATASET.TRAIN_SUBSAMPLE_SIZE = {subsample_size}
cfg.DATASET.TRAIN_SUBSAMPLE_PER_EPOCH = {subsample_per_epoch}
cfg.DATASET.TRAIN_NPZ_ROOT = ""
cfg.DATASET.TRAIN_LIST_PATH = ""
cfg.DATASET.MIN_OVERLAP_SCORE_TRAIN = 0.0

cfg.DATASET.TEST_DATA_SOURCE = "MegaDepth"
cfg.DATASET.VAL_DATA_ROOT = r"{valpairs}"
cfg.DATASET.TEST_DATA_ROOT = ""
cfg.DATASET.VAL_NPZ_ROOT = ""
cfg.DATASET.TEST_NPZ_ROOT = ""
cfg.DATASET.VAL_LIST_PATH = ""
cfg.DATASET.TEST_LIST_PATH = ""
cfg.DATASET.MIN_OVERLAP_SCORE_TEST = 0.0

cfg.TRAINER.N_SAMPLES_PER_SUBSET = 100
cfg.DATASET.MGDPT_IMG_RESIZE = 832
cfg.DATASET.NPE_NAME = "megadepth"
'''


def masks_for(out_root: Path, name: str, frames_dir: Path | None = None) -> Path:
    """Segmentation output directory for a video: prefer swapfix when it covers everything completely, otherwise fall back to masks.

    swapfix may be a truncated directory left by an interrupted run (only a few frames of mask written), so it
    must not be adopted merely because "there are pngs in the directory", otherwise prepare/infer would use partial data.
    """
    seg = out_root / "segmentation" / name
    swap = seg / "masks_swapfix"
    if swap.is_dir():
        if frames_dir is not None:
            from .segment import _is_complete   # deferred import, avoiding mutual stage-module dependencies
            use_swap = _is_complete(frames_dir, swap)
        else:
            use_swap = any(swap.glob("*.png"))
        if use_swap:
            return swap
    return seg / "masks"


def ensure_video_background(cfg: ProjectConfig, name: str, frames: Path,
                            log_stage: str = "prepare") -> Optional[Path]:
    """Make sure the video has its own clean background; if missing and masks exist, extract one on demand.

    role=test videos do not enter the prepare dataset, or inference with --only returns early, so both
    may leave no background/<video>.jpg. Add one before inference to avoid blackout fill falling back to
    the training-set pooled background. Returns None on extraction failure; the caller keeps the original fallback logic.
    """
    pcfg = cfg.sec("preparation")
    if not pcfg.get("extract_background", True):
        return None
    out = cfg.out_root() / "preparation" / "background" / f"{name}.jpg"
    if out.is_file():
        return out
    masks_dir = masks_for(cfg.out_root(), name, frames)
    if not (masks_dir.is_dir() and any(masks_dir.glob("*.png"))):
        return None
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, str(EXTRACT_BG),
           "--source", str(frames), str(masks_dir),
           "--output", str(out),
           "--mask_dilate", str(pcfg.get("bg_mask_dilate", 20)),
           "--inpaint_radius", str(pcfg.get("bg_inpaint_radius", 8)),
           "--max_frames", str(pcfg.get("bg_max_frames", 300))]
    try:
        run_cmd(cmd, log_path=out.parent.parent / f"extract_background_{name}.log", cwd=REPO)
    except Exception as e:
        log(log_stage, f"[warn] failed to extract per-video background for {name}: {e}")
        return None
    log(log_stage, f"[{name}] background image -> {out}")
    return out if out.is_file() else None


def _auto_workers() -> int:
    """Default prepare parallelism: leave CPU for other processes, at most 8 workers."""
    import os
    return max(1, min(8, (os.cpu_count() or 4) // 2))


def next_material_index(material: Path) -> int:
    """Next free index in the material directory = max existing index + 1 (parallel export leaves gaps, so file count cannot be used)."""
    max_idx = 0
    for p in material.glob("*_mask.png"):
        try:
            max_idx = max(max_idx, int(p.stem[:-5]))
        except ValueError:
            continue
    return max_idx + 1


# ---- export manifest: the basis for incremental prepare in multi-video projects ----

EXPORT_MANIFEST = "export_manifest.json"
_EXPORT_MANIFEST_VERSION = 1


def count_material_pairs(material: Path) -> int:
    return sum(1 for _ in material.glob("*_mask.png")) if material.is_dir() else 0


def read_export_manifest(material: Path) -> Optional[Dict[str, Any]]:
    p = material / EXPORT_MANIFEST
    if not p.is_file():
        return None
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or not isinstance(data.get("videos"), dict):
        return None
    return data


def write_export_manifest(material: Path, manifest: Dict[str, Any]) -> None:
    """Atomically write the export manifest; failure does not block prepare (at worst it is re-evaluated next time)."""
    material.mkdir(parents=True, exist_ok=True)
    p = material / EXPORT_MANIFEST
    tmp = p.with_name(p.name + ".tmp")
    try:
        tmp.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                       encoding="utf-8")
        os.replace(tmp, p)
    except OSError:
        try:
            tmp.unlink()
        except OSError:
            pass


def _material_indices(material: Path, start: int) -> List[int]:
    """Indices actually written by this export (starting at start; invalid masks leave gaps, so ranges cannot be inferred)."""
    out: List[int] = []
    for m in material.glob("*_mask.png"):
        try:
            idx = int(m.stem[:-5])
        except ValueError:
            continue
        if idx >= start and (material / f"{idx:06d}.jpg").is_file():
            out.append(idx)
    return sorted(out)


def _remove_material_indices(material: Path, indices: List[int]) -> int:
    removed = 0
    for idx in indices:
        for p in (material / f"{idx:06d}.jpg", material / f"{idx:06d}_mask.png"):
            try:
                p.unlink()
                removed += 1
            except OSError:
                pass
    return removed


def plan_prepare(material: Path, preparation_dir: Path,
                 train_videos: List[Dict[str, str]], gen_cfg_exists: bool) -> Dict[str, Any]:
    """Report whether prepare already covers all current training videos, and which videos are not yet exported.

    - With an export manifest: videos whose frames path matches the manifest count as exported; those not in
      the manifest or with a changed frame directory count as pending.
    - Old projects without a manifest: `prepare_<video>.log` is evidence of a past export; when there is not
      even a log, conservatively assume everything is exported (better to miss a new video than to append old data twice).

    Only returns statistics, writes no files (the status page calls this repeatedly).
    """
    train_videos = [{"name": str(v["name"]), "frames": str(v["frames"])} for v in train_videos]
    names = [v["name"] for v in train_videos]
    pairs = count_material_pairs(material)
    ready_base = pairs > 0 and bool(gen_cfg_exists)

    manifest = read_export_manifest(material)
    if manifest is not None:
        entries = manifest["videos"]
        by_frames = {str(e.get("frames")) for e in entries.values() if e.get("frames")}
        pending: List[str] = []
        for v in train_videos:
            ent = entries.get(v["name"])
            if ent is not None and str(ent.get("frames")) == v["frames"]:
                continue
            if ent is None and v["frames"] in by_frames:
                continue       # frame directory unchanged, only the video was renamed
            pending.append(v["name"])
        exported = [n for n in names if n not in set(pending)]
        return {"material_pairs": pairs, "ready": ready_base and not pending,
                "pending": pending, "exported": exported,
                "legacy": False, "has_manifest": True}

    logs = [n for n in names if (preparation_dir / f"prepare_{n}.log").is_file()]
    if pairs <= 0:
        pending = list(names)
    elif logs:
        pending = [n for n in names if n not in set(logs)]
    else:
        pending = []
    exported = [n for n in names if n not in set(pending)]
    return {"material_pairs": pairs, "ready": ready_base and not pending,
            "pending": pending, "exported": exported,
            "legacy": True, "has_manifest": False}


def run(cfg: ProjectConfig, only: str | None = None) -> None:
    pcfg = cfg.sec("preparation")
    base = cfg.out_root() / "preparation"
    material = base / "material"
    valsrc = base / "valsrc"
    valpairs = base / "val_pairs"
    markers = cfg.out_root() / ".markers"
    fp = config_fingerprint(cfg, "prepare")
    if stage_done(markers, "prepare", fp):
        log("prepare", f"already done (fingerprint={fp}), skipping")
        return
    material.mkdir(parents=True, exist_ok=True)

    # Only role=train videos enter the training set; role=test videos are only segmented + inferred,
    # predicted with the trained weights, without polluting training data.
    train_videos = cfg.train_videos
    train_names = {v.name for v in train_videos}
    only_names = parse_only(only)
    log("prepare", f"training videos: {[v.name for v in train_videos]}")
    infer_only = [v.name for v in cfg.videos if v.name not in train_names]
    if infer_only:
        log("prepare", f"inference-only (excluded from training): {infer_only}")

    # 1) each training video -> flat material (continuous start_index to avoid name clashes)
    #    workers uses frame-level multiprocessing: 0/unset = auto (at most 8 workers)
    workers = int(pcfg.get("workers") or 0)
    if workers <= 0:
        workers = _auto_workers()
    log("prepare", f"parallel workers = {workers} (preparation.workers=0 means auto)")

    # Export manifest: when one exists, export strictly incrementally per the manifest; for old projects,
    # first build a baseline from logs/existing artifacts so existing videos are not appended twice right away.
    gen_cfg_path = REPO / "configs" / "data" / f"generated_{cfg.name}.py"
    manifest = read_export_manifest(material)
    if manifest is None:
        train_desc = [{"name": v.name, "frames": str(v.frames)} for v in train_videos]
        plan = plan_prepare(material, base, train_desc, gen_cfg_path.is_file())
        manifest = {"version": _EXPORT_MANIFEST_VERSION, "videos": {}}
        for v in train_videos:
            if v.name in plan["exported"]:
                manifest["videos"][v.name] = {
                    "frames": str(v.frames),
                    "masks": str(masks_for(cfg.out_root(), v.name, v.frames)),
                    "indices": None,           # indices of legacy data cannot be split per video
                    "n_pairs": None,
                    "legacy": True,
                }
        write_export_manifest(material, manifest)
        if plan["legacy"]:
            log("prepare", f"legacy dataset (no export manifest): "
                           f"assuming already exported = {plan['exported']}")

    for v in train_videos:
        if only_names and v.name not in only_names:
            continue
        ent = manifest["videos"].get(v.name)
        if ent is not None and str(ent.get("frames")) == str(v.frames):
            log("prepare", f"[{v.name}] already exported, skipping (incremental)")
            continue
        if ent is None:
            # video renamed: same frame directory, so do not export again
            alias = next((n for n, e in manifest["videos"].items()
                          if str(e.get("frames")) == str(v.frames)), None)
            if alias:
                manifest["videos"][v.name] = dict(manifest["videos"][alias])
                write_export_manifest(material, manifest)
                log("prepare", f"[{v.name}] same frames as '{alias}', renamed; skipping export")
                continue
        elif ent.get("indices"):
            # frame directory changed: delete the material exported last time for this video, then re-export
            n_removed = _remove_material_indices(material, list(ent["indices"]))
            log("prepare", f"[{v.name}] frames changed -> removed {n_removed} old material files")
        elif count_material_pairs(material) > 0:
            raise RuntimeError(
                f"[{v.name}] The frames directory changed, but this is a legacy project without a per-video export manifest, "
                "so a single video cannot be re-exported; clear the prepare data on the Run page and rerun")

        start = next_material_index(material)
        cmd = [sys.executable, str(PREPARE),
               "--frames_dir", str(v.frames),
               "--masks_dir", str(masks_for(cfg.out_root(), v.name, v.frames)),
               "--output_dir", str(material),
               "--material_style", "--square_crop",
               "--pad", str(pcfg["pad"]),
               "--workers", str(workers),
               "--start_index", str(start)]
        if pcfg["keep_masked_only"]:
            cmd.append("--keep_masked_only")
        run_cmd(cmd, log_path=base / f"prepare_{v.name}.log", cwd=REPO)
        idx = _material_indices(material, start)
        manifest["videos"][v.name] = {
            "frames": str(v.frames),
            "masks": str(masks_for(cfg.out_root(), v.name, v.frames)),
            "indices": idx,
            "n_pairs": len(idx),
            "legacy": False,
            "exported_at": datetime.now().isoformat(timespec="seconds"),
        }
        write_export_manifest(material, manifest)
        log("prepare", f"[{v.name}] exported {len(idx)} pairs (start={start}); "
                       f"material pairs total: {count_material_pairs(material)}")

    if only_names:
        return

    # 1.5) Background: extract one per video (inference/cycle prefer its own),
    #      and pool one across train videos for material (test videos must not enter the training background).
    bg_dir = base / "background"
    pool_bg = material / "background" / "background.jpg"
    if pcfg.get("extract_background", True):
        bg_common = ["--mask_dilate", str(pcfg.get("bg_mask_dilate", 20)),
                     "--inpaint_radius", str(pcfg.get("bg_inpaint_radius", 8)),
                     "--max_frames", str(pcfg.get("bg_max_frames", 300))]
        for v in cfg.videos:
            out = bg_dir / f"{v.name}.jpg"
            masks_dir = masks_for(cfg.out_root(), v.name, v.frames)
            # A newly imported, not-yet-segmented video has no masks: skip its own background (inference falls back to the pooled one),
            # otherwise auto-prepare would fail outright because of a test video that is not segmented yet.
            if not (masks_dir.is_dir() and any(masks_dir.glob("*.png"))):
                log("prepare", f"[{v.name}] no masks yet; skip per-video background")
                continue
            run_cmd([sys.executable, str(EXTRACT_BG),
                     "--source", str(v.frames),
                     str(masks_dir),
                     "--output", str(out)] + bg_common,
                    log_path=base / f"extract_background_{v.name}.log", cwd=REPO)
            log("prepare", f"[{v.name}] background image -> {out}")
        cmd = [sys.executable, str(EXTRACT_BG), "--output", str(pool_bg)] + bg_common
        for v in train_videos:
            cmd += ["--source", str(v.frames),
                    str(masks_for(cfg.out_root(), v.name, v.frames))]
        run_cmd(cmd, log_path=base / "extract_background.log", cwd=REPO)
        log("prepare", f"training background (pooled over train videos) -> {pool_bg}")

    # 2) flatten (holdout -> valsrc)
    valsrc.mkdir(parents=True, exist_ok=True)
    run_cmd([sys.executable, str(FLATTEN),
             "--material_dir", str(material),
             "--output_dir", str(valsrc),
             "--holdout_per_id", "8",
             "--seed", str(pcfg["val_seed"]),
             "--ids", ",".join(str(i) for i in cfg.ids),
             "--overwrite"],
            log_path=base / "flatten.log", cwd=REPO)

    # 3) simulate val pairs
    n_tmpl = len([p for p in valsrc.glob("*.jpg") if "_mask" not in p.name])
    idx_max = min(11, n_tmpl - 1)
    if idx_max < 0:
        raise RuntimeError(f"no template jpg in valsrc: {valsrc}")
    ic = cfg.sec("inference")
    run_cmd([sys.executable, str(GENVAL),
             "--source_dir", str(valsrc),
             "--output_dir", str(valpairs),
             "--num_samples", str(pcfg["val_pairs"]),
             "--seed", str(pcfg["val_seed"]),
             "--template_indices", ",".join(str(i) for i in range(idx_max + 1)),
             "--num_keypoints", str(pcfg["num_keypoints"]),
             "--min_keypoints", str(pcfg["min_keypoints"]),
             "--kpt_sampling", "spread",
             # prepare itself owns val_pairs; an incremental rerun must be able to overwrite old artifacts,
             # otherwise genval fails immediately on a non-empty directory (rerunning after adding a training video would stall here).
             "--overwrite"],
            log_path=base / "genval.log", cwd=REPO,
            env_extra={"ELOFTR_EDGE_WIDTH": str(ic["edge_width"]) if ic.get("draw_edge", True) else "0"})

    # 4) dataset config (the MegaDepth index paths are unused in our data branch, so left empty)
    cfg_path = REPO / "configs" / "data" / f"generated_{cfg.name}.py"
    cfg_path.write_text(_DATASET_CFG_TEMPLATE.format(
        name=cfg.name, material=material, valpairs=valpairs,
        subsample_size=pcfg.get("subsample_size", "None"),
        subsample_per_epoch=pcfg.get("subsample_per_epoch", False)), encoding="utf-8")
    log("prepare", f"dataset config -> {cfg_path}")
    mark_done(markers, "prepare", fp)
