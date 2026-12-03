"""Stage 2: 训练视频 mask -> flat material -> 模拟 val 对 -> 生成 dataset config。

material 是**追加式**的：同一视频重复导出会把同一批帧再写一遍（重复数据），
因此这里维护一份导出清单 `preparation/material/export_manifest.json`，
按视频记录「已经导出过哪些 material 编号」，只补导新增/换了帧目录的视频。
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

_DATASET_CFG_TEMPLATE = '''"""自动生成，请勿手动编辑。trackanypoint 项目 {name}"""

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
    """某视频的分割产物目录：swapfix 覆盖完整时优先用它，否则退回 masks。

    swapfix 可能是上次中断留下的残缺目录（只写了几帧 mask），不能只看
    「目录里有 png」就采用，否则 prepare/infer 会用到半截数据。
    """
    seg = out_root / "segmentation" / name
    swap = seg / "masks_swapfix"
    if swap.is_dir():
        if frames_dir is not None:
            from .segment import _is_complete   # 延迟导入，避免阶段模块互相依赖
            use_swap = _is_complete(frames_dir, swap)
        else:
            use_swap = any(swap.glob("*.png"))
        if use_swap:
            return swap
    return seg / "masks"


def ensure_video_background(cfg: ProjectConfig, name: str, frames: Path,
                            log_stage: str = "prepare") -> Optional[Path]:
    """确保该视频有独立纯净背景；缺失且已有 mask 时按需提取一张。

    role=test 的视频不进 prepare 数据集，或推理时带 --only 提前返回，
    都可能没有 background/<video>.jpg。推理前补一张，避免遮挡填充退回
    训练集池化背景。提取失败返回 None，调用方继续走原有回退逻辑。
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
    """prepare 默认并行度：留下 CPU 给其他进程，最多 8 路。"""
    import os
    return max(1, min(8, (os.cpu_count() or 4) // 2))


def next_material_index(material: Path) -> int:
    """material 目录下一个可用编号 = 已有最大编号 + 1（并行导出会留空号，不能用文件数推）。"""
    max_idx = 0
    for p in material.glob("*_mask.png"):
        try:
            max_idx = max(max_idx, int(p.stem[:-5]))
        except ValueError:
            continue
    return max_idx + 1


# ---- 导出清单：多视频项目增量 prepare 的依据 ----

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
    """原子写导出清单；失败不阻塞 prepare（最多下次重新判断）。"""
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
    """本次导出实际写出的编号（start 起始；无效 mask 会留空号，不能用区间推）。"""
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
    """判断 prepare 是否已覆盖当前全部训练视频，并给出还没导出的视频名。

    - 有导出清单：清单里 frames 路径一致的视频算已导出；清单外/帧目录变了的算待导出。
    - 老项目没有清单：`prepare_<video>.log` 是该视频导出过的痕迹；连日志都没有时
      保守地认为全部已导出（宁可漏掉新视频，也不能把老数据重复追加一遍）。

    只返回统计结果，不写任何文件（状态页会反复调用）。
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
                continue       # 帧目录没变、只是改了视频名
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

    # 只有 role=train 的视频进训练集；role=test 的视频只分割 + 推理，
    # 用训练好的权重去预测，不污染训练数据。
    train_videos = cfg.train_videos
    train_names = {v.name for v in train_videos}
    only_names = parse_only(only)
    log("prepare", f"training videos: {[v.name for v in train_videos]}")
    infer_only = [v.name for v in cfg.videos if v.name not in train_names]
    if infer_only:
        log("prepare", f"inference-only (excluded from training): {infer_only}")

    # 1) 每个训练视频 -> flat material（连续 start_index 防重名）
    #    workers 走帧级多进程：0/未配置 = 自动（最多 8 路）
    workers = int(pcfg.get("workers") or 0)
    if workers <= 0:
        workers = _auto_workers()
    log("prepare", f"parallel workers = {workers} (preparation.workers=0 means auto)")

    # 导出清单：有清单就严格按清单增量导出；老项目先用日志/现有产物建一份基线，
    # 避免一上来就把已有视频重复追加一遍。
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
                    "indices": None,           # 老数据的编号无法按视频拆分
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
            # 视频改名：帧目录还是同一个，不重复导出
            alias = next((n for n, e in manifest["videos"].items()
                          if str(e.get("frames")) == str(v.frames)), None)
            if alias:
                manifest["videos"][v.name] = dict(manifest["videos"][alias])
                write_export_manifest(material, manifest)
                log("prepare", f"[{v.name}] same frames as '{alias}', renamed; skipping export")
                continue
        elif ent.get("indices"):
            # 帧目录换了：先删掉这个视频上次导出的 material，再重新导出
            n_removed = _remove_material_indices(material, list(ent["indices"]))
            log("prepare", f"[{v.name}] frames changed -> removed {n_removed} old material files")
        elif count_material_pairs(material) > 0:
            raise RuntimeError(
                f"[{v.name}] 帧目录变了，但这是没有逐视频导出清单的老项目，无法只重导这个视频；"
                "请先在「运行」页清空 prepare 数据后重跑")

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

    # 1.5) 背景：每个视频各提一张（推理/cycle 优先读自己那张），
    #      训练集再跨 train 视频池化一张给 material 用（测试集不得进训练背景）。
    bg_dir = base / "background"
    pool_bg = material / "background" / "background.jpg"
    if pcfg.get("extract_background", True):
        bg_common = ["--mask_dilate", str(pcfg.get("bg_mask_dilate", 20)),
                     "--inpaint_radius", str(pcfg.get("bg_inpaint_radius", 8)),
                     "--max_frames", str(pcfg.get("bg_max_frames", 300))]
        for v in cfg.videos:
            out = bg_dir / f"{v.name}.jpg"
            masks_dir = masks_for(cfg.out_root(), v.name, v.frames)
            # 新导入但还没分割的视频没有 mask：跳过它自己的背景（推理会退回池化背景），
            # 否则 auto-prepare 会被一个还没分割的 test 视频直接搞失败。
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

    # 2) flatten（holdout -> valsrc）
    valsrc.mkdir(parents=True, exist_ok=True)
    run_cmd([sys.executable, str(FLATTEN),
             "--material_dir", str(material),
             "--output_dir", str(valsrc),
             "--holdout_per_id", "8",
             "--seed", str(pcfg["val_seed"]),
             "--ids", ",".join(str(i) for i in cfg.ids),
             "--overwrite"],
            log_path=base / "flatten.log", cwd=REPO)

    # 3) 模拟 val 对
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
             # prepare 自己就是 val_pairs 的拥有者；增量重跑时必须能覆盖旧产物，
             # 否则 genval 会因目录非空直接失败（新增训练视频后重跑就卡在这里）。
             "--overwrite"],
            log_path=base / "genval.log", cwd=REPO,
            env_extra={"ELOFTR_EDGE_WIDTH": str(ic["edge_width"]) if ic.get("draw_edge", True) else "0"})

    # 4) dataset config（MegaDepth 索引路径在我们的数据分支不使用，置空）
    cfg_path = REPO / "configs" / "data" / f"generated_{cfg.name}.py"
    cfg_path.write_text(_DATASET_CFG_TEMPLATE.format(
        name=cfg.name, material=material, valpairs=valpairs,
        subsample_size=pcfg.get("subsample_size", "None"),
        subsample_per_epoch=pcfg.get("subsample_per_epoch", False)), encoding="utf-8")
    log("prepare", f"dataset config -> {cfg_path}")
    mark_done(markers, "prepare", fp)
