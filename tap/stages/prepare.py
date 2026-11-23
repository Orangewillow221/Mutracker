"""Stage 2: 训练视频 mask -> flat material -> 模拟 val 对 -> 生成 dataset config。"""
from __future__ import annotations

import sys
from pathlib import Path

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


def masks_for(out_root: Path, name: str) -> Path:
    seg = out_root / "segmentation" / name
    swap = seg / "masks_swapfix"
    if swap.is_dir() and any(swap.glob("*.png")):
        return swap
    return seg / "masks"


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
    for v in train_videos:
        if only_names and v.name not in only_names:
            continue
        start = next_material_index(material)
        cmd = [sys.executable, str(PREPARE),
               "--frames_dir", str(v.frames),
               "--masks_dir", str(masks_for(cfg.out_root(), v.name)),
               "--output_dir", str(material),
               "--material_style", "--square_crop",
               "--pad", str(pcfg["pad"]),
               "--workers", str(workers),
               "--start_index", str(start)]
        if pcfg["keep_masked_only"]:
            cmd.append("--keep_masked_only")
        run_cmd(cmd, log_path=base / f"prepare_{v.name}.log", cwd=REPO)
        log("prepare", f"[{v.name}] material pairs total: {len(list(material.glob('*_mask.png')))}")

    if only_names:
        return

    # 1.5) 跨全部训练视频提取一张纯净背景（同一背景假设）
    bg_dir = material / "background"
    bg_path = bg_dir / "background.jpg"
    if pcfg.get("extract_background", True):
        cmd = [sys.executable, str(EXTRACT_BG),
               "--output", str(bg_path),
               "--mask_dilate", str(pcfg.get("bg_mask_dilate", 20)),
               "--inpaint_radius", str(pcfg.get("bg_inpaint_radius", 8)),
               "--max_frames", str(pcfg.get("bg_max_frames", 300))]
        for v in train_videos:
            cmd += ["--source", str(v.frames), str(masks_for(cfg.out_root(), v.name))]
        run_cmd(cmd, log_path=base / "extract_background.log", cwd=REPO)
        log("prepare", f"background image -> {bg_path}")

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
             "--kpt_sampling", "spread"],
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
