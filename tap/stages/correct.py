"""Stage: 分割修正（帧级额外 prompt 重分割）。

独立于 segment 阶段：读取项目 annotations/ 下的修正点文件，
对指定视频重跑 SAM3 传播并原地替换 masks。
masks_swapfix 默认不再重建（派生数据，且每次重跑 ID 交换检查很耗时）：
修正后直接删除过期产物，让 prepare 回落到 masks；
需要时可用 segmentation.swapfix_on_correct: true 恢复每次修正后重建。

重跑语义为"重放 + 修正"：先用原始 mask 从片头播种、正向传播到第一个修正帧
建立跟踪记忆，再在修正帧上用正/负点对**已跟踪 mask**做 correction，随后向后传播
到片尾。即修正帧的 mask 建立在自己原本的轨迹上，而不是拿点提示从零重割。
只重写第一个修正帧及之后；更早的帧保持原 mask（不做反向重跟踪——实测会以
IoU≈0.76、面积缩水约 19% 的劣化结果覆盖前半段）。

不修改任何既有分割代码，只调用 segmentation/sam3_kit/sam3_correct_frame.py。
"""
from __future__ import annotations

import datetime as _dt
import shutil
import sys
from pathlib import Path

from ..config import ProjectConfig, VideoSpec
from ..util import log, run_cmd, parse_only

KIT = Path(__file__).resolve().parents[2] / "segmentation" / "sam3_kit"
CORRECTOR = KIT / "sam3_correct_frame.py"
SWAPFIX = KIT / "fix_id_swaps.py"


def corrections_file(cfg: ProjectConfig, v: VideoSpec) -> Path:
    return cfg.cfg_path.parent / "annotations" / f"video_{v.name}_correct_points.json"


def _as_bool(v, default: bool = False) -> bool:
    """config 里的布尔值可能是 bool，也可能被写成字符串。"""
    if v is None:
        return default
    if isinstance(v, bool):
        return v
    return str(v).strip().lower() in ("1", "true", "yes", "on")


def has_corrections(p: Path) -> bool:
    if not p.is_file():
        return False
    import json
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    items = d.get("corrections") if isinstance(d, dict) else None
    if items is None:
        items = [d]
    return any(isinstance(i, dict) and (i.get("id_points") or i.get("neg_points")) for i in items)


def _run_one(cfg: ProjectConfig, v: VideoSpec, out_root: Path, gpu: str) -> None:
    seg_cfg = cfg.sec("segmentation")
    corr = corrections_file(cfg, v)
    if not has_corrections(corr):
        log("correct", f"[{v.name}] no correction points, skipping ({corr})")
        return

    masks_dir = out_root / v.name / "masks"
    if not masks_dir.is_dir() or not any(masks_dir.glob("*.png")):
        log("correct", f"[{v.name}] no segmentation results yet; run segment first")
        return

    out_dir = out_root / v.name / "masks_corrected"
    if out_dir.exists():
        shutil.rmtree(out_dir)

    env = {
        "SAM3_CHECKPOINT": str(cfg.resolve(seg_cfg["sam3_ckpt"])),
        "CUDA_VISIBLE_DEVICES": gpu,
        "SAM3_GPU_ID": "0",
    }
    log("correct", f"[{v.name}] re-running segmentation with correction points -> {out_dir}")
    run_cmd([sys.executable, str(CORRECTOR), str(v.frames), str(out_dir), str(corr),
             "--from-masks", str(masks_dir)],
            log_path=out_root / v.name / "correct.log", env_extra=env, cwd=KIT)

    # 原地替换（保留一份备份）
    ts = _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    bak = masks_dir.with_name(f"masks.bak_{ts}")
    masks_dir.rename(bak)
    out_dir.rename(masks_dir)
    log("correct", f"[{v.name}] masks replaced (previous version backed up as: {bak.name})")

    # 身份交换修复产物：修正后必须与 masks 一致，否则 prepare（优先读 masks_swapfix）
    # 会拿到旧 mask。默认不重跑，直接删掉派生产物，让 prepare 回落到修正后的 masks。
    swap_dir = out_root / v.name / "masks_swapfix"
    if _as_bool(seg_cfg.get("swapfix_on_correct"), default=False):
        if swap_dir.exists():
            shutil.rmtree(swap_dir)
        run_cmd([sys.executable, str(SWAPFIX), str(masks_dir)],
                log_path=out_root / v.name / "swapfix.log", cwd=KIT)
        log("correct", f"[{v.name}] swapfix rebuilt")
    elif swap_dir.exists():
        shutil.rmtree(swap_dir)
        log("correct", f"[{v.name}] removed stale masks_swapfix (prepare will use the corrected masks)")


def run(cfg: ProjectConfig, gpu: str = "0", only: str | None = None) -> None:
    out_root = cfg.out_root() / "segmentation"
    only_names = parse_only(only)
    for v in cfg.videos:
        if only_names and v.name not in only_names:
            continue
        log("correct", f"=== {v.name} ===")
        _run_one(cfg, v, out_root, gpu)
    log("correct", "segmentation correction complete; downstream prepare/train/infer must be re-run with the new masks")
