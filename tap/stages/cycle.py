"""Stage 5: 循环一致性检测（遮挡标记）。

推理走的是 anchor → frameB 的单向匹配；这里补一次 frameB → anchor 的反向匹配，
用回投距离判断每个点是否"回不到锚点"——典型原因是被遮挡或匹配到了错误的个体。

产物是 sidecar `frameB_<L>_id_XX_cycle.txt`，**不修改任何 pred**：
可视化时 `cycle > cycle_thr` 的点画成空心，其余实心。

代价与一次推理同量级（每帧每 ID 一次 forward），所以单独成阶段而不是默认并进 infer。
"""
from __future__ import annotations

import sys
from pathlib import Path

from ..config import ProjectConfig
from ..formats import frame_size, points_to_anchor_spec, validate_point_json
from ..util import log, run_cmd, parse_only
from .infer import _use_shared_template, _model_cfg, _n_frames, _blackout_args
from .prepare import masks_for
from .train import resolve_ckpt

REPO = Path(__file__).resolve().parents[2]
CYCLE = REPO / "inference" / "compute_cycle_consistency.py"


def _cycle_thr(cfg: ProjectConfig) -> float:
    """遮挡阈值（832 像素空间）：cycle 大于它就算遮挡。

    推荐值 12（配合可视化层的 3 帧中值 + 连续 10 帧去抖）；可在 project.yaml 的
    inference.cycle_thr 覆盖。
    """
    ic = cfg.sec("inference")
    try:
        return float(ic.get("cycle_thr", 12))
    except (TypeError, ValueError):
        return 12.0


def _cycle_masks_dir(cfg: ProjectConfig, vname: str, pred_dir: Path,
                     frames_dir: Path | None = None) -> Path:
    """选用来做反向匹配的 mask 目录。

    必须与推理时用的是同一版 mask，否则回投距离会把「ID 对照错位」误判成遮挡。
    默认沿用推理的选择（masks_for），但若该目录比 pred 更新，说明推理之后
    mask 被重跑过，此时给出警告；可用 inference.cycle_masks_dir 显式指定。
    """
    ic = cfg.sec("inference")
    override = ic.get("cycle_masks_dir")
    if override:
        d = Path(str(override))
        return d if d.is_absolute() else cfg.out_root() / str(override)

    chosen = masks_for(cfg.out_root(), vname, frames_dir)
    preds = list(pred_dir.glob("id_*/frameB_*_pred.txt"))
    if preds and chosen.is_dir():
        newest_pred = max(p.stat().st_mtime for p in preds)
        if chosen.stat().st_mtime > newest_pred:
            log("cycle", f"[{vname}] WARNING: mask directory {chosen.name} is newer than the predictions, "
                        f"so it may not be the version used during inference; if occlusion results look "
                        f"wrong, set inference.cycle_masks_dir in project.yaml to pick one explicitly (e.g. masks)")
    return chosen


def run(cfg: ProjectConfig, gpus: str = "0", only: str | None = None) -> None:
    ic = cfg.sec("inference")
    enabled = ic.get("cycle_check", True)
    if isinstance(enabled, str):
        enabled = enabled.strip().lower() not in ("0", "false", "no", "off", "")
    if not bool(enabled):
        log("cycle", "disabled by inference.cycle_check=false; skipping")
        return
    ckpt = resolve_ckpt(cfg, ic["ckpt"], _model_cfg(cfg))
    out_root = cfg.match_dir()
    gpu_list = [g.strip() for g in gpus.split(",") if g.strip()]
    thr = _cycle_thr(cfg)
    log("cycle", f"ckpt = {ckpt.name}; occlusion threshold cycle_thr = {thr:g} (832 px space)")
    only_names = parse_only(only)

    for i, v in enumerate(cfg.videos):
        if only_names and v.name not in only_names:
            continue
        # 与 infer 保持一致：显式 on/off 或按该视频的标注自动判断
        shared_tmpl = _use_shared_template(ic, v)
        raw_dir = out_root / v.name
        smooth_dir = out_root / f"{v.name}_smooth"
        # 反向匹配优先使用平滑后的点：与可视化/标注页看到的是同一条轨迹。
        # 没有平滑产物时退回原始预测。
        if smooth_dir.is_dir() and any(smooth_dir.glob("id_*/frameB_*_pred.txt")):
            pred_dir = smooth_dir
            log("cycle", f"[{v.name}] using smoothed predictions: {smooth_dir.name}")
        else:
            pred_dir = raw_dir
        if not pred_dir.is_dir() or not any(pred_dir.glob("id_*/frameB_*_pred.txt")):
            log("cycle", f"[{v.name}] no predictions found, skipping (run infer first)")
            continue

        # 以预测目录里的实例 ID 为准：推理侧 auto-align 可能把标注 ID 换成了 mask ID，
        # 此时若仍按标注 ID 找 pred 会一个文件都找不到（单 ID 项目最容易遇到）
        pred_ids = sorted({
            int(p.parent.name[3:])
            for p in pred_dir.glob("id_*/frameB_*_pred.txt")
        })

        if shared_tmpl:
            if not v.shared_template_points:
                log("cycle", f"[{v.name}] shared-template mode but shared_template_points is not configured, skipping")
                continue
            anchor_frame, anchor_pts = validate_point_json(
                v.shared_template_points, kind="anchor", n_frames=_n_frames(v.frames),
                img_wh=frame_size(v.frames))
        else:
            anchor_frame, anchor_pts = validate_point_json(
                v.anchor_points, kind="anchor", n_frames=_n_frames(v.frames),
                img_wh=frame_size(v.frames))
        model_cfg_path = REPO / "configs" / "loftr" / f"{_model_cfg(cfg)}.py"
        if not model_cfg_path.is_file():
            raise FileNotFoundError(f"model config not found: {model_cfg_path}")

        # 以实际预测目录的 ID 为准：推理侧 auto-align 可能已把标注 ID 映射成 mask ID
        ids_cmd = pred_ids
        cmd = [
            sys.executable, str(CYCLE),
            "--frames_dir", str(v.frames),
            # mask 版本检查仍对原始预测做：平滑产物本来就会比 mask 新
            "--masks_dir", str(_cycle_masks_dir(cfg, v.name, raw_dir, v.frames)),
            "--pred_root", str(pred_dir),
            "--anchor_frame", str(anchor_frame),
            "--ids", ",".join(str(x) for x in ids_cmd),
            "--id_points", points_to_anchor_spec(anchor_pts),
            "--ckpt_path", str(ckpt),
            "--config_path", str(model_cfg_path),
            "--gpu_id", gpu_list[i % len(gpu_list)],
        ]
        # 与推理完全相同的遮挡输入构造（纯净背景 / 均值 / 黑）
        cmd += _blackout_args(cfg, ic, v.name)
        # 与推理一致：anchor 点 ID 自动对齐到 mask ID，否则反向匹配的基准点会错位
        _align = ic.get("auto_align_ids", True)
        if isinstance(_align, str):
            _align = _align.strip().lower() not in ("0", "false", "no", "off")
        cmd += ["--auto_align_ids", "1" if _align else "0"]
        if shared_tmpl:
            cmd.append("--shared_template")
        if not ic.get("draw_edge", True):
            cmd.append("--no_draw_edge_input")
        else:
            cmd += ["--edge_width", str(ic["edge_width"])]
        run_cmd(cmd, log_path=out_root / f"{v.name}.cycle.log", cwd=REPO)
        log("cycle", f"[{v.name}] -> {pred_dir}/*_cycle.txt (threshold {thr:g})")
