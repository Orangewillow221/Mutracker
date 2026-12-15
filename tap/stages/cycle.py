"""Stage 5: cycle-consistency check (occlusion marking).

Inference performs a one-way anchor -> frameB match; this adds a reverse frameB -> anchor match
and uses the back-projection distance to decide whether each point "cannot get back to the anchor" -- typically
because it is occluded or matched to the wrong individual.

The output is a sidecar `frameB_<L>_id_XX_cycle.txt`, **without modifying any pred**:
in the visualization, points with `cycle > cycle_thr` are drawn hollow, the rest solid.

The cost is on the same order as one inference pass (one forward per frame per ID), hence a separate stage rather than folded into infer by default.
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
    """Occlusion threshold (832-pixel space): cycle above it counts as occluded.

    Recommended value 12 (combined with the visualization layer's 3-frame median + 10-frame debounce); can be
    overridden by inference.cycle_thr in project.yaml.
    """
    ic = cfg.sec("inference")
    try:
        return float(ic.get("cycle_thr", 12))
    except (TypeError, ValueError):
        return 12.0


def _cycle_masks_dir(cfg: ProjectConfig, vname: str, pred_dir: Path,
                     frames_dir: Path | None = None) -> Path:
    """Choose the mask directory used for reverse matching.

    It must be the same mask version used during inference, otherwise the back-projection distance would
    mistake "ID correspondence mismatch" for occlusion. Defaults to following inference's choice (masks_for),
    but if that directory is newer than the preds, the masks were re-run after inference, in which case a
    warning is emitted; inference.cycle_masks_dir can override explicitly.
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
        # Consistent with infer: explicit on/off, or auto-detected from this video's annotation
        shared_tmpl = _use_shared_template(ic, v)
        raw_dir = out_root / v.name
        smooth_dir = out_root / f"{v.name}_smooth"
        # Reverse matching prefers the smoothed points: the same trajectory seen in the visualization/annotation page.
        # Falls back to the raw predictions when no smoothed artifacts exist.
        if smooth_dir.is_dir() and any(smooth_dir.glob("id_*/frameB_*_pred.txt")):
            pred_dir = smooth_dir
            log("cycle", f"[{v.name}] using smoothed predictions: {smooth_dir.name}")
        else:
            pred_dir = raw_dir
        if not pred_dir.is_dir() or not any(pred_dir.glob("id_*/frameB_*_pred.txt")):
            log("cycle", f"[{v.name}] no predictions found, skipping (run infer first)")
            continue

        # Use the instance IDs in the prediction directory: inference-side auto-align may have replaced the
        # annotation IDs with mask IDs, in which case looking up preds by annotation ID finds no files at all
        # (most common in single-ID projects)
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

        # Use the actual prediction directory's IDs: inference-side auto-align may already have mapped annotation IDs to mask IDs
        ids_cmd = pred_ids
        cmd = [
            sys.executable, str(CYCLE),
            "--frames_dir", str(v.frames),
            # The mask version check still uses the raw predictions: smoothed artifacts are by nature newer than the masks
            "--masks_dir", str(_cycle_masks_dir(cfg, v.name, raw_dir, v.frames)),
            "--pred_root", str(pred_dir),
            "--anchor_frame", str(anchor_frame),
            "--ids", ",".join(str(x) for x in ids_cmd),
            "--id_points", points_to_anchor_spec(anchor_pts),
            "--ckpt_path", str(ckpt),
            "--config_path", str(model_cfg_path),
            "--gpu_id", gpu_list[i % len(gpu_list)],
        ]
        # Exactly the same blackout input construction as inference (clean background / mean / black)
        cmd += _blackout_args(cfg, ic, v.name)
        # Consistent with inference: auto-align anchor point IDs to mask IDs, otherwise the reverse-matching base points are misaligned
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
