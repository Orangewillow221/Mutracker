"""Stage 4: propagate inference over test videos.

Distance limit / other-animal blackout / edge width are all controlled by the inference section of the project config.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

from ..config import ProjectConfig
from ..formats import (frame_size, points_to_anchor_spec, validate_point_json)
from ..util import config_fingerprint, gui_notice, log, run_cmd, parse_only
from .prepare import ensure_video_background, masks_for
from .train import resolve_ckpt

REPO = Path(__file__).resolve().parents[2]
INFER = REPO / "inference" / "multimouse_match_anchor_to_all_frames.py"

# Consistent with the --target_size default of multimouse_match_anchor_to_all_frames.py (the constraint radius is defined in this space)
_TARGET_SIZE = 832.0

_FRAME_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def _as_bool(v, default: bool = False) -> bool:
    """YAML may write true / "true" / 1 / "no", etc."""
    if v is None:
        return default
    if isinstance(v, str):
        return v.strip().lower() not in ("0", "false", "no", "off", "")
    return bool(v)


def _use_shared_template(ic: dict, v) -> bool:
    """Whether this inference run uses a single template.

    The GUI explicitly passes on/off according to the annotation mode; for auto / unset, decide per video:
    if the video has a single-template annotation file use single template, otherwise multi template.
    """
    mode = str(ic.get("shared_template_mode") or "").strip().lower()
    if mode == "on":
        return True
    if mode == "off":
        return False
    if mode == "auto":
        p = v.shared_template_points
        return bool(p) and Path(p).is_file()
    # mode unset: fall back to the legacy shared_template switch; if neither is set, decide automatically
    # by whether the shared_template_points file exists. This must match the pipeline status check's
    # _pts_key, otherwise the UI shows ready while inference actually looks for anchor_points.
    if "shared_template" in ic:
        return _as_bool(ic.get("shared_template"))
    p = v.shared_template_points
    return bool(p) and Path(p).is_file()


def _frame_numbers(frames_dir: Path) -> list[int]:
    """All (file-name numerically sorted) physical frame numbers in the frames directory."""
    nums: list[int] = []
    for p in Path(frames_dir).iterdir():
        if p.is_file() and p.suffix.lower() in _FRAME_EXTS:
            m = re.fullmatch(r"0*(\d+)", p.stem)
            if m:
                nums.append(int(m.group(1)))
    return sorted(nums)


def _frame_number_offset(frames_dir: Path) -> int:
    """Offset from frame file-name number to SAM3 logical frame number (physical frame = logical frame + offset).

    SAM3 processes frames in file-name order, numbering masks 0,1,2...; annotations/GT use the same
    0-based logical frame numbers. But raw frame directories often start at 00001.png (1-based), in which
    case offset = 1 and anchor_frame, mask indices and output frame numbers all need shifting.
    """
    nums = _frame_numbers(frames_dir)
    return min(nums) if nums else 0


def _pred_phys_frames(out_dir: Path, frame_off: int) -> set[int]:
    """Physical frame numbers covered by existing predictions (prediction file names use logical frames; add the offset back)."""
    tags: set[int] = set()
    for p in out_dir.glob("id_*/frameB_*_pred.txt"):
        m = re.search(r"frameB_(\d+)_", p.name)
        if m:
            tags.add(int(m.group(1)) + frame_off)
    return tags


def _n_frames(frames_dir: Path) -> int:
    return sum(1 for p in Path(frames_dir).iterdir()
               if p.is_file() and p.suffix.lower() in _FRAME_EXTS)


def _auto_multiplier(cfg: ProjectConfig) -> float:
    """auto radius multiplier: the env var TAP_AUTO_RADIUS_MULT takes precedence (convenient for sweeps),
    otherwise inference.search_radius_auto_multiplier, default 2."""
    import os
    env = os.environ.get("TAP_AUTO_RADIUS_MULT")
    if env:
        return float(env)
    return float(cfg.sec("inference").get("search_radius_auto_multiplier", 2))


def _auto_search_radius_px(cfg: ProjectConfig) -> float:
    """Automatically compute the distance-constraint radius: p99.9 x multiplier of the adjacent-frame
    displacement of mask centroids over all test videos x all IDs, converted to the 832 inference space.

    Uses p99.9 rather than max: a single frame with segmentation stickiness/artifacts produces outlier
    large displacements (7worm measured max=40px while p99.9=3.2px); the quantile is robust to artifacts.

    The result is cached at out_root/auto_search_radius.json, keyed by the segment fingerprint + formula
    (including the multiplier); the cache is automatically invalidated when segmentation results, the multiplier or the formula change.
    """
    import json
    import os
    from concurrent.futures import ThreadPoolExecutor

    import cv2
    import numpy as np

    mult = _auto_multiplier(cfg)
    FORMULA = f"p99.9*{mult:g}"
    cache_path = cfg.out_root() / "auto_search_radius.json"
    fp = config_fingerprint(cfg, "segment")
    if cache_path.exists():
        try:
            d = json.loads(cache_path.read_text())
            if (d.get("fingerprint") == fp and d.get("formula") == FORMULA
                    and d.get("radius_px")):
                log("infer", f"search_radius_px=auto -> cache hit {d['radius_px']:.1f} px "
                             f"({FORMULA}, n={d.get('n', '?')})")
                return float(d["radius_px"])
        except Exception:
            pass

    # imread each mask to compute the centroid. For 70k+ masks single-threaded throughput is only ~51/s
    # (24 minutes with the GPU idle the whole time), so a thread pool decodes in parallel (cv2 releases the GIL);
    # aggregation strictly follows (video, ID, frame) order, so results are bit-identical to serial execution.
    jobs: list[tuple[str, int, int, Path]] = []
    for v in cfg.videos:
        mdir = masks_for(cfg.out_root(), v.name, v.frames)
        per_id: dict[int, dict[int, Path]] = {}
        for f in sorted(mdir.glob("frame_*_id_*.png")):
            parts = f.stem.split("_")  # frame_000123_id_4
            per_id.setdefault(int(parts[3]), {})[int(parts[1])] = f
        for oid, fmap in per_id.items():
            for fr in sorted(fmap):
                jobs.append((v.name, oid, fr, fmap[fr]))

    def _centroid(job):
        m = cv2.imread(str(job[3]), cv2.IMREAD_GRAYSCALE)
        if m is None:
            return None
        ys, xs = np.nonzero(m)
        if len(xs) == 0:
            return None
        h0, w0 = m.shape[:2]
        return float(xs.mean()), float(ys.mean()), w0, h0

    workers = min(16, os.cpu_count() or 4)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        centroids = list(ex.map(_centroid, jobs, chunksize=64))

    disps: list[float] = []
    prev_by: dict[tuple[str, int], tuple[float, float]] = {}
    for job, c in zip(jobs, centroids):
        if c is None:
            continue
        cx, cy, w0, h0 = c
        key = (job[0], job[1])
        prev = prev_by.get(key)
        if prev is not None:
            dx = (cx - prev[0]) * _TARGET_SIZE / w0
            dy = (cy - prev[1]) * _TARGET_SIZE / h0
            disps.append(float(np.hypot(dx, dy)))
        prev_by[key] = (cx, cy)

    p999 = float(np.percentile(np.asarray(disps), 99.9)) if disps else 0.0
    radius = mult * p999
    if radius <= 0:
        log("infer", "[warn] search_radius_px=auto but no valid displacement could be "
                    "computed from masks; search radius will be disabled (check segmentation outputs)")
    cache_path.write_text(json.dumps(
        {"fingerprint": fp, "formula": FORMULA, "radius_px": radius,
         "p99.9": p999, "multiplier": mult, "n": len(disps)}, indent=2))
    log("infer", f"search_radius_px=auto -> adjacent-frame centroid displacement p99.9 = {p999:.1f} px "
                 f"(n={len(disps)}), radius = {mult:g}x = {radius:.1f} px")
    return radius


def background_path(cfg: ProjectConfig, video: str | None = None) -> Path | None:
    """Clean background available for the video.

    Prefers background/<video>.jpg extracted separately for the video in the prepare stage; old projects only
    have the training-set pooled material/background/background.jpg, so fall back to it.
    """
    prep = cfg.out_root() / "preparation"
    if video:
        p = prep / "background" / f"{video}.jpg"
        if p.is_file():
            return p
    p = prep / "material" / "background" / "background.jpg"
    return p if p.is_file() else None


def _blackout_args(cfg: ProjectConfig, ic: dict, video: str | None = None) -> list:
    """Input-construction arguments for other-instance blackout.

    bg_image: fill other IDs with the corresponding pixels of the clean background, matching training's
    "target pasted on real background"; when the background is missing, fall back to bg_mean so old projects do not break.
    cycle must use the same set of arguments.
    """
    if not ic.get("blackout_other_ids"):
        return []
    fill = str(ic.get("other_id_fill", "bg_image"))
    args = ["--blackout_other_ids"]
    if fill == "bg_image":
        # Newly imported videos may never have run prepare (test videos do not enter the dataset, or auto-prepare
        # returned early with --only): extract their own background on demand before inference/occlusion detection.
        if video:
            v = next((x for x in cfg.videos if x.name == video), None)
            if v is not None:
                ensure_video_background(cfg, v.name, v.frames, log_stage="infer")
        bg = background_path(cfg, video)
        if bg is not None:
            args += ["--background_path", str(bg)]
        else:
            fill = "bg_mean"
    args += ["--other_id_fill", fill]
    # Dilate the erased mask before filling, to absorb anti-aliasing residue at mask borders (2px by default)
    try:
        dil = int(ic.get("blackout_dilate_px", 2))
    except (TypeError, ValueError):
        dil = 2
    if dil > 0:
        args += ["--blackout_dilate_px", str(dil)]
    return args


def _search_radius(cfg: ProjectConfig) -> float | None:
    """Resolve inference.search_radius_px:
    - number > 0 : manually specified
    - 0 / null / key absent : distance limit disabled (default)
    - 'auto' : computed automatically (adjacent-frame centroid displacement p99.9 x 2)
    """
    r = cfg.sec("inference").get("search_radius_px", 0)
    if isinstance(r, str) and r.strip().lower() == "auto":
        return _auto_search_radius_px(cfg)
    return r


def _model_cfg(cfg: ProjectConfig) -> str:
    """Model config used for inference: inference.model_config if set, otherwise inherited from training.model_config;
    backbone is always determined by training.backbone, ensuring it matches the training architecture."""
    return cfg.resolve_model_config(cfg.sec("inference").get("model_config"))


def _anchor_preds_missing(out_dir: Path, anchor_idx: int) -> bool:
    """Whether per-ID predictions for the anchor frame (template frame) are missing."""
    dirs = [d for d in out_dir.glob("id_*") if d.is_dir()] if out_dir.is_dir() else []
    if not dirs:
        return True
    return any(not any(d.glob(f"frameB_{anchor_idx:06d}_*_pred.txt")) for d in dirs)


def _run_one(cfg: ProjectConfig, v, ckpt: Path, gpu: str, out_root: Path) -> None:
    ic = cfg.sec("inference")
    out_dir = out_root / v.name

    # Single-template mode: annotate only one of the identically shaped animals and match its points against every instance in every frame
    shared_template = _use_shared_template(ic, v)
    # Each video may have a different instance count: use the video's own ids, with project-level dataset.ids only as fallback
    vids = cfg.ids_for_video(v.name)
    if str(ic.get("shared_template_mode") or "").strip().lower() == "auto":
        mode = "single" if shared_template else "multi"
        gui_notice("auto_infer_mode", f"{v.name}:{mode}", video=v.name, mode=mode)
    if shared_template:
        pts_path = v.shared_template_points
        if not pts_path:
            raise ValueError(f"[{v.name}] inference.shared_template is enabled but "
                             f"shared_template_points (shared-template annotation) is not configured")
        anchor_frame, anchor_pts = validate_point_json(
            pts_path, kind="anchor", n_frames=_n_frames(v.frames),
            img_wh=frame_size(v.frames))
        if len(anchor_pts) != 1:
            raise ValueError(f"[{v.name}] shared-template annotation must contain exactly 1 ID, "
                             f"got {len(anchor_pts)}: {sorted(anchor_pts)}")
        log("infer", f"[{v.name}] shared-template mode: template ID = {next(iter(anchor_pts))}, "
                     f"will be matched against all {len(vids)} instances")
    else:
        anchor_frame, anchor_pts = validate_point_json(
            v.anchor_points, kind="anchor", n_frames=_n_frames(v.frames),
            img_wh=frame_size(v.frames))
    # Annotations use 0-based logical frame numbers while frame files may start at 00001.png: convert to physical frame numbers and shift mask/output accordingly
    frame_off = _frame_number_offset(v.frames)
    if frame_off:
        log("infer", f"[{v.name}] frame number offset {frame_off}: logical frame 0 = frame file "
                     f"{frame_off:06d}, anchor {anchor_frame} -> {anchor_frame + frame_off}")
    # The inference model architecture must match training: inference.model_config if set, otherwise inherit training.model_config
    model_cfg = _model_cfg(cfg)
    model_cfg_path = REPO / "configs" / "loftr" / f"{model_cfg}.py"
    if not model_cfg_path.exists():
        raise FileNotFoundError(f"model config not found: {model_cfg_path}")
    # Non-single-template mode: --ids must correspond one-to-one to the IDs in the annotation (the inference script requires an anchor for every ID).
    # The video's own ids may be the defaults from project creation; for a single animal with only 1 annotated, passing all IDs
    # would report Missing explicit points for id=2. Use the annotation as authoritative; single-template still uses all this video's instance IDs.
    ids_cmd = vids if shared_template else sorted(k for k, p in anchor_pts.items() if len(p))
    if not shared_template and [str(x) for x in ids_cmd] != [str(x) for x in vids]:
        gui_notice("annotation_ids", f"{v.name}:annotation_ids:{','.join(map(str, ids_cmd))}",
                   video=v.name, configured_ids=list(vids), annotation_ids=list(ids_cmd))
    cmd = [
        sys.executable, str(INFER),
        "--frames_dir", str(v.frames),
        "--masks_dir", str(masks_for(cfg.out_root(), v.name, v.frames)),
        "--anchor_frame", str(anchor_frame + frame_off),
        "--ids", ",".join(str(i) for i in ids_cmd),
        "--id_points", points_to_anchor_spec(anchor_pts),
        "--ckpt_path", str(ckpt),
        "--config_path", str(model_cfg_path),
        "--output_dir", str(out_dir),
        "--gpu_id", str(gpu),
        "--thr", str(ic["thr"]),
        "--maskB_dilate", str(ic["maskB_dilate"]),
    ]
    if frame_off:
        # mask index = physical frame number - offset; output frame numbers are shifted back to 0-based logical frames to align with GT
        cmd += ["--frame_index_offset", str(frame_off),
                "--output_frame_offset", str(frame_off)]
    # Automatically align anchor point IDs to mask IDs (the IDs from the two annotation passes, segmentation and inference, may not match)
    _align = ic.get("auto_align_ids", True)
    if isinstance(_align, str):
        _align = _align.strip().lower() not in ("0", "false", "no", "off")
    if not _align:
        cmd += ["--auto_align_ids", "0"]
    # Distance limit: a number = manual, 'auto' = computed automatically, 0/null = disabled
    r = _search_radius(cfg)
    if r is not None and r > 0:
        cmd += ["--search_radius_px", str(r)]
    # Other-animal blackout (by default fill pixel-wise with the clean background, falling back to the mean when missing)
    cmd += _blackout_args(cfg, ic, v.name)
    # Edge drawing (on by default)
    if not ic["draw_edge"]:
        cmd.append("--no_draw_edge_input")
    else:
        cmd += ["--edge_width", str(ic["edge_width"])]
    # Mask filtering: points outside the current ID maskB (dilated with maskB_dilate=6) become nan.
    # In the script --always_return skips all gating layers (including maskB), so the two must not be passed together.
    mask_filter = ic.get("mask_filter", False)
    if isinstance(mask_filter, str):
        mask_filter = mask_filter.strip().lower() not in ("0", "false", "no", "off", "")
    if mask_filter:
        cmd.append("--filter_by_maskB")
        if ic["always_return"]:
            log("infer", "mask_filter enabled; omitting --always_return so out-of-mask points become nan")
    elif ic["always_return"]:
        cmd.append("--always_return")
    # Mask constraint (match-matrix level): only restricts the coarse/fine candidate sets, input images unchanged.
    match_mask = ic.get("match_mask", False)
    if isinstance(match_mask, str):
        match_mask = match_mask.strip().lower() not in ("0", "false", "no", "off", "")
    if match_mask:
        cmd.append("--match_mask")
    # Single template: one animal's points match all instances
    if shared_template:
        cmd.append("--shared_template")
    # Centroid-point branch (disabled by default; when enabled marker/radius come from config)
    cd = ic.get("centroid_dot") or {}
    if cd.get("enabled"):
        cmd += ["--draw_centroid_dot",
                "--centroid_dot_marker", str(cd.get("marker", "circle")),
                "--centroid_dot_radius_px", str(cd.get("radius_px", 4))]

    # Bidirectional inference: from the template frame, chain-match backwards (forward order) and forwards (reverse order).
    # Matching itself is "template <-> single frame", the two directions are independent, so two passes suffice;
    # in reverse order prev_kpts walks back frame by frame from the template points, and the spatial constraint window still spans only one frame.
    ic_step = max(1, int(ic["step"]))
    nums = _frame_numbers(v.frames)
    anchor_phys = anchor_frame + frame_off
    have = _pred_phys_frames(out_dir, frame_off) if out_dir.is_dir() else set()
    avail = set(nums)
    fwd = [f for f in range(anchor_phys + 1, (nums[-1] + 1) if nums else anchor_phys + 1, ic_step)
           if f in avail]
    bwd = [f for f in range(anchor_phys - 1, (nums[0] - 1) if nums else anchor_phys, -ic_step)
           if f in avail]

    passes = []
    for name, seq, step in (("forward", fwd, ic_step), ("backward", bwd, -ic_step)):
        missing = [f for f in seq if f not in have]
        if missing:
            passes.append((name, seq, step, len(missing)))
    for name, seq, step, n_missing in passes:
        log("infer", f"[{v.name}] {name} pass: frames {seq[0]}..{seq[-1]} "
                     f"(step {step:+d}), {n_missing}/{len(seq)} frames missing")
        pcmd = cmd + ["--start_frame", str(seq[0]), "--end_frame", str(seq[-1]),
                      "--step", str(step)]
        log_path = out_root / (f"{v.name}.log" if name == "forward"
                               else f"{v.name}.backward.log")
        run_cmd(pcmd, log_path=log_path, cwd=REPO)
    # The anchor frame itself is the template and neither pass includes it; run one real template <-> frame match
    # separately so the anchor frame also has per-ID points (the visualization needs them), rather than interpolating from neighbors.
    if anchor_phys in avail and _anchor_preds_missing(out_dir, anchor_frame):
        log("infer", f"[{v.name}] anchor pass: frame {anchor_phys} (template frame, matched separately)")
        run_cmd(cmd + ["--start_frame", str(anchor_phys), "--end_frame", str(anchor_phys),
                       "--step", "1"],
                log_path=out_root / f"{v.name}.anchor.log", cwd=REPO)
    elif not passes:
        log("infer", f"[{v.name}] predictions already cover the whole video, skipping")
    log("infer", f"[{v.name}] -> {out_dir}")


def run(cfg: ProjectConfig, gpus: str = "0", only: str | None = None) -> None:
    ic = cfg.sec("inference")
    ckpt = resolve_ckpt(cfg, ic["ckpt"], _model_cfg(cfg))
    log("infer", f"ckpt = {ckpt.name}")
    out_root = cfg.match_dir()   # match/ (RepVGG) or match_<variant>/
    log("infer", f"predictions -> {out_root}")
    gpu_list = [g.strip() for g in gpus.split(",") if g.strip()]
    only_names = parse_only(only)
    for i, v in enumerate(cfg.videos):
        if only_names and v.name not in only_names:
            continue
        _run_one(cfg, v, ckpt, gpu_list[i % len(gpu_list)], out_root)
