"""Stage 4: 在测试视频上传播推理。

距离限制 / 他虫遮挡 / 描边宽度 全部由 project config 的 inference 段控制。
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

# 与 multimouse_match_anchor_to_all_frames.py --target_size 默认值一致（约束半径定义在该空间）
_TARGET_SIZE = 832.0

_FRAME_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def _as_bool(v, default: bool = False) -> bool:
    """YAML 里可能写成 true / "true" / 1 / "no" 等。"""
    if v is None:
        return default
    if isinstance(v, str):
        return v.strip().lower() not in ("0", "false", "no", "off", "")
    return bool(v)


def _use_shared_template(ic: dict, v) -> bool:
    """本次推理是否用单模板。

    GUI 按标注方式显式传 on/off；auto / 未指定时逐视频判断：
    该视频存在单模板标注文件就用单模板，否则用多模板。
    """
    mode = str(ic.get("shared_template_mode") or "").strip().lower()
    if mode == "on":
        return True
    if mode == "off":
        return False
    if mode == "auto":
        p = v.shared_template_points
        return bool(p) and Path(p).is_file()
    # 未设置 mode：沿用 legacy shared_template 开关；两者都没写时按
    # shared_template_points 文件是否存在自动判断。必须和 pipeline 状态检查
    # 的 _pts_key 一致，否则界面显示就绪、实际推理却去找 anchor_points。
    if "shared_template" in ic:
        return _as_bool(ic.get("shared_template"))
    p = v.shared_template_points
    return bool(p) and Path(p).is_file()


def _frame_numbers(frames_dir: Path) -> list[int]:
    """帧目录里所有（按文件名数字排序的）物理帧号。"""
    nums: list[int] = []
    for p in Path(frames_dir).iterdir():
        if p.is_file() and p.suffix.lower() in _FRAME_EXTS:
            m = re.fullmatch(r"0*(\d+)", p.stem)
            if m:
                nums.append(int(m.group(1)))
    return sorted(nums)


def _frame_number_offset(frames_dir: Path) -> int:
    """帧文件名数字 → SAM3 逻辑帧号 的偏移量（物理帧号 = 逻辑帧号 + offset）。

    SAM3 按文件名排序依次处理帧，mask 编号 0,1,2...；标注/GT 用的也是这套
    0 起的逻辑帧号。但原始帧目录常见 00001.png 起（1-based），此时
    offset = 1，需要同时偏移 anchor_frame、mask 索引和输出帧号。
    """
    nums = _frame_numbers(frames_dir)
    return min(nums) if nums else 0


def _pred_phys_frames(out_dir: Path, frame_off: int) -> set[int]:
    """已有预测覆盖的物理帧号（预测文件名里是逻辑帧号，加回偏移）。"""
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
    """auto 半径乘数：环境变量 TAP_AUTO_RADIUS_MULT 优先（便于扫描），
    否则取 inference.search_radius_auto_multiplier，默认 2。"""
    import os
    env = os.environ.get("TAP_AUTO_RADIUS_MULT")
    if env:
        return float(env)
    return float(cfg.sec("inference").get("search_radius_auto_multiplier", 2))


def _auto_search_radius_px(cfg: ProjectConfig) -> float:
    """自动计算距离约束半径：所有测试视频 × 所有 ID 的 mask 质心
    相邻帧位移的 p99.9 × multiplier，换算到 832 推理空间。

    用 p99.9 而非 max：单帧分割粘连/伪影会产生离群大位移（7worm 实测
    max=40px 而 p99.9=3.2px），分位数对伪影稳健。

    结果缓存于 out_root/auto_search_radius.json，以 segment 指纹 + 公式
    （含乘数）为 key；分割结果、乘数或公式变化时缓存自动失效。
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

    # 逐张 imread 求质心。7 万+ 张 mask 单线程只有 ~51 张/秒（24 分钟，GPU 全程 0%），
    # 这里用线程池并行解码（cv2 解码释放 GIL）；聚合严格按 (视频, ID, 帧号) 顺序，
    # 结果与串行逐位一致。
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
    """该视频可用的纯净背景。

    优先用 prepare 阶段为该视频单独提取的 background/<video>.jpg；老项目只有
    训练集池化的 material/background/background.jpg，退回它。
    """
    prep = cfg.out_root() / "preparation"
    if video:
        p = prep / "background" / f"{video}.jpg"
        if p.is_file():
            return p
    p = prep / "material" / "background" / "background.jpg"
    return p if p.is_file() else None


def _blackout_args(cfg: ProjectConfig, ic: dict, video: str | None = None) -> list:
    """其他实例遮挡的输入构造参数。

    bg_image：把其他 ID 填回纯净背景的对应像素，与训练「目标贴真实背景」一致；
    背景缺失时回退 bg_mean，保证老项目不崩。cycle 必须走同一套参数。
    """
    if not ic.get("blackout_other_ids"):
        return []
    fill = str(ic.get("other_id_fill", "bg_image"))
    args = ["--blackout_other_ids"]
    if fill == "bg_image":
        # 新导入的视频可能没跑过 prepare（test 视频不进数据集，或 auto-prepare
        # 带 --only 提前返回）：推理/遮挡检测前按需补一张自己的背景。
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
    # 填充前膨胀被抹掉的 mask，吃掉 mask 边界的抗锯齿残留（默认 2px）
    try:
        dil = int(ic.get("blackout_dilate_px", 2))
    except (TypeError, ValueError):
        dil = 2
    if dil > 0:
        args += ["--blackout_dilate_px", str(dil)]
    return args


def _search_radius(cfg: ProjectConfig) -> float | None:
    """解析 inference.search_radius_px：
    - 数字 > 0 : 手动指定
    - 0 / null / 不设置该键 : 关闭距离限制（默认）
    - 'auto' : 自动计算（相邻帧质心位移 p99.9 × 2）
    """
    r = cfg.sec("inference").get("search_radius_px", 0)
    if isinstance(r, str) and r.strip().lower() == "auto":
        return _auto_search_radius_px(cfg)
    return r


def _model_cfg(cfg: ProjectConfig) -> str:
    """推理用模型配置：inference.model_config 优先，否则继承 training.model_config；
    backbone 统一由 training.backbone 决定，保证与训练结构一致。"""
    return cfg.resolve_model_config(cfg.sec("inference").get("model_config"))


def _anchor_preds_missing(out_dir: Path, anchor_idx: int) -> bool:
    """anchor 帧（模板帧）的逐 ID 预测是否缺失。"""
    dirs = [d for d in out_dir.glob("id_*") if d.is_dir()] if out_dir.is_dir() else []
    if not dirs:
        return True
    return any(not any(d.glob(f"frameB_{anchor_idx:06d}_*_pred.txt")) for d in dirs)


def _run_one(cfg: ProjectConfig, v, ckpt: Path, gpu: str, out_root: Path) -> None:
    ic = cfg.sec("inference")
    out_dir = out_root / v.name

    # 单模板模式：所有形态相同的动物只标一只，用它的点跟每帧每个实例分别匹配
    shared_template = _use_shared_template(ic, v)
    # 每个视频的实例数可能不同：以该视频自己的 ids 为准，项目级 dataset.ids 只兜底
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
    # 标注是 0 起逻辑帧号，而帧文件可能从 00001.png 起：转换到物理帧号并同步 mask/输出偏移
    frame_off = _frame_number_offset(v.frames)
    if frame_off:
        log("infer", f"[{v.name}] frame number offset {frame_off}: logical frame 0 = frame file "
                     f"{frame_off:06d}, anchor {anchor_frame} -> {anchor_frame + frame_off}")
    # 推理模型结构必须与训练一致：优先 inference.model_config，否则继承 training.model_config
    model_cfg = _model_cfg(cfg)
    model_cfg_path = REPO / "configs" / "loftr" / f"{model_cfg}.py"
    if not model_cfg_path.exists():
        raise FileNotFoundError(f"model config not found: {model_cfg_path}")
    # 非单模板模式：--ids 必须和标注里的 ID 一一对应（推理脚本要求每个 ID 都有锚点）。
    # 视频自己的 ids 可能是建项目时的默认值；单只动物、只标了 1 只时若仍传全部 ID，
    # 会报 Missing explicit points for id=2。以标注为准，单模板仍用该视频全部实例 ID。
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
        # mask 索引 = 物理帧号 - offset；输出帧号同步回 0 起逻辑帧号，与 GT 对齐
        cmd += ["--frame_index_offset", str(frame_off),
                "--output_frame_offset", str(frame_off)]
    # anchor 点 ID 自动对齐到 mask ID（分割与推理两次标注的 ID 可能对不上）
    _align = ic.get("auto_align_ids", True)
    if isinstance(_align, str):
        _align = _align.strip().lower() not in ("0", "false", "no", "off")
    if not _align:
        cmd += ["--auto_align_ids", "0"]
    # 距离限制：数字=手动，'auto'=自动计算，0/null=关闭
    r = _search_radius(cfg)
    if r is not None and r > 0:
        cmd += ["--search_radius_px", str(r)]
    # 他虫遮挡（默认用纯净背景逐像素填充，缺失自动回退均值）
    cmd += _blackout_args(cfg, ic, v.name)
    # 描边（默认开）
    if not ic["draw_edge"]:
        cmd.append("--no_draw_edge_input")
    else:
        cmd += ["--edge_width", str(ic["edge_width"])]
    # mask 过滤：落在当前 ID maskB（膨胀 maskB_dilate=6）外的点记 nan。
    # 脚本里 --always_return 会跳过所有门控层（含 maskB），所以两者不能同时传。
    mask_filter = ic.get("mask_filter", False)
    if isinstance(mask_filter, str):
        mask_filter = mask_filter.strip().lower() not in ("0", "false", "no", "off", "")
    if mask_filter:
        cmd.append("--filter_by_maskB")
        if ic["always_return"]:
            log("infer", "mask_filter enabled; omitting --always_return so out-of-mask points become nan")
    elif ic["always_return"]:
        cmd.append("--always_return")
    # mask 约束（匹配矩阵级）：只限制 coarse/fine 的候选集合，不改输入图像。
    match_mask = ic.get("match_mask", False)
    if isinstance(match_mask, str):
        match_mask = match_mask.strip().lower() not in ("0", "false", "no", "off", "")
    if match_mask:
        cmd.append("--match_mask")
    # 单模板：一只动物的点匹配所有实例
    if shared_template:
        cmd.append("--shared_template")
    # 质心点分支（默认关闭；开启时 marker/radius 来自 config）
    cd = ic.get("centroid_dot") or {}
    if cd.get("enabled"):
        cmd += ["--draw_centroid_dot",
                "--centroid_dot_marker", str(cd.get("marker", "circle")),
                "--centroid_dot_radius_px", str(cd.get("radius_px", 4))]

    # 双向推理：从模板帧分别向后（正序）和向前（倒序）链式匹配。
    # 匹配本身是「模板 ↔ 单帧」，两个方向互不依赖，分两趟跑即可；
    # 倒序时 prev_kpts 从模板点出发逐帧回退，空间约束窗口仍然只跨一帧。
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
    # anchor 帧本身是模板，前后两趟都不包含它；单独用模板 ↔ 该帧做一次真实匹配，
    # 让 anchor 帧也有逐 ID 的点（可视化需要），而不是用相邻帧插值。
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
    out_root = cfg.match_dir()   # match/ (RepVGG) 或 match_<变体>/
    log("infer", f"predictions -> {out_root}")
    gpu_list = [g.strip() for g in gpus.split(",") if g.strip()]
    only_names = parse_only(only)
    for i, v in enumerate(cfg.videos):
        if only_names and v.name not in only_names:
            continue
        _run_one(cfg, v, ckpt, gpu_list[i % len(gpu_list)], out_root)
