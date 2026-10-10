"""Stage 4: 在测试视频上传播推理。

距离限制 / 他虫遮挡 / 描边宽度 全部由 project config 的 inference 段控制。
"""
from __future__ import annotations

import sys
from pathlib import Path

from ..config import ProjectConfig
from ..formats import load_point_json, points_to_anchor_spec
from ..util import config_fingerprint, log, run_cmd
from .prepare import masks_for
from .train import resolve_ckpt

REPO = Path(__file__).resolve().parents[2]
INFER = REPO / "inference" / "multimouse_match_anchor_to_all_frames.py"

# 与 multimouse_match_anchor_to_all_frames.py --target_size 默认值一致（约束半径定义在该空间）
_TARGET_SIZE = 832.0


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
                log("infer", f"search_radius_px=auto -> 缓存命中 {d['radius_px']:.1f} px "
                             f"（{FORMULA}，n={d.get('n', '?')}）")
                return float(d["radius_px"])
        except Exception:
            pass

    disps: list[float] = []
    for v in cfg.test_videos:
        mdir = masks_for(cfg.out_root(), v.name)
        per_id: dict[int, dict[int, Path]] = {}
        for f in sorted(mdir.glob("frame_*_id_*.png")):
            parts = f.stem.split("_")  # frame_000123_id_4
            per_id.setdefault(int(parts[3]), {})[int(parts[1])] = f
        for oid, fmap in per_id.items():
            prev = None  # (cx, cy) 上一个有 mask 的帧
            for fr in sorted(fmap):
                m = cv2.imread(str(fmap[fr]), cv2.IMREAD_GRAYSCALE)
                if m is None:
                    continue
                ys, xs = np.nonzero(m)
                if len(xs) == 0:
                    continue
                h0, w0 = m.shape[:2]
                cx, cy = float(xs.mean()), float(ys.mean())
                if prev is not None:
                    dx = (cx - prev[0]) * _TARGET_SIZE / w0
                    dy = (cy - prev[1]) * _TARGET_SIZE / h0
                    disps.append(float(np.hypot(dx, dy)))
                prev = (cx, cy)

    p999 = float(np.percentile(np.asarray(disps), 99.9)) if disps else 0.0
    radius = mult * p999
    if radius <= 0:
        log("infer", "[warn] search_radius_px=auto 但未从 mask 算出有效位移，"
                    "距离限制将关闭（请检查 segmentation 产物）")
    cache_path.write_text(json.dumps(
        {"fingerprint": fp, "formula": FORMULA, "radius_px": radius,
         "p99.9": p999, "multiplier": mult, "n": len(disps)}, indent=2))
    log("infer", f"search_radius_px=auto -> 相邻帧质心位移 p99.9 = {p999:.1f} px "
                 f"（n={len(disps)}），半径取 {mult:g} 倍 = {radius:.1f} px")
    return radius


def _search_radius(cfg: ProjectConfig) -> float | None:
    """解析 inference.search_radius_px：
    - 数字 > 0 : 手动指定
    - 'auto' 或不设置该键 : 自动计算（相邻帧质心位移 p99.9 × 2）
    - 0 / null : 关闭距离限制
    """
    r = cfg.sec("inference").get("search_radius_px", "auto")
    if isinstance(r, str) and r.strip().lower() == "auto":
        return _auto_search_radius_px(cfg)
    return r


def _model_cfg(cfg: ProjectConfig) -> str:
    """推理用模型配置：inference.model_config 优先，否则继承 training.model_config。"""
    ic0 = cfg.sec("inference")
    return ic0.get("model_config") or cfg.model_config()


def _run_one(cfg: ProjectConfig, v, ckpt: Path, gpu: str, out_root: Path) -> None:
    ic = cfg.sec("inference")
    out_dir = out_root / v.name
    if out_dir.is_dir() and any(out_dir.glob("id_*/frameB_*_pred.txt")):
        log("infer", f"[{v.name}] 已存在预测，跳过（删除目录可重跑）")
        return

    anchor_frame, anchor_pts = load_point_json(v.anchor_points)
    # 推理模型结构必须与训练一致：优先 inference.model_config，否则继承 training.model_config
    model_cfg = _model_cfg(cfg)
    model_cfg_path = REPO / "configs" / "loftr" / f"{model_cfg}.py"
    if not model_cfg_path.exists():
        raise FileNotFoundError(f"模型配置不存在: {model_cfg_path}")
    cmd = [
        sys.executable, str(INFER),
        "--frames_dir", str(v.frames),
        "--masks_dir", str(masks_for(cfg.out_root(), v.name)),
        "--anchor_frame", str(anchor_frame),
        "--ids", ",".join(str(i) for i in cfg.ids),
        "--id_points", points_to_anchor_spec(anchor_pts),
        "--ckpt_path", str(ckpt),
        "--config_path", str(model_cfg_path),
        "--output_dir", str(out_dir),
        "--gpu_id", str(gpu),
        "--thr", str(ic["thr"]),
        "--step", str(ic["step"]),
        "--maskB_dilate", str(ic["maskB_dilate"]),
    ]
    # 距离限制：数字=手动，'auto'=自动计算，0/null=关闭
    r = _search_radius(cfg)
    if r is not None and r > 0:
        cmd += ["--search_radius_px", str(r)]
    # 他虫遮挡
    if ic["blackout_other_ids"]:
        cmd += ["--blackout_other_ids", "--other_id_fill", ic["other_id_fill"]]
    # 描边（默认开）
    if not ic["draw_edge"]:
        cmd.append("--no_draw_edge_input")
    else:
        cmd += ["--edge_width", str(ic["edge_width"])]
    if ic["always_return"]:
        cmd.append("--always_return")
    # 质心点分支（默认关闭；开启时 marker/radius 来自 config）
    cd = ic.get("centroid_dot") or {}
    if cd.get("enabled"):
        cmd += ["--draw_centroid_dot",
                "--centroid_dot_marker", str(cd.get("marker", "circle")),
                "--centroid_dot_radius_px", str(cd.get("radius_px", 4))]

    run_cmd(cmd, log_path=out_root / f"{v.name}.log", cwd=REPO)
    log("infer", f"[{v.name}] -> {out_dir}")


def run(cfg: ProjectConfig, gpus: str = "0", only: str | None = None) -> None:
    ic = cfg.sec("inference")
    ckpt = resolve_ckpt(cfg, ic["ckpt"], _model_cfg(cfg))
    log("infer", f"ckpt = {ckpt.name}")
    out_root = cfg.match_dir()   # match/ (RepVGG) 或 match_<变体>/
    log("infer", f"预测输出 -> {out_root}")
    gpu_list = [g.strip() for g in gpus.split(",") if g.strip()]
    for i, v in enumerate(cfg.test_videos):
        if only and v.name != only:
            continue
        _run_one(cfg, v, ckpt, gpu_list[i % len(gpu_list)], out_root)
