"""任务进度估算。

流水线脚本不打桩，用「磁盘产物计数 + 日志解析」估算：
  - segment：mask 覆盖帧数 / 总帧数（mask 命名 frame_000123_id_3.png）
  - prepare：material 素材对数 / (总帧数 × ID 数)
  - train  ：日志 Epoch N（或已有 ckpt 的 epoch）/ training.epochs
  - infer  ：预测文件数 / 总帧数
  - cycle  ：*_cycle.txt 覆盖帧数 / 预测帧数
  - smooth ：<video>_smooth 下的预测帧数 / 原始预测帧数
  - eval   ：日志里已打印 RMSE 的视频数 / 带 gt 的测试视频数
stage=all 时按日志里最后一个 "===== stage: X =====" 判断当前子阶段。

计数一律带 2 秒缓存，SSE 每 0.5 秒刷新也不会反复扫盘。
"""
from __future__ import annotations

import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

_CACHE: Dict[str, tuple] = {}
_TTL = 2.0

_MASK_RE = re.compile(r"frame_(\d+)_id_\d+\.png$")
_PRED_RE = re.compile(r"frameB_(\d+)_id_\d+_pred\.txt$")
_CYCLE_RE = re.compile(r"frameB_(\d+)_id_\d+_cycle\.txt$")
_STAGE_RE = re.compile(r"=====\s*stage:\s*(\w+)\s*=====")
# 只匹配独立的 "Epoch N"（tqdm 进度条 / epoch 结束提示）。
# 必须排除 "<xxx>_epoch 1" 这类参数名：训练日志开头会回显整条命令，
# 其中 --check_val_every_n_epoch 1 会被误当成已完成 1 个 epoch，
# 导致进度条一上来就显示 epoch 2。
_EPOCH_RE = re.compile(r"(?<![A-Za-z0-9_])[Ee]poch\s+(\d+)")
_STAGES = ["segment", "prepare", "train", "infer", "cycle", "smooth", "eval", "correct"]


def _cached(key: str, fn) -> Any:
    now = time.time()
    hit = _CACHE.get(key)
    if hit and now - hit[0] < _TTL:
        return hit[1]
    try:
        val = fn()
    except OSError:
        val = 0
    _CACHE[key] = (now, val)
    return val


def _n_files(d: Path) -> int:
    if not d.is_dir():
        return 0
    return _cached(f"n::{d}", lambda: sum(1 for e in os.scandir(d) if e.is_file()))


def _mask_frames(d: Path) -> int:
    if not d.is_dir():
        return 0

    def go() -> int:
        seen = set()
        with os.scandir(d) as it:
            for e in it:
                m = _MASK_RE.search(e.name)
                if m:
                    seen.add(m.group(1))
        return len(seen)

    return _cached(f"mask::{d}", go)


def _n_glob(d: Path, pattern: str) -> int:
    if not d.is_dir():
        return 0
    return _cached(f"glob::{d}::{pattern}", lambda: sum(1 for _ in d.glob(pattern)))


def _pred_frames(d: Path) -> int:
    """已推理帧数：每帧每个 ID 各写一个 *_pred.txt，必须按帧号去重，
    否则 n_ids（默认 5）倍的重复计数会让进度条快 5 倍。"""
    if not d.is_dir():
        return 0

    def go() -> int:
        seen = set()
        for p in d.rglob("*_pred.txt"):
            m = _PRED_RE.search(p.name)
            if m:
                seen.add(m.group(1))
        return len(seen)

    return _cached(f"predf::{d}", go)


def _cycle_frames(d: Path) -> int:
    """已算完循环一致性的帧数（每个 ID 每帧一个 *_cycle.txt）。"""
    if not d.is_dir():
        return 0

    def go() -> int:
        seen = set()
        for p in d.rglob("*_cycle.txt"):
            m = _CYCLE_RE.search(p.name)
            if m:
                seen.add(m.group(1))
        return len(seen)

    return _cached(f"cyclef::{d}", go)


def _current_stage(stage: str, lines: List[str]) -> str:
    """日志里最后一个 stage 标记优先。

    单阶段任务也会打标记（run_pipeline 每个阶段都打 "===== stage: X ====="）；
    train/infer 自动补跑 prepare 时，job.stage 仍是 train，但日志里会先出现
    prepare，必须跟着切到 prepare 的进度口径，否则进度条会显示上一次训练的 epoch。
    """
    cur = None
    for ln in lines:
        m = _STAGE_RE.search(ln)
        if m:
            cur = m.group(1)
    return cur or ("segment" if stage == "all" else stage)


def _max_epoch(lines: List[str], log_dir: Path) -> int:
    ep = -1
    for ln in lines:
        for m in _EPOCH_RE.finditer(ln):
            ep = max(ep, int(m.group(1)))
    if log_dir.is_dir():
        for ck in log_dir.glob("version_*/checkpoints/epoch=*.ckpt"):
            m = re.search(r"epoch=(\d+)", ck.name)
            if m:
                ep = max(ep, int(m.group(1)))
    return ep


def _first_correction_frame(cfg_path: Path, video_name: str) -> Optional[int]:
    """首个修正帧：correct 只重写这一帧到片尾，之前的帧保持原 mask。"""
    p = cfg_path.parent / "annotations" / f"video_{video_name}_correct_points.json"
    if not p.is_file():
        return None

    def go() -> Optional[int]:
        import json

        d = json.loads(p.read_text(encoding="utf-8"))
        items = d.get("corrections") if isinstance(d, dict) else None
        if items is None:
            items = [d]
        frames = []
        for i in items:
            if not isinstance(i, dict):
                continue
            f = i.get("frame_idx", i.get("frame"))
            if f is not None:
                frames.append(int(f))
        return min(frames) if frames else None

    try:
        return _cached(f"corrf::{p}", go)
    except (OSError, ValueError):
        return None


def compute_progress(project: str, stage: str, only: Optional[str],
                     lines: List[str]) -> Optional[Dict[str, Any]]:
    from .project_paths import load_project

    ref = load_project(project)
    raw = ref.raw
    ds = raw.get("dataset") or {}
    vids = ds.get("videos") or (ds.get("train_videos") or []) + (ds.get("test_videos") or [])
    names = {x.strip() for x in only.split(",") if x.strip()} if only else None
    videos = [v for v in vids if not names or v.get("name") in names]
    n_ids = max(len(ds.get("ids") or []), 1)
    if not videos:
        return None
    cur_stage = _current_stage(stage, lines)

    n_frames = sum(_n_files(ref.resolve(v["frames"])) for v in videos if v.get("frames"))
    seg_frames = sum(_mask_frames(ref.out / "segmentation" / (v.get("name") or "") / "masks")
                     for v in videos)

    cur = total = 0
    label = ""
    if cur_stage == "segment":
        cur, total = seg_frames, n_frames
        label = f"Segmented {seg_frames}/{n_frames} frames"
    elif cur_stage == "prepare":
        pairs = _n_glob(ref.out / "preparation" / "material", "*_mask.png")
        total = n_frames * n_ids
        cur = pairs
        label = f"Materials {pairs}/{total} pairs"
    elif cur_stage == "train":
        epochs = int((raw.get("training") or {}).get("epochs") or 0)
        ep = _max_epoch(lines, ref.log_dir)
        # Lightning 的 epoch 是 0 起编号，显示改 1 起；train 阶段至少算第 1 轮，
        # 避免第一个进度条出现前显示 "epoch 0"。
        done = max(ep + 1, 1)
        cur, total = done, epochs
        label = f"epoch {done}/{epochs}"
    elif cur_stage == "infer":
        cur = sum(_pred_frames(ref.match_dir / (v.get("name") or "")) for v in videos)
        total = n_frames
        label = f"Inferred {cur}/{total} frames"
    elif cur_stage == "cycle":
        # 反向匹配为每帧每 ID 写一个 *_cycle.txt，按帧去重
        cur = sum(_cycle_frames(ref.match_dir / (v.get("name") or "")) for v in videos)
        total = sum(_pred_frames(ref.match_dir / (v.get("name") or "")) for v in videos) or n_frames
        label = f"Cycle checked {cur}/{total} frames"
    elif cur_stage == "eval":
        # 每个视频评估完打印一行 "... RMSE(all)=..."；总数取带 gt 的测试视频数。
        # eval 不接 --only（stage=all 时也会评估所有 gt 视频），所以不按 only 过滤。
        total = sum(1 for v in vids if v.get("gt"))
        cur = min(sum(1 for ln in lines if "RMSE(all)=" in ln), total)
        label = f"Evaluated {cur}/{total} videos"
    elif cur_stage == "smooth":
        # 平滑产物另写在 <video>_smooth，进度按已平滑帧数 / 原始预测帧数
        cur = sum(_pred_frames(ref.match_dir / f"{v.get('name')}_smooth") for v in videos)
        total = sum(_pred_frames(ref.match_dir / (v.get("name") or "")) for v in videos) or n_frames
        label = f"Smoothed {cur}/{total} frames"
    elif cur_stage == "correct":
        # 修正只重写「首个修正帧 → 片尾」，进度条按这一段计，而不是整段视频
        fixed = 0
        total = 0
        for v in videos:
            name = v.get("name") or ""
            n = _n_files(ref.resolve(v["frames"])) if v.get("frames") else 0
            first = _first_correction_frame(ref.cfg_path, name)
            if n <= 0 or first is None:
                continue
            span = max(n - first, 0)
            done = _mask_frames(ref.out / "segmentation" / name / "masks_corrected")
            fixed += min(done, span)
            total += span
        if total <= 0:  # 拿不到修正帧信息时退回整段
            fixed = sum(_mask_frames(ref.out / "segmentation" / (v.get("name") or "") / "masks_corrected")
                        for v in videos)
            total = n_frames
        label = f"Corrected {fixed}/{total} frames (from first correction frame)"
        cur = fixed

    if total <= 0:
        return None

    # 运行中最多显示 99%：分割多 pass、末尾落盘都还没真正结束，
    # 100% 留给任务状态变 done 时由 jobs.refresh_progress 补上。
    pct = min(round(min(cur / total, 1.0) * 100, 1), 99.0)
    return {
        "stage": cur_stage,
        "stage_index": (_STAGES.index(cur_stage) + 1) if cur_stage in _STAGES else 0,
        "n_stages": len(_STAGES),
        "cur": int(min(cur, total)),
        "total": int(total),
        "pct": pct,
        "label": label,
    }
