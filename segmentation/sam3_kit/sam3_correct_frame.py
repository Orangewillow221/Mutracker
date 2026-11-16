#!/usr/bin/env python3
"""SAM3 帧级修正重分割 —— 在已有分割结果上追加 prompt 并重新传播。

完全独立实现，**不修改** sam3_track_fused_v3*.py 等既有分割代码，只复用其
无副作用的工具函数（建临时视频、读帧、保存 mask、创建 predictor）。

用途：整段跑完分割后发现某一帧某只动物的 mask 不对，就在该帧补几个正点
（或负点），让 SAM3 在**原有跟踪轨迹**上修正，再把修正后的轨迹传播出去。

工作方式（"重放 + 修正"，即 SAM3 原生 correct-tracked-masks 语义）：
  1. 找到最早一张所有 ID 都有 mask 的帧 S，用【原始 mask】播种（add_new_mask）；
  2. 从 S 正向传播到第一个修正帧 F —— 这一遍只为把跟踪记忆建起来，
     产出的 mask **不落盘**，因此 F 之前的帧仍保持原分割结果；
  3. 在 F 上：未被修正的 ID 再用【原始 mask】锚一次；被修正的 ID 追加正/负点。
     由于该帧此时已被跟踪过，SAM3 会把点提示当作对**已跟踪 mask 的 correction**
     （见 sam3_tracking_predictor 中 is_init_cond_frame 分支），
     即在原 mask 基础上修正，而不是拿点从零重新分割；
  4. 从 F 继续向后传播并落盘，途中遇到其它修正帧就重复第 3 步；
  5. 修正帧**之前**的帧一律不动（从 --from-masks 原样补齐）。
     不做反向传播：反向重跟踪会以明显变差的 mask 覆盖前半段
     （实测 IoU≈0.76、面积缩水约 19%），而修正点本身也不可能改变更早的帧。

用法:
  python sam3_correct_frame.py <frames_dir> <masks_out_dir> <corrections.json> \
      [--from-masks <已有 masks 目录>]

corrections.json:
  {
    "corrections": [
      {"frame_idx": 120,
       "id_points":  {"3": [[x, y], ...]},     # 追加正点（落在目标身上）
       "neg_points": {"3": [[x, y], ...]}}     # 追加负点（落在误检区域）
    ]
  }
  兼容单条无 "corrections" 包裹的写法：{"frame_idx": ..., "id_points": ...}

环境变量（与既有 kit 一致）:
  SAM3_CHECKPOINT  权重路径（缺省用 sam3_track_auto_recover 的默认值）
  SAM3_GPU_ID      在 CUDA_VISIBLE_DEVICES 映射后的逻辑卡号（默认 0）
  SAM3_MAX_FRAMES  可选，限制处理帧数（调试用）
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

# 临时文件放到系统临时目录
_TMP = tempfile.gettempdir()
if os.path.isdir(_TMP):
    tempfile.tempdir = _TMP

import sam3_track_auto_recover as ar  # noqa: E402


def log(msg: str) -> None:
    print(f"[correct] {msg}", flush=True)


def load_corrections(path: Path) -> dict:
    """读取修正点，返回 {frame_idx: {"pos": {id: Nx2}, "neg": {id: Nx2}}}。"""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    items = data.get("corrections") if isinstance(data, dict) and "corrections" in data else [data]

    out: dict = {}
    for it in items:
        if not isinstance(it, dict):
            continue
        fidx = int(it.get("frame_idx", it.get("ann_frame_idx", 0)))
        pos = {int(k): np.asarray(v, dtype=float).reshape(-1, 2)
               for k, v in (it.get("id_points") or {}).items()}
        neg = {int(k): np.asarray(v, dtype=float).reshape(-1, 2)
               for k, v in (it.get("neg_points") or {}).items()}
        # 兼容旧字段名
        for k, v in (it.get("additional_points") or {}).items():
            pos.setdefault(int(k), np.asarray(v, dtype=float).reshape(-1, 2))
        if not pos and not neg:
            continue
        ent = out.setdefault(fidx, {"pos": {}, "neg": {}})
        for k, v in pos.items():
            ent["pos"][k] = np.vstack([ent["pos"][k], v]) if k in ent["pos"] else v
        for k, v in neg.items():
            ent["neg"][k] = np.vstack([ent["neg"][k], v]) if k in ent["neg"] else v
    return dict(sorted(out.items()))


def _mask_path(masks_dir: Path, frame_idx: int, oid: int) -> Path:
    return masks_dir / f"frame_{int(frame_idx):06d}_id_{int(oid)}.png"


def read_mask(masks_dir: Path, frame_idx: int, oid: int):
    p = _mask_path(masks_dir, frame_idx, oid)
    if not p.is_file():
        return None
    m = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
    if m is None:
        return None
    b = m > 127
    return b if int(b.sum()) >= 10 else None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("frames_dir", help="帧目录（00000.png ...）")
    ap.add_argument("masks_out_dir", help="修正后 mask 输出目录")
    ap.add_argument("corrections", help="修正点 JSON")
    ap.add_argument("--from-masks", default=None,
                    help="已有 mask 目录（缺省 = masks_out_dir；若两者不同则只从 from 读，不写入）")
    args = ap.parse_args()

    frames_dir = Path(args.frames_dir)
    out_dir = Path(args.masks_out_dir)
    src_dir = Path(args.from_masks) if args.from_masks else out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    corr = load_corrections(Path(args.corrections))
    if not corr:
        log("修正点为空，退出")
        return 1
    log(f"修正帧: {list(corr)}，来源 masks: {src_dir}")

    frame_files = ar.collect_frame_files(frames_dir)
    if not frame_files:
        raise RuntimeError(f"帧目录没有图片: {frames_dir}")
    n_frames = len(frame_files)
    max_track = int(os.environ.get("SAM3_MAX_FRAMES", "0") or "0")
    if max_track > 0:
        n_frames = min(n_frames, max_track)
    for f in corr:
        if not (0 <= f < n_frames):
            raise RuntimeError(f"修正帧 {f} 越界（视频共 {n_frames} 帧）")

    # ── 收集需要跟踪的 ID：修正点里的 + 修正帧上已有 mask 的 + 片头 mask 的 ──
    def _ids_at(fi: int) -> set:
        s = set()
        for p in src_dir.glob(f"frame_{int(fi):06d}_id_*.png"):
            try:
                s.add(int(p.stem.split("_id_")[-1]))
            except ValueError:
                pass
        return s

    first_corr = min(corr)
    ids = set()
    for f, ent in corr.items():
        ids |= set(ent["pos"]) | set(ent["neg"])
        ids |= _ids_at(f)
    ids |= _ids_at(0)
    if not ids:
        log("没有可用 ID（既无修正点也无已有 mask），退出")
        return 1
    ar.ALL_IDS = sorted(ids)
    ar.save_per_frame_id_masks = True
    ar.per_frame_id_masks_dir = str(out_dir)
    log(f"跟踪 ID: {ar.ALL_IDS}")

    # ── 找重放起点 S：从第一个修正帧前一个帧往回，找最近的"所有 ID 都有 mask"的帧。
    # 必须 S < first_corr：正向重放（含 start 帧）才会覆盖到 first_corr 并把它标记为
    # 已跟踪（frames_already_tracked），修正点才走"在原 mask 上修正"分支而非"从零分割"。
    # 从近处往回找，把重放距离压到最小，避免从片头整段重放。
    seed_idx, best_cov = 0, -1
    for fi in range(first_corr - 1, -1, -1):
        cov = len(ids & _ids_at(fi))
        if cov > best_cov:
            seed_idx, best_cov = fi, cov
        if cov == len(ids):
            break
    log(f"重放起点 S={seed_idx}（{best_cov}/{len(ids)} 个 ID 有原始 mask，"
        f"距首个修正帧 {first_corr - seed_idx} 帧），首个修正帧 F={first_corr}")

    gpu_env = os.environ.get("SAM3_GPU_ID", "0").strip()
    try:
        gpus_to_use = [int(gpu_env)]
    except ValueError:
        gpus_to_use = [0]
    if gpus_to_use[0] >= torch.cuda.device_count():
        gpus_to_use = [0]

    try:
        first = ar._read_rgb(frame_files, 0)
        if first is None:
            raise RuntimeError("无法读取首帧")
        height, width = first.shape[:2]
        log(f"视频 {width}x{height}，共 {len(frame_files)} 帧（处理 {n_frames} 帧）")

        predictor = ar.create_predictor_with_cpu_offload(
            checkpoint_path=ar.checkpoint_path, gpus_to_use=gpus_to_use)
        state = predictor.init_state(
            video_path=str(frames_dir),
            offload_video_to_cpu=True,
            offload_state_to_cpu=True,
            async_loading_frames=True,
        )
        predictor.clear_all_points_in_video(state)
        log("推理状态就绪")

        # ── 1. 在重放起点 S 用原始 mask 播种 ──
        seeded = []
        for oid in ar.ALL_IDS:
            m = read_mask(src_dir, seed_idx, oid)
            if m is None:
                continue
            predictor.add_new_mask(
                inference_state=state, frame_idx=seed_idx, obj_id=int(oid),
                mask=torch.from_numpy(m.astype(np.float32)),
            )
            seeded.append(oid)
        log(f"  S={seed_idx}: {len(seeded)} 个 ID 用原始 mask 播种 {seeded}")
        if not seeded:
            raise RuntimeError("重放起点没有任何原始 mask，无法建立跟踪记忆")

        n_written = 0

        def _propagate(start: int, count: int, reverse: bool, save: bool) -> int:
            """传播一段。save=False 时只建跟踪记忆，不落盘。"""
            nonlocal n_written
            if count <= 0:
                return 0
            n = 0
            for frame_idx, obj_ids, _, video_res_masks, _ in predictor.propagate_in_video(
                    state, start_frame_idx=start, max_frame_num_to_track=count,
                    reverse=reverse, propagate_preflight=True):
                if save:
                    d = {}
                    for i, oid in enumerate(obj_ids):
                        mt = video_res_masks[i]
                        if hasattr(mt, "detach"):
                            mt = mt.detach()
                        d[int(oid)] = ar.mask_to_uint8((mt > 0.0).cpu().numpy())
                    ar._save_frame_masks(int(frame_idx), d)
                    n_written += 1
                n += 1
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            return n

        def _apply_correction(f: int, ent: dict, seed_others: bool) -> None:
            """在已被跟踪过的帧上修正：非修正 ID 可重新锚原始 mask，修正 ID 追加点。"""
            nonlocal n_written
            corrected = set(ent["pos"]) | set(ent["neg"])
            if seed_others:
                anchored = []
                for oid in ar.ALL_IDS:
                    if oid in corrected:
                        continue
                    m = read_mask(src_dir, f, oid)
                    if m is None:
                        continue
                    predictor.add_new_mask(
                        inference_state=state, frame_idx=f, obj_id=int(oid),
                        mask=torch.from_numpy(m.astype(np.float32)),
                    )
                    anchored.append(oid)
                log(f"  frame {f}: {len(anchored)} 个 ID 重新锚原始 mask")
            for oid in sorted(corrected):
                pos = ent["pos"].get(oid)
                neg = ent["neg"].get(oid)
                pts = np.vstack([p for p in (pos, neg) if p is not None and len(p)])
                labs = np.concatenate([
                    np.ones(len(pos), dtype=np.int32) if pos is not None and len(pos) else np.zeros(0, np.int32),
                    np.zeros(len(neg), dtype=np.int32) if neg is not None and len(neg) else np.zeros(0, np.int32),
                ])
                was_tracked = f in state.get("frames_already_tracked", {})
                rec = ar._add_points(predictor, state, f, int(oid), pts, labs, width, height)
                if rec is not None:
                    ar._save_frame_masks(f, {int(oid): rec})
                    n_written += 1
                log(f"  frame {f}: ID{oid} {'在原轨迹上修正' if was_tracked else '无历史轨迹，仅点提示'}"
                    f"（{len(pos) if pos is not None else 0} 正 / {len(neg) if neg is not None else 0} 负）")
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        # ── 2. 正向重放到第一个修正帧（只建记忆，不落盘）──
        if first_corr > seed_idx:
            n = _propagate(seed_idx, first_corr - seed_idx, reverse=False, save=False)
            log(f"重放完成（{seed_idx} -> {first_corr - 1}，{n} 帧，不落盘）")

        # ── 3. 逐帧修正 + 继续传播（只向后，不前向回写）──
        prev = first_corr
        _apply_correction(first_corr, corr[first_corr], seed_others=True)

        for f in sorted(corr):
            if f == first_corr:
                continue
            n = _propagate(prev, f - prev, reverse=False, save=True)
            log(f"正向传播 {prev} -> {f - 1}（{n} 帧）")
            _apply_correction(f, corr[f], seed_others=False)
            prev = f

        n = _propagate(prev, n_frames - prev, reverse=False, save=True)
        log(f"正向传播完成（{prev} -> {n_frames - 1}，{n} 帧）")

        # ── 4. 未覆盖的帧/ID：从来源目录补齐（保证目录完整）──
        copied = 0
        if src_dir.resolve() != out_dir.resolve():
            for fi in range(n_frames):
                for oid in ar.ALL_IDS:
                    dst = _mask_path(out_dir, fi, oid)
                    if dst.exists():
                        continue
                    src = _mask_path(src_dir, fi, oid)
                    if src.is_file():
                        shutil.copy2(src, dst)
                        copied += 1
        log(f"完成：写入 {n_written} 帧（传播），补齐 {copied} 个 mask 文件 -> {out_dir}")
        return 0
    finally:
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass


if __name__ == "__main__":
    # main() 内部 stdout 已 flush；用 os._exit 跳过 Python 正常退出流程，
    # 避免 atexit handler 先销毁 CUDA context 但残留 GPU tensor 析构时
    # 访问已销毁 C++ context 触发 std::terminate → SIGABRT
    # （offload_state_to_cpu=True 会改变 GPU/CPU tensor 混合比例，
    #  更容易暴露这个 PyTorch 退出时序 bug）。
    _rc = 1
    try:
        _rc = main() or 0
    finally:
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass
        os._exit(_rc)
