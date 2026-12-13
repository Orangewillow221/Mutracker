#!/usr/bin/env python3
"""单帧自动发现同类实例（SAM3 的 PCS / visual-prompt 能力）。

流程：用户在一只动物上打了点（或已经有该帧的分割 mask）→ 取这只的框当样例 →
一次前向得到这一帧上所有同类实例的掩码、分数和"最靠内"的代表点。
另外提供 action=auto_seed：按同一批文字候选自动挑提示词与播种帧，产出 prompt_points。
产出的只是**候选点**，供前端确认后才写入 prompt_points，本脚本不碰任何标注文件。

两种用法：
  单次：--frames_dir ... --frame 123 --source_id 1 --out_json out.json
  常驻：--serve（从 stdin 逐行读 JSON 请求、逐行写 JSON 结果）
        常驻是为了避免每次点击都重新加载 SAM3（加载一次要几十秒）。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
KIT = REPO_ROOT / "segmentation" / "sam3_kit"
if str(KIT) not in sys.path:
    sys.path.insert(0, str(KIT))

# 与 CLI / GUI 共用同一套权重解析优先级（standalone 未传 --ckpt_path 时的兜底）
from checkpoint_resolver import resolve_sam3_ckpt

_FRAME_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def list_frames(frames_dir: Path) -> List[Path]:
    return sorted(p for p in frames_dir.iterdir()
                  if p.is_file() and p.suffix.lower() in _FRAME_EXTS)


def read_mask(path: Path) -> Optional[np.ndarray]:
    m = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if m is None:
        return None
    m = m > 127
    return m if m.any() else None


def mask_bbox(m: np.ndarray) -> List[float]:
    ys, xs = np.nonzero(m)
    return [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())]


def segment_exemplar(proc, state: Dict, points: np.ndarray, min_area: int) -> tuple[np.ndarray, float]:
    """先用 SAM3 的点提示分割出样例动物，再从候选中选质量最高的 mask。"""
    masks, scores, _ = proc.model.predict_inst(
        state,
        point_coords=points,
        point_labels=np.ones(len(points), dtype=np.int32),
        multimask_output=True,
        normalize_coords=True,
    )
    h, w = int(state["original_height"]), int(state["original_width"])
    best: Optional[tuple[float, np.ndarray]] = None
    for i, mask in enumerate(masks):
        m = np.asarray(mask).squeeze()
        if m.shape != (h, w):
            m = cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
        m = m > 0.5
        if int(m.sum()) < min_area:
            continue
        score = float(scores[i])
        if best is None or score > best[0]:
            best = (score, m)
    if best is None:
        raise ValueError("SAM3 could not segment a valid exemplar from the annotation points; "
                         "make sure the points lie inside the target animal")
    return best[1], best[0]


def interior_point(mask: np.ndarray) -> tuple[int, int, float]:
    """掩码内部点：到边界距离最大的像素。比框中心稳，重叠时也不会落到别人身上。"""
    d = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    y, x = np.unravel_index(int(np.argmax(d)), d.shape)
    return int(x), int(y), float(d[y, x])


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = np.logical_and(a, b).sum()
    if inter == 0:
        return 0.0
    return float(inter) / float(np.logical_or(a, b).sum())


def load_processor(ckpt: str, gpu: str, conf: float):
    import os
    # 必须在 CUDA 初始化前设置，否则 --gpu_id 不生效
    if gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    import torch  # noqa: F401  仅在 GPU 侧导入
    from sam3.model_builder import build_sam3_image_model
    from sam3.model.sam3_image_processor import Sam3Processor

    model = build_sam3_image_model(
        checkpoint_path=ckpt, device="cuda", eval_mode=True,
        enable_inst_interactivity=True,
    )
    return Sam3Processor(model, resolution=1008, device="cuda", confidence_threshold=conf)


def handle(req: Dict, proc, ckpt: str, gpu: str) -> Dict:
    from PIL import Image

    if req.get("action") == "auto_seed":
        from text_seed import run_auto_seed

        # 长时间任务：把进度按 {"_progress": {...}} 行写回 stdout，
        # 服务端读到这类行会转给前端进度条，而不是当作最终结果。
        def _emit(p):
            print(json.dumps({"_progress": p}, ensure_ascii=False), flush=True)

        return run_auto_seed(proc, req, progress=_emit)

    frames_dir = Path(req["frames_dir"])
    frames = list_frames(frames_dir)
    if not frames:
        raise ValueError(f"Empty frames directory: {frames_dir}")
    fi = int(req.get("frame", 0))
    if req.get("frame_name"):
        names = [p.name for p in frames]
        fi = names.index(req["frame_name"]) if req["frame_name"] in names else fi
    if not (0 <= fi < len(frames)):
        raise ValueError(f"Frame index out of range: {fi} / {len(frames)}")
    img_path = frames[fi]

    bgr = cv2.imread(str(img_path))
    if bgr is None:
        raise ValueError(f"Failed to read frame: {img_path}")
    H, W = bgr.shape[:2]

    conf = float(req.get("conf_thr", 0.5))
    min_area = int(req.get("min_area", 50))
    state = proc.set_image(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))

    # ---- 1) 找到"样例"的框；点提示先分割出这一只，再取真实 mask 外接框 ----
    source = None
    exemplar_score: Optional[float] = None
    box_px: Optional[List[float]] = None
    if req.get("box"):
        box_px = [float(v) for v in req["box"]]
        source = "box"
    if box_px is None and req.get("masks_dir") and req.get("source_id"):
        mi = int(req["mask_index"]) if req.get("mask_index") is not None else fi
        mp = Path(req["masks_dir"]) / f"frame_{mi:06d}_id_{int(req['source_id'])}.png"
        if mp.exists():
            m = read_mask(mp)
            if m is not None:
                box_px = mask_bbox(m)
                source = "mask"
    if box_px is None and req.get("points"):
        pts = np.asarray(req["points"], dtype=np.float32).reshape(-1, 2)
        exemplar, exemplar_score = segment_exemplar(proc, state, pts, min_area)
        box_px = mask_bbox(exemplar)
        source = "points"
    if box_px is None:
        raise ValueError("Missing exemplar source: need one of box / masks_dir+source_id / points")

    x0, y0, x1, y1 = box_px
    if x1 - x0 < 2 or y1 - y0 < 2:
        raise ValueError(f"Exemplar box too small: {box_px} (image size {W}x{H}; "
                         f"check that the annotation points or mask are valid)")
    box_norm = [(x0 + x1) / 2 / W, (y0 + y1) / 2 / H, (x1 - x0) / W, (y1 - y0) / H]

    # ---- 2) 单次前向拿到全部同类实例 ----
    proc.confidence_threshold = conf
    proc.reset_all_prompts(state)
    proc.add_geometric_prompt(box_norm, True, state)

    ms = state.get("masks")
    scores = state.get("scores")
    preds: List[np.ndarray] = []
    if ms is not None:
        for i in range(len(ms)):
            m = (ms[i].cpu().numpy() > 0.5).squeeze()
            if m.shape != (H, W):
                m = cv2.resize(m.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
            if int(m.sum()) >= min_area:
                preds.append(m)
    sc = [float(v) for v in scores] if scores is not None else [0.0] * len(preds)

    # ---- 3) 掩码级 NMS：同一只被输出两次时只留分数高的 ----
    order = sorted(range(len(preds)), key=lambda i: -sc[i])
    keep: List[int] = []
    for i in order:
        if all(mask_iou(preds[i], preds[j]) < 0.8 for j in keep):
            keep.append(i)
    keep.sort()

    instances = []
    for i in keep:
        m = preds[i]
        x, y, _ = interior_point(m)
        bb = mask_bbox(m)
        instances.append({
            "x": float(x), "y": float(y),
            "score": round(sc[i], 4),
            "area": int(m.sum()),
            "bbox": [round(v, 1) for v in bb],
        })
    instances.sort(key=lambda d: d["x"])  # 从左到右编号，便于人眼核对

    # ---- 4) 叠加图：给用户肉眼确认"是不是把所有动物都找到了" ----
    preview = None
    if req.get("overlay_out"):
        ov = bgr.copy()
        palette = [(56, 189, 248), (251, 191, 36), (52, 211, 153), (244, 114, 182),
                   (167, 139, 250), (248, 113, 113), (34, 211, 238), (163, 230, 53)]
        for k, ins in enumerate(instances):
            m = preds[keep[k]]
            color = np.array(palette[k % len(palette)], dtype=np.float32)
            ov[m] = (ov[m].astype(np.float32) * 0.45 + color * 0.55).astype(np.uint8)
            p = (int(ins["x"]), int(ins["y"]))
            cv2.circle(ov, p, 4, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(ov, p, 4, (0, 0, 0), 1, cv2.LINE_AA)
            cv2.putText(ov, str(k + 1), (p[0] + 7, p[1] - 7), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(ov, str(k + 1), (p[0] + 7, p[1] - 7), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (255, 255, 255), 1, cv2.LINE_AA)
        out = Path(req["overlay_out"])
        out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out), ov)
        preview = str(out)

    return {
        "ok": True,
        "frame": fi,
        "frame_name": img_path.name,
        "image_size": [W, H],
        "source": source,
        "exemplar_box": ([round(v, 1) for v in box_px] if box_px is not None else None),
        "exemplar_score": (round(exemplar_score, 4) if exemplar_score is not None else None),
        "conf_thr": conf,
        "n_instances": len(instances),
        "instances": instances,
        "preview": preview,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames_dir")
    ap.add_argument("--frame", type=int, default=0)
    ap.add_argument("--frame_name")
    ap.add_argument("--masks_dir")
    ap.add_argument("--mask_index", type=int)
    ap.add_argument("--source_id", type=int)
    ap.add_argument("--points", help='Annotation points in x,y;x,y form (segmented into an exemplar instance first)')
    ap.add_argument("--box", help="x0,y0,x1,y1 pixel coordinates")
    ap.add_argument("--conf_thr", type=float, default=0.5)
    ap.add_argument("--min_area", type=int, default=50)
    ap.add_argument("--out_json")
    ap.add_argument("--overlay_out")
    ap.add_argument("--ckpt_path", default=str(resolve_sam3_ckpt(repo=REPO_ROOT)[0]))
    ap.add_argument("--gpu_id", default="0")
    ap.add_argument("--serve", action="store_true", help="Resident mode: one JSON per line over stdin/stdout")
    args = ap.parse_args()

    if args.serve:
        # 冷启动加载 SAM3 可能要 1–2 分钟；先报一条进度，让父进程/前端知道这里没卡死
        print(json.dumps({"_progress": {"pct": 0,
               "label": "Loading SAM3 model (cold start, may take 1–2 min)"}},
              ensure_ascii=False), flush=True)
    proc = load_processor(args.ckpt_path, args.gpu_id, args.conf_thr)
    print("[discover] SAM3 ready", flush=True)

    if args.serve:
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            try:
                req = json.loads(line)
                res = handle(req, proc, args.ckpt_path, args.gpu_id)
            except Exception as e:  # 单个请求失败不影响常驻进程
                res = {"ok": False, "error": f"{type(e).__name__}: {e}"}
            print(json.dumps(res, ensure_ascii=False), flush=True)
        return

    req = {
        "frames_dir": args.frames_dir, "frame": args.frame, "frame_name": args.frame_name,
        "masks_dir": args.masks_dir, "mask_index": args.mask_index, "source_id": args.source_id,
        "points": ([[float(v) for v in p.split(",")] for p in args.points.split(";")] if args.points else None),
        "box": ([float(v) for v in args.box.split(",")] if args.box else None),
        "conf_thr": args.conf_thr, "min_area": args.min_area,
        "overlay_out": args.overlay_out,
    }
    res = handle(req, proc, args.ckpt_path, args.gpu_id)
    text = json.dumps(res, ensure_ascii=False, indent=2)
    if args.out_json:
        Path(args.out_json).write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
