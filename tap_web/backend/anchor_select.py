"""自动推荐推理起始锚帧。

两种打分策略，可独立选择：
  - geom  : 纯几何规则，只看 mask 形状（elong/solidity/bend/eccentricity 等
           12 个特征），z-score 加权。零 GPU 成本，mouse 约 10s。
  - dense : 用 EloFTR ckpt 跑候选帧 vs N_refs 参考帧的匹配，用 coarse matches
           数量和 mean conf 打分。利用模型自己的反馈，较贵（每候选帧 ~0.5s）。

插件来源：softgate_infer_pack_0906
  01_softgate/select_anchor_unsupervised.py  — 几何特征 + score 合成
  01_softgate/dense_rank_testlike.py          — dense reference 打分
这里已按 trackanypoint 目录结构做了适配，不依赖插件里的 materialize_testlike
目录，直接从我们的 per-id SAM3 mask（frame_XXXXXX_id_Y.png）读数据。
"""
from __future__ import annotations

import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

# inference 模块在仓库根 inference/ 子目录，加到 sys.path 才能 import
_REPO_ROOT = Path(__file__).resolve().parents[2]
for _d in (str(_REPO_ROOT), str(_REPO_ROOT / "inference")):
    if _d not in sys.path:
        sys.path.insert(0, _d)


# ── 帧与 mask 命名 ────────────────────────────────────────────────────────────

_FRAME_EXTS = {".png", ".jpg", ".jpeg", ".bmp"}
_MASK_RE = re.compile(r"^frame_(\d+)_id_(\d+)\.png$")


def list_frames(frames_dir: Path) -> List[Path]:
    return sorted(p for p in frames_dir.iterdir()
                  if p.is_file() and p.suffix.lower() in _FRAME_EXTS)


def list_masks_by_frame(masks_dir: Path, ids: List[int], frame_mask_idx: int) -> Dict[int, Path]:
    out: Dict[int, Path] = {}
    for oid in ids:
        p = masks_dir / f"frame_{frame_mask_idx:06d}_id_{oid}.png"
        if p.is_file():
            out[oid] = p
    return out


def union_mask(masks_dir: Path, ids: List[int], frame_mask_idx: int) -> Optional[np.ndarray]:
    """单帧所有 ID 的 mask union（uint8 0/1）。没有 mask 返回 None。"""
    union: Optional[np.ndarray] = None
    for oid in ids:
        p = masks_dir / f"frame_{frame_mask_idx:06d}_id_{oid}.png"
        if not p.is_file():
            continue
        m = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if m is None:
            continue
        mb = (m > 127).astype(np.uint8)
        union = mb if union is None else np.maximum(union, mb)
    return union


# ── 纯几何特征（源自 select_anchor_unsupervised.py） ────────────────────────────

def mask_feats(bin_mask: np.ndarray, gray: Optional[np.ndarray] = None) -> Dict[str, float]:
    """Return dict of geometric features from a single binary mask (0/1).

    多分量 mask（多只鼠 union）要把所有连通分量的轮廓点合并后再算 convex hull，
    否则 solidity / elong 等特征会严重偏离（area 取 union 总和但 hull 只覆盖第一个分量）。
    """
    m = (bin_mask > 0).astype(np.uint8)
    H, W = m.shape[:2]
    area = float(m.sum())
    if area < 20:
        return {k: float("nan") for k in [
            "elong", "solidity", "bend", "eccentricity", "circularity",
            "extent", "skinny", "occupy", "bbox_aspect", "defect_depth",
            "contrast", "skin_defect"]}

    # 所有轮廓合并（多分量 → 一个"虚拟轮廓"）
    contours, _ = cv2.findContours(m, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return {k: 0.0 for k in [
            "elong", "solidity", "bend", "eccentricity", "circularity",
            "extent", "skinny", "occupy", "bbox_aspect", "defect_depth",
            "contrast", "skin_defect"]}

    all_pts = np.vstack([c.reshape(-1, 2) for c in contours]).astype(np.float32)

    # Moments（用整个 mask 算，天然正确）
    M = cv2.moments(m)
    mu00 = M["m00"] + 1e-12
    mu20 = M["mu20"] / mu00
    mu02 = M["mu02"] / mu00
    mu11 = M["mu11"] / mu00
    a = mu20 + mu02
    b = np.sqrt(max(0.0, (mu20 - mu02) ** 2 + 4 * mu11 ** 2))
    l1 = 0.5 * (a + b)
    l2 = 0.5 * (a - b)
    eccentricity = float(np.sqrt(max(0.0, 1 - l2 / (l1 + 1e-12)))) if l1 > 0 else 0.0

    # Convex hull（所有轮廓点）
    hull = cv2.convexHull(all_pts.astype(np.int32))
    hull_area = float(cv2.contourArea(hull))
    solidity = float(area / hull_area) if hull_area > 0 else 1.0

    # MinAreaRect（所有轮廓点）
    rect = cv2.minAreaRect(all_pts)
    (rx, ry), (w, h), _ = rect
    long_side = max(w, h); short_side = max(1e-6, min(w, h))
    elong = float(long_side / short_side)
    bbox_aspect = float(long_side / (long_side + short_side))

    # Circularity（所有轮廓的周长总和 vs union area）
    perimeter = float(sum(cv2.arcLength(c, True) for c in contours))
    circularity = float(4 * np.pi * area / (perimeter ** 2)) if perimeter > 0 else 0.0

    # Bend = convex hull 相邻点向量夹角均值
    bend = 0.0
    if len(hull) >= 6:
        pts = hull.reshape(-1, 2).astype(np.float32)
        vecs = np.roll(pts, -1, axis=0) - pts
        vecs[-1] = pts[0] - pts[-1]
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        norms[norms == 0] = 1
        u = vecs / norms
        cos = np.sum(u * np.roll(u, -1, axis=1), axis=1)
        bend = float(np.mean(np.arccos(np.clip(cos, -1, 1))))

    # Extent = union area / boundingRect area
    x0, y0, bw, bh = cv2.boundingRect(m)
    ext_area = float(bw * bh) if bw > 0 and bh > 0 else 1.0
    extent = float(area / ext_area)

    # Occupy = union area / image area
    occupy = float(area / (W * H))

    # Skinny = perimeter / area
    skinny = float(perimeter / area) if area > 0 else 0.0

    # Defect depth（需要单一 contour，退化：取最大的那个轮廓算 convexity defect）
    defect_depth = 0.0
    largest = max(contours, key=lambda c: cv2.contourArea(c))
    hull2_idx = cv2.convexHull(largest, returnPoints=False)
    if len(hull2_idx) >= 3:
        try:
            defects = cv2.convexityDefects(largest, hull2_idx)
            if defects is not None:
                dep = defects[:, 0, 3] / 256.0
                defect_depth = float(np.max(dep)) if len(dep) else 0.0
        except Exception:
            pass

    # Contrast / skin_defect = union 覆盖区域的灰度标准差
    contrast = 0.0
    skin_defect = 0.0
    if gray is not None and gray.shape[:2] == (H, W):
        g = gray[m > 0]
        if len(g) > 10:
            contrast = float(np.std(g))
            low = float((g < np.percentile(g, 20)).sum() / len(g))
            skin_defect = low

    return {
        "elong": elong, "solidity": solidity, "bend": bend,
        "eccentricity": eccentricity, "circularity": circularity,
        "extent": extent, "skinny": skinny, "occupy": occupy,
        "bbox_aspect": bbox_aspect, "defect_depth": defect_depth,
        "contrast": contrast, "skin_defect": skin_defect,
    }


def score_rows(rows: List[Dict[str, float]], method: str = "expanded") -> List[float]:
    """把每行特征 dict 合成一个标量分数。分数越高越"像好锚帧"。

    method 可选：
      - expanded（默认）: 12 维加权 z-score，μ 取 elong 上半中位数
      - sweet_upper_med  : 更精简的几何规则（插件旧版，效果略差）
    """
    if not rows:
        return []

    keys = [k for k in rows[0].keys() if not k.startswith("_")]
    # 先丢掉缺 NaN 的行
    valid = [r for r in rows if not any(np.isnan(r.get(k, float("nan"))) for k in keys)]
    if not valid:
        return [float("nan")] * len(rows)

    arr = np.array([[r[k] for k in keys] for r in valid], dtype=np.float64)
    mu = arr.mean(axis=0)
    sd = arr.std(axis=0) + 1e-9
    z = (arr - mu) / sd  # shape (N_valid, D)

    # 插件 expanded 权重
    weights = {
        "elong": -1.0, "solidity": 0.5, "bend": -0.5,
        "eccentricity": 0.4, "circularity": -0.3,
        "extent": 0.3, "skinny": 0.2, "contrast": 0.3,
        "defect_depth": -0.2, "bbox_aspect": 0.2,
    }
    # elong 的中心 μ* 改成"elong 上半中位数"而不是全段均值
    elong_idx = keys.index("elong") if "elong" in keys else -1
    if elong_idx >= 0:
        elong_vals = arr[:, elong_idx]
        med = float(np.median(elong_vals))
        upper = elong_vals[elong_vals >= med]
        mu_star = float(np.median(upper)) if len(upper) else med
        z[:, elong_idx] = (elong_vals - mu_star) / (sd[elong_idx] + 1e-9)
        # elong 的"偏离量"作为惩罚：越远离 μ* 分数越低
        z[:, elong_idx] = -np.abs(z[:, elong_idx])

    # occupy 用 |x - median| 惩罚
    if "occupy" in keys:
        oi = keys.index("occupy")
        occ_vals = arr[:, oi]
        occ_med = float(np.median(occ_vals))
        z[:, oi] = -np.abs(occ_vals - occ_med) / (sd[oi] + 1e-9)
        weights["occupy"] = -0.2

    w = np.array([weights.get(k, 0.0) for k in keys], dtype=np.float64)
    scores = z @ w  # shape (N_valid,)

    # 回填到原 rows 位置（NaN 行给极小值）
    result: List[float] = []
    j = 0
    for r in rows:
        if j < len(valid) and r is valid[j]:
            result.append(float(scores[j])); j += 1
        else:
            result.append(float("-inf"))
    return result


def suggest_anchor_geom(
    frames_dir: Path,
    masks_dir: Path,
    ids: List[int],
    top_n: int = 5,
    mask_scale: int = 1,
    frame_index_offset: int = 0,
    skip_every: int = 1,
    workers: int = 8,
) -> List[Dict[str, Any]]:
    """纯几何选锚。返回 top_n 推荐，每项含 frame_idx、score、feats。"""
    frame_files = list_frames(frames_dir)
    if not frame_files:
        return []

    N = len(frame_files)
    # 物理帧号 → 逻辑帧号
    logical = [i for i in range(0, N, max(1, int(skip_every)))]

    # 预扫：每帧 union mask + gray 图（线程池并发）
    def collect(idx: int) -> Optional[Tuple[int, np.ndarray, Optional[np.ndarray]]]:
        frame_mask_idx = idx + int(frame_index_offset)
        union = union_mask(masks_dir, ids, frame_mask_idx)
        if union is None or union.sum() < 50:
            return None
        gray = cv2.imread(str(frame_files[idx]), cv2.IMREAD_GRAYSCALE)
        return (idx, union, gray)

    with ThreadPoolExecutor(max_workers=workers) as ex:
        col = list(ex.map(collect, logical, chunksize=32))
    col = [c for c in col if c is not None]

    rows: List[Dict[str, Any]] = []
    for idx, union, gray in col:
        feats = mask_feats(union, gray)
        rows.append({"_frame_idx": idx, **feats})

    scores = score_rows(rows)
    for r, s in zip(rows, scores):
        r["score"] = s

    rows.sort(key=lambda r: r.get("score", float("-inf")), reverse=True)
    out = []
    for r in rows[:top_n]:
        entry = {"frame_idx": int(r["_frame_idx"]), "score": float(r["score"])}
        for k, v in r.items():
            if not k.startswith("_") and k != "score":
                entry[k] = round(float(v), 4) if not np.isnan(v) else None
        out.append(entry)
    return out


# ── Dense reference 打分（源自 dense_rank_testlike.py） ─────────────────────────

def _prepare_model(cfg_path: Path, ckpt_path: Path, device: str = "cuda"):
    """加载 EloFTR matcher。复用 inference 脚本同样的 PL_LoFTR + config.merge_from_file。"""
    import torch  # noqa: F401
    from src.config.default import get_cfg_defaults
    from src.lightning.lightning_loftr_rmse import PL_LoFTR

    config = get_cfg_defaults()
    config.merge_from_file(str(cfg_path))
    if config.LOFTR.COARSE.NPE is None:
        config.LOFTR.COARSE.NPE = [832, 832, 832, 832]

    model = PL_LoFTR.load_from_checkpoint(str(ckpt_path), config=config, strict=False)
    model.eval().to(device)
    return model


def suggest_anchor_dense(
    frames_dir: Path,
    masks_dir: Path,
    ids: List[int],
    cfg_path: Path,
    ckpt_path: Path,
    top_n: int = 5,
    ref_frames: Optional[List[int]] = None,
    frame_index_offset: int = 0,
    edge_width: int = 1,
    target_size: int = 832,
    device: str = "cuda",
) -> List[Dict[str, Any]]:
    """Dense reference 选锚。用 EloFTR 自匹配 + 参考帧匹配打分。"""
    import torch
    from pathlib import Path as _Path

    frame_files = list_frames(frames_dir)
    if not frame_files:
        return []

    N = len(frame_files)
    # 候选帧：先用几何方法粗筛 → 前 30 个高分帧当候选（每 ~50 帧抽一帧）
    geom_top = suggest_anchor_geom(
        frames_dir, masks_dir, ids, top_n=60,
        frame_index_offset=frame_index_offset, skip_every=max(1, N // 200),
    )
    candidates = [r["frame_idx"] for r in geom_top[:30]]
    if not candidates:
        return []

    # 参考帧：用候选里最靠前的 8 个
    refs = ref_frames if ref_frames else candidates[:8]

    model = _prepare_model(_Path(cfg_path), _Path(ckpt_path), device)

    def _testlike(idx: int) -> np.ndarray:
        """构造 idx 帧的 testlike：blackout + bg_mean + edge，再 resize→target_size。"""
        import multimouse_match_anchor_to_all_frames as inf
        gray = cv2.imread(str(frame_files[idx]), cv2.IMREAD_GRAYSCALE)
        frame_mask_idx = idx + int(frame_index_offset)
        union = union_mask(masks_dir, ids, frame_mask_idx)
        bg = inf.bg_mean_outside_union(gray, union)
        per_id_bg = gray.copy()
        for oid in ids:
            mp = masks_dir / f"frame_{frame_mask_idx:06d}_id_{oid}.png"
            if not mp.is_file():
                continue
            cur_m = inf.read_mask_bin(mp)
            # blackout 其他鼠
            for oid2 in ids:
                if oid2 == oid:
                    continue
                mp2 = masks_dir / f"frame_{frame_mask_idx:06d}_id_{oid2}.png"
                if mp2.is_file():
                    m2 = inf.read_mask_bin(mp2)
                    inf.blackout_other_except_current(per_id_bg, m2, cur_m, fill_value=bg)
        # edge
        for oid in ids:
            mp = masks_dir / f"frame_{frame_mask_idx:06d}_id_{oid}.png"
            if mp.is_file():
                per_id_bg = inf.draw_edge_on_gray(per_id_bg, inf.read_mask_bin(mp),
                                                  edge_value=0, edge_width=edge_width)
        return cv2.resize(per_id_bg, (target_size, target_size), interpolation=cv2.INTER_AREA)

    rows: List[Dict[str, Any]] = []
    dev = torch.device(device)
    with torch.no_grad():
        for ci in candidates:
            img0 = _testlike(ci)
            img0_t = torch.from_numpy(img0).float().to(dev).view(1, 1, target_size, target_size) / 255.0
            n_matches_list, conf_list = [], []
            for ri in refs:
                if ri == ci:
                    continue
                img1 = _testlike(ri)
                img1_t = torch.from_numpy(img1).float().to(dev).view(1, 1, target_size, target_size) / 255.0
                batch = {
                    "image0": img0_t, "image1": img1_t,
                    # 空 keypoints0/1，让 matcher 自己做 dense matching
                    "keypoints0": [torch.zeros((0, 2), dtype=torch.float32, device=dev)],
                    "keypoints1": [torch.zeros((0, 2), dtype=torch.float32, device=dev)],
                }
                out = model.matcher(batch)
                kp0 = out.get("keypoints0")
                kp1 = out.get("keypoints1")
                conf = out.get("matching_scores0")
                if isinstance(kp0, torch.Tensor) and kp0.shape[0] > 0:
                    n_matches_list.append(int(kp0.shape[0]))
                if isinstance(conf, torch.Tensor) and conf.numel() > 0:
                    conf_list.append(float(conf.mean().item()))
            rows.append({
                "frame_idx": ci,
                "n_matches": float(np.mean(n_matches_list)) if n_matches_list else 0.0,
                "mean_conf": float(np.mean(conf_list)) if conf_list else 0.0,
            })

    if not rows:
        return []
    arr = np.array([[r["n_matches"], r["mean_conf"]] for r in rows])
    mu, sd = arr.mean(axis=0), arr.std(axis=0) + 1e-9
    z = (arr - mu) / sd
    for i, r in enumerate(rows):
        r["score"] = float(0.5 * z[i, 0] + 0.5 * z[i, 1])
    rows.sort(key=lambda r: r["score"], reverse=True)
    return rows[:top_n]
