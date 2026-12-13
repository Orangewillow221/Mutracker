"""自动推荐推理起始锚帧。

两种打分策略，可独立选择：
  - geom  : 纯几何规则，只看 mask 形状（elong/solidity/bend/eccentricity 等
           12 个特征），z-score 加权。零 GPU 成本，mouse 约 10s。
  - dense : 先用 geom 粗筛出候选帧（top 30），再按插件 dense_rank_testlike.py
           的默认语义打分：在 mask PCA 主轴上采 n_points 个查询点，与 n_refs 个
           均匀抽取的参考帧做 query-based 匹配，统计对齐到采样点 align_thr 内的
           匹配数，score = z(匹配数) + 0.5 * z(mean conf)。

插件来源：softgate_infer_pack_0906
  01_softgate/select_anchor_unsupervised.py  — 几何特征 + score 合成
  01_softgate/dense_rank_testlike.py          — dense reference 打分
这里已按 trackanypoint 目录结构做了适配，不依赖插件里的 materialize_testlike
目录，直接从我们的 per-id SAM3 mask（frame_XXXXXX_id_Y.png）读数据。
"""
from __future__ import annotations

import json
import re
import sys
import threading
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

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
_NUM_RE = re.compile(r"^0*(\d+)$")


def frame_sort_key(p: Path):
    """与 sam3_kit.collect_frame_files 一致：按帧号的数值排序。"""
    m = _NUM_RE.fullmatch(p.stem)
    return (0, int(m.group(1)), p.name) if m else (1, 0, p.name)


def list_frames(frames_dir: Path) -> List[Path]:
    """列出参与分割/选锚的帧，顺序与 mask 文件名里的 frame_XXXXXX 索引一致。

    只收纯数字命名的图（sam3_kit.collect_frame_files 同样只收 stem.isdigit()），
    并按数值排序：mask 的 frame_idx 是「排序位置」，不是文件名里的数字。
    """
    return sorted((p for p in frames_dir.iterdir()
                   if p.is_file() and p.suffix.lower() in _FRAME_EXTS
                   and p.stem.isdigit()),
                  key=frame_sort_key)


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

def mask_feats(m: np.ndarray) -> Optional[Dict[str, float]]:
    """单帧 union mask 的几何特征，逐项与插件 select_anchor_unsupervised.py:mask_feats 一致。

    mask 取外轮廓里面积最大的一条（原版行为），不合并多连通分量；
    contrast / dark_mean / bbox_aspect 由 image_extra_feats 在全图上补。
    """
    m = (np.asarray(m) > 0).astype(np.uint8) * 255
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    c = max(cnts, key=cv2.contourArea)
    area = float(cv2.contourArea(c)) + 1e-6
    hull = cv2.convexHull(c)
    hull_area = float(cv2.contourArea(hull)) + 1e-6
    solidity = float(area / hull_area)
    peri = float(cv2.arcLength(c, True)) + 1e-6
    circularity = float(4 * np.pi * area / (peri * peri))
    rw, rh = cv2.minAreaRect(c)[1]
    maj, minr = max(rw, rh), max(min(rw, rh), 1e-6)
    elong = float(maj / minr)
    extent = float(area / (maj * minr + 1e-6))
    eccentricity = float(np.sqrt(max(0.0, 1.0 - (minr / maj) ** 2)))
    skinny = float(peri * peri / area)

    ys, xs = np.where(m > 0)
    if len(xs) < 20:
        return None
    pts = np.stack([xs, ys], 1).astype(np.float64)
    X = pts - pts.mean(0)
    eig, vec = np.linalg.eigh(np.cov(X.T))
    order = np.argsort(eig)[::-1]
    v = vec[:, order[0]]
    proj = X @ v
    axis_len = float(proj.max() - proj.min())
    occupy = float((m > 0).mean())

    # 骨架弯折：先把外轮廓 approxPolyDP 简化，再看相邻向量的方向变化
    c2 = cv2.approxPolyDP(c, 1.5, True).reshape(-1, 2).astype(np.float64)
    if len(c2) >= 3:
        vv = np.diff(c2, axis=0, append=c2[:1])
        ang = np.arctan2(vv[:, 1], vv[:, 0])
        dang = np.diff(ang, append=ang[:1])
        dang = (dang + np.pi) % (2 * np.pi) - np.pi
        bend = float(np.mean(np.abs(dang)))
    else:
        bend = 0.0

    defect_depth = 0.0
    if len(c) >= 5 and hull_area > area * 1.01:
        hull_ix = cv2.convexHull(c, returnPoints=False)
        try:
            defects = cv2.convexityDefects(c, hull_ix)
            if defects is not None and len(defects) > 0:
                depths = defects[:, 0, 3] / 256.0
                defect_depth = float(np.mean(depths))
        except cv2.error:
            pass

    return {
        "elong": elong,
        "axis_len": axis_len,
        "solidity": solidity,
        "bend": bend,
        "circularity": circularity,
        "maj": float(maj),
        "area": area,
        "extent": extent,
        "eccentricity": eccentricity,
        "skinny": skinny,
        "occupy": occupy,
        "defect_depth": defect_depth,
        # 由 image_extra_feats 补
        "contrast": 0.0,
        "dark_mean": 0.0,
        "bbox_aspect": 1.0,
    }


def image_extra_feats(img: np.ndarray, pct: float = 28.0) -> Dict[str, float]:
    """整帧暗区统计（原版 image_extra_feats）：contrast / dark_mean / bbox_aspect。"""
    thr = np.percentile(img, pct)
    pix = img[img < thr].astype(np.float32)
    out = {"contrast": 0.0, "dark_mean": 0.0, "bbox_aspect": 1.0}
    if pix.size > 10:
        out["dark_mean"] = float(pix.mean())
        out["contrast"] = float(pix.std())
    ys, xs = np.where(img < thr)
    if len(xs) > 30:
        h = max(int(ys.max() - ys.min()), 1)
        w = max(int(xs.max() - xs.min()), 1)
        out["bbox_aspect"] = float(max(h, w) / min(h, w))
    return out


# expanded 默认权重（选帧不用 RMSE；与插件 EXPANDED_WEIGHTS 完全一致）
EXPANDED_WEIGHTS = {
    "abs": 1.0,
    "elong": 0.2,
    "sol": 0.5,
    "bend": 0.5,
    "ecc": 0.4,
    "circ": 0.3,
    "extent": 0.3,
    "skinny": 0.2,
    "contrast": 0.3,
    "defect": 0.2,
    "occupy": 0.2,
    "bbox": 0.2,
}


def zscore(xs: np.ndarray) -> np.ndarray:
    return (xs - xs.mean()) / (xs.std() + 1e-8)


def _upper_med_mu(elong: np.ndarray):
    med = float(np.median(elong))
    upper = elong[elong >= med]
    mu = float(np.median(upper)) if len(upper) else med
    return med, mu, upper


def score_rows(rows: List[Dict[str, float]], method: str = "expanded") -> List[float]:
    """把每行特征 dict 合成一个标量分数（分数越高越像好锚帧）。

    规则逐项照抄插件 select_anchor_unsupervised.py:score_rows：
      - expanded（默认）: 12 维加权 z-score，μ 取 elong 上半中位数
      - sweet_upper_med  : -z(|elong-μ|) + 0.5*z(sol) - 0.5*z(bend)
    """
    if not rows:
        return []
    elong = np.array([r["elong"] for r in rows], dtype=float)
    sol = np.array([r["solidity"] for r in rows], dtype=float)
    bend = np.array([r["bend"] for r in rows], dtype=float)
    med, mu, _ = _upper_med_mu(elong)

    if method == "expanded":
        circ = np.array([r["circularity"] for r in rows], dtype=float)
        ecc = np.array([r["eccentricity"] for r in rows], dtype=float)
        extent = np.array([r["extent"] for r in rows], dtype=float)
        skinny = np.array([r["skinny"] for r in rows], dtype=float)
        contrast = np.array([r["contrast"] for r in rows], dtype=float)
        defect = np.array([r["defect_depth"] for r in rows], dtype=float)
        occupy = np.array([r["occupy"] for r in rows], dtype=float)
        bbox = np.array([r["bbox_aspect"] for r in rows], dtype=float)
        occ_med = float(np.median(occupy))
        W = EXPANDED_WEIGHTS
        scores = (
            -W["abs"] * zscore(np.abs(elong - mu))
            + W["elong"] * zscore(elong)
            + W["sol"] * zscore(sol)
            - W["bend"] * zscore(bend)
            + W["ecc"] * zscore(ecc)
            - W["circ"] * zscore(circ)
            + W["extent"] * zscore(extent)
            + W["skinny"] * zscore(skinny)
            + W["contrast"] * zscore(contrast)
            - W["defect"] * zscore(defect)
            - W["occupy"] * zscore(np.abs(occupy - occ_med))
            + W["bbox"] * zscore(bbox)
        )
    elif method == "sweet_upper_med":
        scores = (
            -zscore(np.abs(elong - mu))
            + 0.5 * zscore(sol)
            - 0.5 * zscore(bend)
        )
    else:
        raise ValueError(f"unknown scoring method: {method}")

    for i, r in enumerate(rows):
        r["elong_mu"] = mu
        r["elong_absdev"] = float(abs(elong[i] - mu))
    return [float(s) for s in scores]


def compute_geom_rows(
    frames_dir: Path,
    masks_dir: Path,
    ids: List[int],
    skip_every: int = 1,
    workers: int = 8,
    progress: Optional[Callable[[str, int, int], None]] = None,
) -> List[Dict[str, Any]]:
    """纯几何选锚：逐帧算特征与分数，按分数降序返回全部帧（不截断）。

    progress(label, cur, total): 可选进度回调；每处理约 1% 的帧调用一次。
    """
    frame_files = list_frames(frames_dir)
    if not frame_files:
        return []

    logical = list(range(0, len(frame_files), max(1, int(skip_every))))
    total = len(logical)
    step = max(total // 100, 1)
    counter = {"n": 0}
    counter_lock = threading.Lock()

    # 预扫：每帧 union mask + gray 图（线程池并发）
    def collect(idx: int) -> Optional[Tuple[int, np.ndarray, Optional[np.ndarray]]]:
        # mask 文件名索引 = 帧目录排序位置（SAM3 propagate 的 frame_idx 就是这样命名的），
        # 与帧文件自身从 0 还是 1 开始无关，不能加 frame_index_offset。
        union = union_mask(masks_dir, ids, idx)
        gray = None if union is None else cv2.imread(str(frame_files[idx]), cv2.IMREAD_GRAYSCALE)
        with counter_lock:
            counter["n"] += 1
            done = counter["n"]
        if progress is not None and (done % step == 0 or done == total):
            progress("Scanning frame geometry", done, total)
        return None if union is None else (idx, union, gray)

    # 有界预读：线程池里最多同时解码 prefetch 帧（约 workers*4 张图），
    # 主循环拿到一帧就立刻算特征并释放数组。
    # 旧写法 list(ex.map(...)) 会把全部帧的 gray + union mask 同时留在内存里，
    # 1.5 万帧时约 90 GB+（每帧 ~6 MB），足以把整台服务器的内存打爆。
    def _iter_results():
        with ThreadPoolExecutor(max_workers=workers) as ex:
            q = deque()
            it = iter(logical)
            prefetch = max(1, int(workers)) * 4
            for _ in range(prefetch):
                idx = next(it, None)
                if idx is None:
                    break
                q.append(ex.submit(collect, idx))
            while q:
                fut = q.popleft()
                nxt = next(it, None)
                if nxt is not None:
                    q.append(ex.submit(collect, nxt))
                yield fut.result()

    rows: List[Dict[str, Any]] = []
    for item in _iter_results():
        if item is None:
            continue
        idx, union, gray = item
        feats = mask_feats(union)
        if feats is None:
            continue
        if gray is not None:
            feats.update(image_extra_feats(gray, 28.0))
        rows.append({"_frame_idx": idx, **feats})
    if not rows:
        return []

    for r, s in zip(rows, score_rows(rows, "expanded")):
        r["score"] = s

    rows.sort(key=lambda r: r["score"], reverse=True)
    return rows


def top_entries(rows: List[Dict[str, Any]], top_n: int = 5) -> List[Dict[str, Any]]:
    """把（已按分数降序的）特征行截成返回给前端的 top_n 条目。"""
    out = []
    for r in rows[:top_n]:
        entry = {"frame_idx": int(r["_frame_idx"]), "score": float(r["score"])}
        for k, v in r.items():
            if not k.startswith("_") and k != "score":
                entry[k] = round(float(v), 4)
        out.append(entry)
    return out


def suggest_anchor_geom(
    frames_dir: Path,
    masks_dir: Path,
    ids: List[int],
    top_n: int = 5,
    skip_every: int = 1,
    workers: int = 8,
    progress: Optional[Callable[[str, int, int], None]] = None,
) -> List[Dict[str, Any]]:
    """纯几何选锚（与插件 expanded 规则严格一致）。返回 top_n 推荐，按分数降序。"""
    rows = compute_geom_rows(frames_dir, masks_dir, ids,
                             skip_every=skip_every, workers=workers, progress=progress)
    return top_entries(rows, top_n)


# ── 选锚结果缓存 ──────────────────────────────────────────────────────────────
# 几何选锚要逐帧读 mask + 原图，mouse 级数据（15000 帧 × 5 ID）要十几分钟。
# 结果只取决于帧目录 / mask 目录的内容与 ID 列表，所以按「目录 mtime + ID」
# 做签名落到磁盘：同一份分割产物下重复点推荐直接命中，不再重算。

CACHE_VERSION = 1


def geom_cache_signature(frames_dir: Path, masks_dir: Path,
                         ids: List[int]) -> Dict[str, Any]:
    """几何选锚结果的失效签名（目录内容或 ID 变化都会换签名）。"""
    def _mtime(p: Path) -> int:
        try:
            return int(p.stat().st_mtime_ns)
        except OSError:
            return 0

    frames_dir, masks_dir = Path(frames_dir), Path(masks_dir)
    return {
        "v": CACHE_VERSION,
        "frames_dir": str(frames_dir),
        "frames_mtime": _mtime(frames_dir),
        "n_frames": len(list_frames(frames_dir)),
        "masks_dir": str(masks_dir),
        "masks_mtime": _mtime(masks_dir),
        "ids": sorted(int(i) for i in ids),
    }


def load_geom_cache(path: Path, signature: Dict[str, Any]) -> Optional[List[Dict[str, Any]]]:
    """读缓存；签名不一致（产物变了）返回 None。"""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if data.get("signature") != signature:
        return None
    rows = data.get("rows")
    if not isinstance(rows, list) or not rows:
        return None
    return rows


def save_geom_cache(path: Path, signature: Dict[str, Any],
                    rows: List[Dict[str, Any]]) -> None:
    """原子写缓存；失败静默（缓存只是加速，不影响功能）。"""
    p = Path(path)
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(p.name + ".tmp")
        tmp.write_text(json.dumps({"signature": signature, "rows": rows},
                                  ensure_ascii=False), encoding="utf-8")
        tmp.replace(p)
    except OSError:
        pass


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


def _uniform_pick(n: int, k: int) -> List[int]:
    """在 0..n-1 上均匀抽 k 个索引（与插件 uniform_pick 一致）。"""
    if k >= n:
        return list(range(n))
    if k <= 1:
        return [0]
    return sorted({int(round(i * (n - 1) / (k - 1))) for i in range(k)})


def _sample_xy_random(mask: Optional[np.ndarray], n: int, rng, size: Tuple[int, int]) -> np.ndarray:
    """mask 内均匀随机采 n 个点；无 mask 时退化为规则网格。"""
    w, h = size
    if mask is not None:
        ys, xs = np.where(mask == 255)
        if len(xs) > 0:
            idx = rng.choice(len(xs), size=n, replace=len(xs) < n)
            return np.stack([xs[idx].astype(np.float32), ys[idx].astype(np.float32)], 1)
    pts = []
    cols = max(3, int(np.ceil(np.sqrt(n))))
    rows = int(np.ceil(n / cols))
    for i in range(rows):
        for j in range(cols):
            if len(pts) >= n:
                break
            pts.append([(j + 0.5) * w / cols, (i + 0.5) * h / rows])
    return np.array(pts[:n], dtype=np.float32)


def _sample_xy_axis(mask: Optional[np.ndarray], n: int, size: Tuple[int, int]) -> np.ndarray:
    """沿 mask PCA 主轴等距采点（头尾方向的关键点链），与插件 sample_xy_axis 一致。"""
    if mask is None:
        return _sample_xy_random(None, n, np.random.default_rng(0), size)
    m = (mask > 127).astype(np.uint8)
    if m.sum() < 20:
        return _sample_xy_random(mask, n, np.random.default_rng(0), size)
    core = cv2.erode(m, np.ones((5, 5), np.uint8), iterations=1)
    use = core if core.sum() >= max(n, 30) else m
    ys, xs = np.where(use > 0)
    pts = np.stack([xs.astype(np.float64), ys.astype(np.float64)], axis=1)
    mu = pts.mean(axis=0)
    x = pts - mu
    axis = np.linalg.eigh(np.cov(x.T))[1][:, -1]
    proj = x @ axis
    lo, hi = float(proj.min()), float(proj.max())
    if hi - lo < 1e-3:
        return _sample_xy_random(mask, n, np.random.default_rng(0), size)
    out = []
    for t in np.linspace(lo, hi, n):
        target = mu + t * axis
        j = int(np.argmin(np.linalg.norm(pts - target[None, :], axis=1)))
        out.append(pts[j])
    return np.asarray(out, dtype=np.float32)


def _count_axis_kpt_matches(batch: Dict[str, Any], b: int, kpts: np.ndarray,
                            align_thr: float) -> Tuple[int, float]:
    """统计第 b 个样本上落在采样点 align_thr 内的匹配数与其 mean mconf。"""
    mk0 = batch.get("mkpts0_f")
    mconf = batch.get("mconf")
    bids = batch.get("m_bids")
    if mk0 is None or bids is None:
        return 0, 0.0
    sel = bids.detach().cpu().numpy() == b
    if sel.sum() == 0:
        return 0, 0.0
    p0 = mk0.detach().cpu().numpy()[sel].astype(np.float64)
    conf = (mconf.detach().cpu().numpy()[sel].astype(np.float64)
            if mconf is not None else np.ones(len(p0)))
    n_ok, confs = 0, []
    for pt in kpts:
        d = np.linalg.norm(p0 - pt[None, :], axis=1)
        j = int(np.argmin(d))
        if d[j] <= align_thr:
            n_ok += 1
            confs.append(float(conf[j]))
    return n_ok, float(np.mean(confs)) if confs else 0.0


def suggest_anchor_dense(
    frames_dir: Path,
    masks_dir: Path,
    ids: List[int],
    cfg_path: Path,
    ckpt_path: Path,
    top_n: int = 5,
    ref_frames: Optional[List[int]] = None,
    edge_width: int = 1,
    target_size: int = 832,
    device: str = "cuda",
    n_refs: int = 10,
    n_points: int = 12,
    align_thr: float = 8.0,
    sample_mode: str = "axis",
    seed: int = 0,
    progress: Optional[Callable[[str, int, int], None]] = None,
) -> List[Dict[str, Any]]:
    """Dense 选锚：几何粗筛候选 + EloFTR 参考帧匹配打分。

    打分细节与插件 dense_rank_testlike.py 的默认配置对齐：
    sample_mode=axis / score_mode=axis_kpts / n_points=12 / align_thr=8 / n_refs=10。

    progress(label, cur, total): 可选进度回调（粗筛逐帧 + 打分逐候选帧）。
    """
    import torch
    from pathlib import Path as _Path

    frame_files = list_frames(frames_dir)
    if not frame_files:
        return []

    if progress is not None:
        progress("Pre-screening candidate frames", 0, 0)
    N = len(frame_files)
    # 候选帧：先用几何方法粗筛 → 前 30 个高分帧当候选（每 ~50 帧抽一帧）
    geom_top = suggest_anchor_geom(
        frames_dir, masks_dir, ids, top_n=60,
        skip_every=max(1, N // 200),
        progress=progress,
    )
    candidates = [r["frame_idx"] for r in geom_top[:30]]
    if not candidates:
        return []

    # 参考帧：在候选里均匀抽 n_refs 个（与插件 uniform_pick 一致）
    idxs = _uniform_pick(len(candidates), n_refs)
    refs = ref_frames if ref_frames else [candidates[i] for i in idxs]
    rng = np.random.default_rng(seed)

    if progress is not None:
        progress("Loading matcher model", 0, 0)
    model = _prepare_model(_Path(cfg_path), _Path(ckpt_path), device)

    def _testlike(idx: int) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """构造 idx 帧的 testlike（blackout + bg_mean + edge）与其 union mask。"""
        import multimouse_match_anchor_to_all_frames as inf
        gray = cv2.imread(str(frame_files[idx]), cv2.IMREAD_GRAYSCALE)
        frame_mask_idx = idx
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
        img = cv2.resize(per_id_bg, (target_size, target_size), interpolation=cv2.INTER_AREA)
        if union is None:
            msk = None
        else:
            msk = cv2.resize(union, (target_size, target_size), interpolation=cv2.INTER_NEAREST)
            msk = (msk > 127).astype(np.uint8) * 255
        return img, msk

    rows: List[Dict[str, Any]] = []
    dev = torch.device(device)
    # 与插件一致：查询点取 mask 主轴上的 n_points 个点（每帧用各自 mask 采样），
    # 匹配结果按 query-based 语义回填，再统计落在采样点 align_thr 内的匹配数。
    cache: Dict[int, Tuple[np.ndarray, Optional[np.ndarray]]] = {}

    def _prep(idx: int) -> Tuple[torch.Tensor, Optional[np.ndarray]]:
        if idx not in cache:
            cache[idx] = _testlike(idx)
        img, msk = cache[idx]
        t = torch.from_numpy(img).float().to(dev).view(1, 1, target_size, target_size) / 255.0
        return t, msk

    with torch.no_grad():
        for ci_no, ci in enumerate(candidates):
            if progress is not None:
                progress("GPU matching scores", ci_no, len(candidates))
            img0_t, mask0 = _prep(ci)
            if sample_mode == "axis":
                kpts = _sample_xy_axis(mask0, n_points, (target_size, target_size))
            else:
                kpts = _sample_xy_random(mask0, n_points, rng, (target_size, target_size))
            k0 = torch.from_numpy(kpts).float().to(dev)
            n_list, conf_list = [], []
            for ri in refs:
                if ri == ci:
                    continue
                img1_t, _ = _prep(ri)
                batch = {
                    "image0": img0_t, "image1": img1_t,
                    "keypoints0": [k0],
                    "keypoints1": [torch.zeros_like(k0)],
                }
                model.matcher(batch)
                n_ok, conf = _count_axis_kpt_matches(batch, 0, kpts, align_thr)
                n_list.append(n_ok)
                conf_list.append(conf)
            rows.append({
                "frame_idx": ci,
                "n_matches": float(np.mean(n_list)) if n_list else 0.0,
                "mean_conf": float(np.mean(conf_list)) if conf_list else 0.0,
            })
    if progress is not None:
        progress("GPU matching scores", len(candidates), len(candidates))

    if not rows:
        return []
    # 与插件一致：score = z(匹配数) + 0.5 * z(mean conf)
    n_arr = np.array([r["n_matches"] for r in rows], dtype=np.float64)
    c_arr = np.array([r["mean_conf"] for r in rows], dtype=np.float64)
    scores = ((n_arr - n_arr.mean()) / (n_arr.std() + 1e-8)
              + 0.5 * (c_arr - c_arr.mean()) / (c_arr.std() + 1e-8))
    for r, s in zip(rows, scores):
        r["score"] = float(s)
    rows.sort(key=lambda r: r["score"], reverse=True)
    return rows[:top_n]


def _main() -> int:
    """Dense 选锚的 CLI 入口。

    Web 服务跑在无 torch 的环境，dense 由本脚本在流水线环境里以子进程执行。
    """
    import argparse
    import json

    ap = argparse.ArgumentParser(description="Dense anchor-frame ranking")
    ap.add_argument("--frames-dir", required=True)
    ap.add_argument("--masks-dir", required=True)
    ap.add_argument("--ids", required=True, help="comma separated, e.g. 1,2,3")
    ap.add_argument("--cfg", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--top-n", type=int, default=5)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--n-refs", type=int, default=10, help="参考帧数量")
    ap.add_argument("--n-points", type=int, default=12, help="mask 主轴采样点数")
    ap.add_argument("--align-thr", type=float, default=8.0, help="匹配点对齐像素阈值")
    ap.add_argument("--sample-mode", default="axis", choices=["axis", "random"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="", help="write JSON here instead of stdout")
    a = ap.parse_args()

    def _emit(label: str, cur: int, total: int) -> None:
        # Web 后端以子进程执行本脚本，按行解析 stderr 更新进度条
        print(f"[anchor] {label} {cur}/{total}", file=sys.stderr, flush=True)

    ids = [int(x) for x in a.ids.split(",") if x.strip()]
    rows = suggest_anchor_dense(
        Path(a.frames_dir), Path(a.masks_dir), ids,
        cfg_path=Path(a.cfg), ckpt_path=Path(a.ckpt),
        top_n=a.top_n, device=a.device,
        n_refs=a.n_refs, n_points=a.n_points, align_thr=a.align_thr,
        sample_mode=a.sample_mode, seed=a.seed,
        progress=_emit,
    )
    payload = json.dumps({"rows": rows}, ensure_ascii=False)
    if a.out:
        Path(a.out).write_text(payload, encoding="utf-8")
    else:
        print(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
