"""Automatically recommend an anchor frame to start inference from.

Two scoring strategies, selectable independently:
  - geom  : pure geometric rules, uses only mask shape (elong/solidity/bend/
           eccentricity etc., 12 features), z-score weighted. Zero GPU cost,
           about 10s on mouse data.
  - dense : first pre-screen candidate frames with geom (top 30), then score them
           with the default semantics of plugin dense_rank_testlike.py: sample
           n_points query points on the mask PCA principal axis, run query-based
           matching against n_refs uniformly picked reference frames, count matches
           aligned within align_thr of the sampled points,
           score = z(n_matches) + 0.5 * z(mean conf).

Plugin source: softgate_infer_pack_0906
  01_softgate/select_anchor_unsupervised.py  — geometric features + score fusion
  01_softgate/dense_rank_testlike.py          — dense reference scoring
This version has been adapted to the mutracker directory layout and does not
depend on the plugin's materialize_testlike directory; it reads data directly from
our per-id SAM3 masks (frame_XXXXXX_id_Y.png).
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

# The inference module lives in the inference/ subdirectory of the repo root;
# it must be added to sys.path to be importable
_REPO_ROOT = Path(__file__).resolve().parents[2]
for _d in (str(_REPO_ROOT), str(_REPO_ROOT / "inference")):
    if _d not in sys.path:
        sys.path.insert(0, _d)


# ── Frame and mask naming ─────────────────────────────────────────────────────

_FRAME_EXTS = {".png", ".jpg", ".jpeg", ".bmp"}
_MASK_RE = re.compile(r"^frame_(\d+)_id_(\d+)\.png$")
_NUM_RE = re.compile(r"^0*(\d+)$")


def frame_sort_key(p: Path):
    """Consistent with sam3_kit.collect_frame_files: sort numerically by frame number."""
    m = _NUM_RE.fullmatch(p.stem)
    return (0, int(m.group(1)), p.name) if m else (1, 0, p.name)


def list_frames(frames_dir: Path) -> List[Path]:
    """List the frames used for segmentation / anchor selection, in the same order
    as the frame_XXXXXX index in mask filenames.

    Only images with purely numeric names are collected (sam3_kit.collect_frame_files
    also only takes stem.isdigit()), and they are sorted numerically: the mask's
    frame_idx is the "sorted position", not the number in the filename.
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
    """Union of all ID masks for a single frame (uint8 0/1). Returns None if there is no mask."""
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


# ── Pure geometric features (from select_anchor_unsupervised.py) ──────────────

def mask_feats(m: np.ndarray) -> Optional[Dict[str, float]]:
    """Geometric features of a single frame's union mask, matching plugin
    select_anchor_unsupervised.py:mask_feats item by item.

    The mask uses the largest-area outer contour (original behavior) without
    merging multiple connected components; contrast / dark_mean / bbox_aspect are
    filled in on the full image by image_extra_feats.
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

    # Skeleton bending: simplify the outer contour with approxPolyDP first, then
    # look at direction changes of adjacent vectors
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
        # Filled in by image_extra_feats
        "contrast": 0.0,
        "dark_mean": 0.0,
        "bbox_aspect": 1.0,
    }


def image_extra_feats(img: np.ndarray, pct: float = 28.0) -> Dict[str, float]:
    """Whole-frame dark-region statistics (original image_extra_feats): contrast / dark_mean / bbox_aspect."""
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


# expanded default weights (frame selection does not use RMSE; exactly matches the
# plugin's EXPANDED_WEIGHTS)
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
    """Fuse each row's feature dict into a scalar score (higher means more likely a good anchor frame).

    Rules copied item by item from plugin select_anchor_unsupervised.py:score_rows:
      - expanded (default): 12-dim weighted z-score, with mu taken as the upper
        median of elong
      - sweet_upper_med   : -z(|elong-mu|) + 0.5*z(sol) - 0.5*z(bend)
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
    """Pure geometric anchor selection: compute features and scores per frame, return
    all frames sorted by descending score (no truncation).

    progress(label, cur, total): optional progress callback; called about once every
    1% of frames processed.
    """
    frame_files = list_frames(frames_dir)
    if not frame_files:
        return []

    logical = list(range(0, len(frame_files), max(1, int(skip_every))))
    total = len(logical)
    step = max(total // 100, 1)
    counter = {"n": 0}
    counter_lock = threading.Lock()

    # Pre-scan: union mask + gray image for each frame (concurrent via thread pool)
    def collect(idx: int) -> Optional[Tuple[int, np.ndarray, Optional[np.ndarray]]]:
        # The mask filename index equals the sorted position in the frame directory
        # (that is how SAM3 propagate names frame_idx), independent of whether frame
        # files start at 0 or 1, so frame_index_offset must not be added.
        union = union_mask(masks_dir, ids, idx)
        gray = None if union is None else cv2.imread(str(frame_files[idx]), cv2.IMREAD_GRAYSCALE)
        with counter_lock:
            counter["n"] += 1
            done = counter["n"]
        if progress is not None and (done % step == 0 or done == total):
            progress("Scanning frame geometry", done, total)
        return None if union is None else (idx, union, gray)

    # Bounded prefetch: the thread pool decodes at most `prefetch` frames at a time
    # (roughly workers*4 images), and the main loop computes features and releases
    # arrays as soon as one frame arrives.
    # The old form list(ex.map(...)) kept gray + union mask of all frames in memory
    # at once, which is ~90 GB+ for 15k frames (~6 MB each) and could blow up the
    # whole server's memory.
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
    """Truncate the (already score-descending) feature rows into the top_n entries returned to the frontend."""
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
    """Pure geometric anchor selection (strictly matching the plugin's expanded rules). Returns the top_n recommendations, in descending score order."""
    rows = compute_geom_rows(frames_dir, masks_dir, ids,
                             skip_every=skip_every, workers=workers, progress=progress)
    return top_entries(rows, top_n)


# ── Anchor selection result cache ─────────────────────────────────────────────
# Geometric anchor selection reads a mask + original image per frame, which takes
# a dozen-plus minutes for mouse-scale data (15000 frames x 5 IDs).
# The result depends only on the contents of the frames / masks directories and
# the ID list, so a signature of "directory mtime + IDs" is persisted to disk:
# repeated requests over the same segmentation artifacts hit the cache directly
# and are not recomputed.

CACHE_VERSION = 1


def geom_cache_signature(frames_dir: Path, masks_dir: Path,
                         ids: List[int]) -> Dict[str, Any]:
    """Invalidation signature of geometric anchor results (changing directory contents or IDs changes the signature)."""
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
    """Read the cache; returns None if the signature does not match (artifacts changed)."""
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
    """Atomically write the cache; failures are silent (the cache only speeds things up, it does not affect functionality)."""
    p = Path(path)
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(p.name + ".tmp")
        tmp.write_text(json.dumps({"signature": signature, "rows": rows},
                                  ensure_ascii=False), encoding="utf-8")
        tmp.replace(p)
    except OSError:
        pass


# ── Dense reference scoring (from dense_rank_testlike.py) ─────────────────────

def _prepare_model(cfg_path: Path, ckpt_path: Path, device: str = "cuda"):
    """Load the EloFTR matcher. Reuses the same PL_LoFTR + config.merge_from_file as the inference scripts."""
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
    """Uniformly pick k indices from 0..n-1 (matching the plugin's uniform_pick)."""
    if k >= n:
        return list(range(n))
    if k <= 1:
        return [0]
    return sorted({int(round(i * (n - 1) / (k - 1))) for i in range(k)})


def _sample_xy_random(mask: Optional[np.ndarray], n: int, rng, size: Tuple[int, int]) -> np.ndarray:
    """Uniformly sample n random points inside the mask; falls back to a regular grid when there is no mask."""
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
    """Sample points at equal spacing along the mask PCA principal axis (the head-to-tail keypoint chain), matching the plugin's sample_xy_axis."""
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
    """Count, for sample b, the matches falling within align_thr of the sampled points and their mean mconf."""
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
    """Dense anchor selection: geometric coarse screening of candidates + EloFTR reference-frame matching scores.

    Scoring details align with the plugin dense_rank_testlike.py default configuration:
    sample_mode=axis / score_mode=axis_kpts / n_points=12 / align_thr=8 / n_refs=10.

    progress(label, cur, total): optional progress callback (coarse screening per
    frame + scoring per candidate frame).
    """
    import torch
    from pathlib import Path as _Path

    frame_files = list_frames(frames_dir)
    if not frame_files:
        return []

    if progress is not None:
        progress("Pre-screening candidate frames", 0, 0)
    N = len(frame_files)
    # Candidate frames: coarse geometric screening first -> top 30 highest-scoring
    # frames become candidates (sampling one frame every ~50)
    geom_top = suggest_anchor_geom(
        frames_dir, masks_dir, ids, top_n=60,
        skip_every=max(1, N // 200),
        progress=progress,
    )
    candidates = [r["frame_idx"] for r in geom_top[:30]]
    if not candidates:
        return []

    # Reference frames: uniformly pick n_refs of the candidates (matching the plugin's uniform_pick)
    idxs = _uniform_pick(len(candidates), n_refs)
    refs = ref_frames if ref_frames else [candidates[i] for i in idxs]
    rng = np.random.default_rng(seed)

    if progress is not None:
        progress("Loading matcher model", 0, 0)
    model = _prepare_model(_Path(cfg_path), _Path(ckpt_path), device)

    def _testlike(idx: int) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """Build the testlike image for frame idx (blackout + bg_mean + edge) and its union mask."""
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
            # blackout the other mice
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
    # Same as the plugin: query points are n_points samples on the mask principal
    # axis (each frame sampled with its own mask), matching results are back-filled
    # with query-based semantics, then matches within align_thr of the sampled
    # points are counted.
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
    # Same as the plugin: score = z(n_matches) + 0.5 * z(mean conf)
    n_arr = np.array([r["n_matches"] for r in rows], dtype=np.float64)
    c_arr = np.array([r["mean_conf"] for r in rows], dtype=np.float64)
    scores = ((n_arr - n_arr.mean()) / (n_arr.std() + 1e-8)
              + 0.5 * (c_arr - c_arr.mean()) / (c_arr.std() + 1e-8))
    for r, s in zip(rows, scores):
        r["score"] = float(s)
    rows.sort(key=lambda r: r["score"], reverse=True)
    return rows[:top_n]


def _main() -> int:
    """CLI entry point for dense anchor selection.

    The web service runs in an environment without torch, so dense is executed by
    this script as a subprocess inside the pipeline environment.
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
    ap.add_argument("--n-refs", type=int, default=10, help="number of reference frames")
    ap.add_argument("--n-points", type=int, default=12, help="number of sample points on the mask principal axis")
    ap.add_argument("--align-thr", type=float, default=8.0, help="pixel threshold for aligning matched points")
    ap.add_argument("--sample-mode", default="axis", choices=["axis", "random"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="", help="write JSON here instead of stdout")
    a = ap.parse_args()

    def _emit(label: str, cur: int, total: int) -> None:
        # The web backend runs this script as a subprocess and parses stderr line by
        # line to update the progress bar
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
