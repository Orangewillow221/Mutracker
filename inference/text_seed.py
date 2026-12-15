"""Automatic seeding without annotation points: use a batch of text prompts to automatically
find a frame where "all animals are in view" and generate seed points.

The idea comes from auto_seed_sam3:
  1. Try candidate words one by one (first shortlist the top few on 1 frame, then verify
     stability on 2 frames), picking the prompt by "fraction of frames where the deduplicated
     count matches, plus mean score";
  2. Sample several frames by stride with that word, then count instances after dedup +
     edge removal + fragment removal;
  3. The animal count is the mode of the detected counts over scanned frames (not preset);
     among frames with the matching count, no mutual adhesion and similar areas, pick the
     most open one;
  4. Take points_per_id torso points per instance, returning {"ann_frame_idx": N, "id_points": {...}}.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt

# "animal" / "creature" / "object" are not detected on most microscopy / top-down data;
# species words work best, while "small object" / "dark object" do not depend on a species
# name and serve as a fallback.
CANDIDATE_PROMPTS = [
    "mouse", "rat", "worm", "C. elegans", "drosophila", "insect", "fish", "zebrafish",
    "ant", "bee", "spider", "beetle", "larva", "tadpole", "frog", "bird", "lizard",
    "snake", "monkey", "cat", "dog", "pig", "cow", "sheep", "horse",
    "small object", "dark object",
]

COLORS = [(255, 0, 0), (0, 255, 0), (0, 128, 255), (255, 255, 0), (255, 0, 255),
          (0, 255, 255), (255, 128, 0), (128, 0, 255)]

FRAME_EXTS = {".jpg", ".jpeg", ".png"}


def list_frames(frames_dir: Path) -> List[Path]:
    return sorted(p for p in Path(frames_dir).iterdir() if p.suffix.lower() in FRAME_EXTS)


def dedupe(masks, scores, min_score, overlap_thr):
    """Keep from highest to lowest score; drop anything overlapping a kept instance above the threshold (fragments/duplicate boxes)."""
    kept = []
    for k in np.argsort(-scores):
        if scores[k] < min_score:
            break
        m = masks[k]
        a = m.sum()
        if a == 0:
            continue
        dup = False
        for j in kept:
            inter = np.logical_and(m, masks[j]).sum()
            if inter / min(a, masks[j].sum()) > overlap_thr:
                dup = True
                break
        if not dup:
            kept.append(k)
    return kept


def min_gap(masks, scale: int = 4) -> float:
    """Minimum pixel gap between any two instances (computed downsampled, returned in original-image scale)."""
    small = [cv2.resize(m.astype(np.uint8), None, fx=1 / scale, fy=1 / scale,
                        interpolation=cv2.INTER_NEAREST).astype(bool) for m in masks]
    best = np.inf
    for i in range(len(small)):
        if not small[i].any():
            return 0.0
        dt = distance_transform_edt(~small[i])
        for j in range(i + 1, len(small)):
            if small[j].any():
                best = min(best, dt[small[j]].min())
    return float(best * scale)


def filter_kept(masks, kept, border: int = 2, min_area_frac: float = 0.25):
    """Remove instances touching the image border (false positives outside the frame, half-visible animals) and fragments far smaller than the median area."""
    out = []
    for k in kept:
        m = masks[k]
        if (m[:border].any() or m[-border:].any()
                or m[:, :border].any() or m[:, -border:].any()):
            continue
        out.append(k)
    if out:
        med = np.median([masks[k].sum() for k in out])
        out = [k for k in out if masks[k].sum() >= min_area_frac * med]
    return out


def detect(proc, state, prompt, min_score, overlap_thr):
    proc.reset_all_prompts(state)
    out = proc.set_text_prompt(prompt, state)
    scores = out["scores"].float().cpu().numpy()
    masks = out["masks"].cpu().numpy().astype(bool)
    masks = masks.reshape(len(masks), *masks.shape[-2:])
    kept = filter_kept(masks, dedupe(masks, scores, min_score, overlap_thr))
    return masks, scores, kept


def body_points(mask, n: int):
    """n points on the torso: take the core region where the distance transform is deeper, sample points along the main axis by quantile, then snap them back."""
    dt = distance_transform_edt(mask)
    core = dt >= 0.5 * dt.max()
    ys, xs = np.nonzero(core)
    pts = np.stack([xs, ys], 1).astype(np.float64)
    if n == 1 or len(pts) < 3:
        k = int(np.argmax(dt[ys, xs]))
        return [[int(xs[k]), int(ys[k])]]
    c = pts.mean(0)
    _, _, vt = np.linalg.svd(pts - c, full_matrices=False)
    proj = (pts - c) @ vt[0]
    out = []
    for q in np.linspace(0.15, 0.85, n):
        target = c + np.quantile(proj, q) * vt[0]
        k = int(np.argmin(((pts - target) ** 2).sum(1)))
        out.append([int(pts[k, 0]), int(pts[k, 1])])
    return out


def mode_count(counts) -> int:
    """Mode of the non-zero counts; ties take the larger value (merged blobs from adhesion are more common than fixed false positives)."""
    vals, freq = np.unique([c for c in counts if c > 0], return_counts=True)
    if len(vals) == 0:
        return 0
    return int(vals[freq == freq.max()].max())


def _even_idxs(n_items: int, n: int) -> List[int]:
    n = max(1, min(n, n_items))
    return list(dict.fromkeys(np.linspace(0, n_items - 1, n).round().astype(int).tolist()))


def _state(proc, path: Path):
    return proc.set_image(Image.open(path).convert("RGB"))


def pick_prompt(proc, frames, n_ids, min_score, overlap_thr, probe_frames=3, log=None,
                progress=None):
    """First shortlist candidate words on 1 frame, then verify on probe_frames frames; returns (prompt, target_count, info).

    progress(cur, total, label): optional progress callback, used for the GUI progress bar.
    """
    idxs = _even_idxs(len(frames), probe_frames)
    first = frames[idxs[0]]
    st = _state(proc, first)
    rough = []
    total_steps = len(CANDIDATE_PROMPTS)
    done_steps = 0

    def tick(label):
        nonlocal done_steps
        done_steps += 1
        if progress:
            progress(done_steps, max(total_steps, done_steps), label)

    for p in CANDIDATE_PROMPTS:
        _, scores, kept = detect(proc, st, p, min_score, overlap_thr)
        rough.append((float(np.mean(scores[kept])) if kept else 0.0, len(kept), p))
        tick("Choosing text prompt")
    rough = [r for r in rough if r[1] > 0]
    if not rough:
        raise ValueError("no candidate text prompt produced any instance; "
                         "try a lower min_score or pass an explicit prompt")
    rough.sort(reverse=True)
    shortlist = [p for _, _, p in rough[:4]]
    if log:
        log("  rough:", [(p, n, round(s, 3)) for s, n, p in rough[:6]])

    stats: Dict[str, Dict[str, list]] = {p: {"counts": [], "scores": []} for p in shortlist}
    total_steps += len(idxs) * max(len(shortlist), 1)
    for i, idx in enumerate(idxs):
        state = st if i == 0 else _state(proc, frames[idx])
        for p in shortlist:
            _, scores, kept = detect(proc, state, p, min_score, overlap_thr)
            stats[p]["counts"].append(len(kept))
            stats[p]["scores"].extend(scores[kept].tolist())
            tick("Validating text prompt")

    ranked = []
    for p, s in stats.items():
        target = n_ids or mode_count(s["counts"])
        hit = (sum(c == target for c in s["counts"]) / len(idxs)) if target else 0.0
        ms = float(np.mean(s["scores"])) if s["scores"] else 0.0
        ranked.append((hit, ms, p, target))
    ranked.sort(reverse=True)
    hit, ms, prompt, target = ranked[0]
    if ms == 0.0:
        raise ValueError("auto prompt selection failed: best candidate detected nothing")
    if log:
        log("  prompt rank:", [(p, t, round(h, 2), round(m, 3)) for h, m, p, t in ranked])
    return prompt, target, {"hit": hit, "mean_score": ms,
                            "counts": stats[prompt]["counts"]}


def scan_frames(proc, frames, prompt, min_score, overlap_thr, stride, max_frames, log=None,
                progress=None):
    """Sample by stride; returns per-frame (idx, kept, masks, scores, gap, area_ratio)."""
    idxs = list(range(0, len(frames), max(1, stride)))[:max_frames]
    rows = []
    for n, idx in enumerate(idxs, start=1):
        state = _state(proc, frames[idx])
        masks, scores, kept = detect(proc, state, prompt, min_score, overlap_thr)
        if progress:
            progress(n, len(idxs), f"Scanning frames {n}/{len(idxs)}")
        if not kept:
            rows.append((idx, [], None, None, 0.0, 0.0))
            continue
        ms = [masks[k] for k in kept]
        areas = np.array([m.sum() for m in ms], dtype=np.float64)
        ratio = float(areas.max() / max(1.0, np.median(areas)))
        rows.append((idx, kept, masks, scores, min_gap(ms), ratio))
    if log:
        good = [(r[0], len(r[1]), round(r[4], 1), round(r[5], 2)) for r in rows if r[1]]
        log("  scan:", good[:20])
    return rows


def choose_frame(rows, want: int):
    """Pick a frame from the scan results: prefer an instance count exactly equal to want,
    otherwise take the closest one (extra instances are dropped by score).

    Returns (idx, kept, masks, scores, gap, mean_score, n_ids, warning).
    """
    cands = []
    for idx, kept, masks, scores, gap, ratio in rows:
        if not kept or gap <= 0 or ratio > 2.5:
            continue
        cands.append((idx, kept, masks, scores, gap, ratio, float(np.mean(scores[kept]))))
    best_detected = max((len(r[1]) for r in rows), default=0)
    if not cands:
        raise ValueError(f"auto-seed found no usable frame (max {best_detected} instances); "
                         f"lower min_score and retry")

    exact = [c for c in cands if len(c[1]) == want]
    if exact:
        pool = exact
    else:
        # smallest abs difference; on ties prefer "over-detection" (can be trimmed to want), then compare gap
        pool = sorted(cands, key=lambda c: (abs(len(c[1]) - want), len(c[1]) < want, -c[4]))
        pool = pool[:1]
    pool.sort(key=lambda c: (c[4], c[6]), reverse=True)
    idx, kept, masks, scores, gap, _ratio, mean_score = pool[0]

    detected = len(kept)
    if detected > want:
        keep_set = set(sorted(kept, key=lambda k: -scores[k])[:want])
        kept = [k for k in kept if k in keep_set]
    n_ids = len(kept)
    warning = ""
    if detected != want:
        if detected > n_ids:
            warning = (f"Detected {detected} instances in this frame (expected {want}); "
                       f"kept the top {n_ids} by score — check the preview image")
        else:
            warning = (f"Only found {detected} instances (expected {want}); "
                       f"generated {detected} IDs for this frame — lower min_score or change n_ids and retry")
    return idx, kept, masks, scores, gap, mean_score, n_ids, warning


def run_auto_seed(proc, req: dict, progress=None) -> dict:
    """Main GUI auto-segmentation flow; returns a structure that can be written directly into
    prompt_points plus preview info.

    progress({pct, label}): optional, real-time progress for long tasks (prompt selection 0-35%, frame scan 36-90%).
    """
    last_pct = 0.0   # keep progress monotonically non-decreasing: total_steps grows mid-way during the pick stage, so cur/total would fall back

    def _emit(pct: float, label: str):
        nonlocal last_pct
        if progress:
            try:
                pct = max(pct, last_pct)
                last_pct = pct
                progress({"pct": round(max(0.0, min(pct, 99.0)), 1), "label": label})
            except Exception:
                pass

    frames_dir = Path(req["frames_dir"])
    frames = list_frames(frames_dir)
    if not frames:
        raise ValueError(f"no frames in {frames_dir}")

    n_ids = int(req.get("n_ids") or 0)
    min_score = float(req.get("min_score") or 0.4)
    overlap_thr = float(req.get("overlap_thr") or 0.5)
    points_per_id = int(req.get("points_per_id") or 3)
    prompt = (req.get("prompt") or "auto").strip()
    max_frames = int(req.get("max_frames") or 25)
    logs = []
    if req.get("verbose"):
        def log(*args):
            logs.append(" ".join(str(a) for a in args))
    else:
        def log(*_a):
            return None

    info = {}
    if prompt in ("", "auto"):
        # The animal count is not preset: pick_prompt only uses it to compute the hit rate;
        # the final value is the mode of the scan results
        _emit(2, "Selecting text prompt")

        def _pick_progress(cur, total, label=None):
            _emit(2 + 33 * (cur / max(total, 1)),
                  label or f"Selecting text prompt ({cur}/{total})")

        prompt, _target, info = pick_prompt(
            proc, frames, n_ids, min_score, overlap_thr,
            probe_frames=int(req.get("probe_frames") or 3), log=log,
            progress=_pick_progress)

    stride = max(1, int(np.ceil(len(frames) / max(1, max_frames))))
    _emit(36, "Scanning frames")

    def _scan_progress(cur, total, label=None):
        _emit(36 + 54 * (cur / max(total, 1)), label or f"Scanning frames {cur}/{total}")

    rows = scan_frames(proc, frames, prompt, min_score, overlap_thr,
                       stride, max_frames, log=log, progress=_scan_progress)
    _emit(92, "Building seed points")

    counts = [len(r[1]) for r in rows]
    want = n_ids or mode_count(counts)
    idx, kept, masks, _scores, gap, mean_score, n_ids, warning = choose_frame(rows, want)

    ms = [masks[k] for k in kept]
    cents = []
    for m in ms:
        ys, xs = np.nonzero(m)
        cents.append((xs.mean(), ys.mean()))
    order = sorted(range(len(ms)), key=lambda i: (cents[i][0], cents[i][1]))

    id_points = {}
    pts_all = []
    for new_id, i in enumerate(order, start=1):
        pts = body_points(ms[i], points_per_id)
        id_points[str(new_id)] = pts
        pts_all.append(pts)

    overlay = req.get("overlay_out")
    if overlay:
        img = Image.open(frames[idx]).convert("RGB")
        vis = np.array(img).astype(np.float32)
        for k, m in enumerate([ms[i] for i in order]):
            c = np.array(COLORS[k % len(COLORS)], np.float32)
            vis[m] = vis[m] * 0.45 + c * 0.55
        vis = vis.clip(0, 255).astype(np.uint8)
        for k, pts in enumerate(pts_all):
            for x, y in pts:
                cv2.circle(vis, (x, y), 5, (255, 255, 255), -1)
                cv2.circle(vis, (x, y), 5, (0, 0, 0), 1)
            x, y = pts[0]
            cv2.putText(vis, str(k + 1), (x + 8, y - 8), cv2.FONT_HERSHEY_SIMPLEX,
                        0.8, (255, 255, 255), 2)
        Path(overlay).parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(vis).save(overlay)

    return {
        "ok": True,
        "action": "auto_seed",
        "prompt": prompt,
        "ann_frame_idx": int(idx),
        "n_ids": int(n_ids),
        "id_points": id_points,
        # With a single animal the pairwise gap is undefined (min_gap returns inf); inf/NaN must
        # not go into the response, otherwise FastAPI's strict JSON encoding raises ValueError
        # and the front end only sees a 500 Internal Server Error
        "gap": round(float(gap), 1) if np.isfinite(gap) else None,
        "mean_score": round(float(mean_score), 3),
        "warning": warning,
        "scan": {"stride": stride, "frames": len(frames), "checked": len(rows),
                 "counts": counts},
        "prompt_info": info,
        "logs": logs,
    }
