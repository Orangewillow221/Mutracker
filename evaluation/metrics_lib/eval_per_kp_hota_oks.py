#!/usr/bin/env python3
"""6worm: compute HOTA per keypoint on the raw inference trajectories of DLC plain / SLEAP GUI / EloFTR.

Similarity uses single-point OKS instead of IoU (COCO formula, scale = the GT individual's visible-point bbox area).

Definitions
-----------
- The input is the track produced by inference (DLC's individual*, SLEAP's track_*, EloFTR's worm1..6);
  no per-frame GT rematch is done; AssA uses the predicted track IDs directly.
- Each keypoint is treated as its own detection class.
- The HOTA implementation follows TrackEval: alpha in {0.05,...,0.95}, reporting HOTA/DetA/AssA averaged over alpha.
- Missing predicted keypoints are interpolated only along the **own track** (``interpolate_pred_tracks``), without involving GT.

EloFTR predictions come from logs/match_zzzworm_seq{N}_r16_blk_nodot_*/id_0{1..6}/
frameB_{frame:06d}_id_0{i}_pred.txt (3 lines of x y per file); frame0 uses the anchor GT
(data/ourdataset/zzzworm_testset/anchor_id_points_seq{N}.txt).
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment
from sleap_io import LabeledFrame, Labels, PredictedInstance, Track
from sleap_nn.evaluation import compute_oks

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from _env import (  # noqa: E402
    DATA_WORM,
    DLC_FULLSEQ_OUT,
    DLC_PROJECTS,
    DLC_SPLIT_ROOT,
    ELOFTR_MATCH_ROOT,
    REPO,
    SLEAP_GUI_PRED,
)
import eval_protocol as proto  # noqa: E402

PARTS = proto.PARTS
SEGS = ["seq1", "seq2", "seq3", "seq4", "seq5"]
SEGS_2MICE = SEGS  # the old script imported it as SEGS_2MICE; the worm version keeps the alias
ALPHAS = np.arange(0.05, 0.99, 0.05)
DEFAULT_OUT = REPO / "logs" / "raw_predictions_fullseq" / "metrics_per_kp_hota_oks"

# EloFTR anchor / test-set GT (frame0 anchor coordinates are read from here)
ELOFTR_TESTSET = REPO / "data" / "ourdataset" / "zzzworm_testset"


# ---------------------------------------------------------------------------
# OKS similarity (single keypoint)
# ---------------------------------------------------------------------------

def bbox_area(pts: np.ndarray) -> float:
    """pts (K,2); bbox area of the visible points, at least 1.0."""
    ok = np.isfinite(pts).all(axis=1)
    if ok.sum() < 2:
        return 1.0
    wh = np.ptp(pts[ok], axis=0)
    return float(max(wh[0] * wh[1], 1.0))


def single_kp_oks(
    gt_xy: np.ndarray, pr_xy: np.ndarray, area: float, stddev: float
) -> float:
    s = compute_oks(
        gt_xy.reshape(1, 1, 2),
        pr_xy.reshape(1, 1, 2),
        scale=np.array([area], dtype=float),
        stddev=stddev,
        use_cocoeval=True,
    )
    v = float(np.squeeze(s))
    return 0.0 if not np.isfinite(v) else v


# ---------------------------------------------------------------------------
# TrackEval-compatible HOTA (similarity replaces IoU)
# ---------------------------------------------------------------------------

def _finalize_hota(res: dict) -> dict:
    res["DetRe"] = res["HOTA_TP"] / np.maximum(1, res["HOTA_TP"] + res["HOTA_FN"])
    res["DetPr"] = res["HOTA_TP"] / np.maximum(1, res["HOTA_TP"] + res["HOTA_FP"])
    res["DetA"] = res["HOTA_TP"] / np.maximum(
        1, res["HOTA_TP"] + res["HOTA_FN"] + res["HOTA_FP"]
    )
    res["HOTA"] = np.sqrt(res["DetA"] * res["AssA"])
    res["OWTA"] = np.sqrt(res["DetRe"] * res["AssA"])
    res["HOTA(0)"] = float(res["HOTA"][0])
    res["LocA(0)"] = float(res["LocA"][0])
    res["HOTALocA(0)"] = res["HOTA(0)"] * res["LocA(0)"]
    return res


def hota_eval_sequence(
    gt_ids: Sequence[np.ndarray],
    tracker_ids: Sequence[np.ndarray],
    similarity_scores: Sequence[np.ndarray],
) -> dict:
    """Single-sequence HOTA, logic aligned with JonathonLuiten/TrackEval ``metrics/hota.py``."""
    gmap: Dict[object, int] = {}
    tmap: Dict[object, int] = {}
    gt_ids2: List[np.ndarray] = []
    tr_ids2: List[np.ndarray] = []
    for g, t in zip(gt_ids, tracker_ids):
        gg, tt = [], []
        for x in g:
            if x not in gmap:
                gmap[x] = len(gmap)
            gg.append(gmap[x])
        for x in t:
            if x not in tmap:
                tmap[x] = len(tmap)
            tt.append(tmap[x])
        gt_ids2.append(np.asarray(gg, dtype=int))
        tr_ids2.append(np.asarray(tt, dtype=int))

    n_gt_ids, n_tr_ids = len(gmap), len(tmap)
    num_gt_dets = sum(len(x) for x in gt_ids2)
    num_tr_dets = sum(len(x) for x in tr_ids2)

    res = {
        f: np.zeros(len(ALPHAS), dtype=float)
        for f in (
            "HOTA_TP",
            "HOTA_FN",
            "HOTA_FP",
            "HOTA",
            "DetA",
            "AssA",
            "DetRe",
            "DetPr",
            "AssRe",
            "AssPr",
            "LocA",
            "OWTA",
        )
    }
    res["HOTA(0)"] = 0.0
    res["LocA(0)"] = 0.0
    res["HOTALocA(0)"] = 0.0

    if num_tr_dets == 0:
        res["HOTA_FN"][:] = num_gt_dets
        res["LocA"][:] = 1.0
        res["LocA(0)"] = 1.0
        return _finalize_hota(res)
    if num_gt_dets == 0:
        res["HOTA_FP"][:] = num_tr_dets
        res["LocA"][:] = 1.0
        res["LocA(0)"] = 1.0
        return _finalize_hota(res)

    potential_matches_count = np.zeros((n_gt_ids, n_tr_ids))
    gt_id_count = np.zeros((n_gt_ids, 1))
    tracker_id_count = np.zeros((1, n_tr_ids))

    for gids, tids, sim in zip(gt_ids2, tr_ids2, similarity_scores):
        if len(gids) and len(tids):
            sim = np.asarray(sim, dtype=float)
            denom = sim.sum(0)[None, :] + sim.sum(1)[:, None] - sim
            sim_iou = np.zeros_like(sim)
            mask = denom > np.finfo(float).eps
            sim_iou[mask] = sim[mask] / denom[mask]
            potential_matches_count[gids[:, None], tids[None, :]] += sim_iou
        gt_id_count[gids] += 1
        tracker_id_count[0, tids] += 1

    global_alignment_score = potential_matches_count / np.maximum(
        1e-10, gt_id_count + tracker_id_count - potential_matches_count
    )
    matches_counts = [np.zeros_like(potential_matches_count) for _ in ALPHAS]

    for gids, tids, sim in zip(gt_ids2, tr_ids2, similarity_scores):
        if len(gids) == 0:
            for a in range(len(ALPHAS)):
                res["HOTA_FP"][a] += len(tids)
            continue
        if len(tids) == 0:
            for a in range(len(ALPHAS)):
                res["HOTA_FN"][a] += len(gids)
            continue
        sim = np.asarray(sim, dtype=float)
        score_mat = global_alignment_score[gids[:, None], tids[None, :]] * sim
        match_rows, match_cols = linear_sum_assignment(-score_mat)
        for a, alpha in enumerate(ALPHAS):
            m = sim[match_rows, match_cols] >= alpha - np.finfo(float).eps
            ar, ac = match_rows[m], match_cols[m]
            nm = len(ar)
            res["HOTA_TP"][a] += nm
            res["HOTA_FN"][a] += len(gids) - nm
            res["HOTA_FP"][a] += len(tids) - nm
            if nm:
                res["LocA"][a] += float(sim[ar, ac].sum())
                matches_counts[a][gids[ar], tids[ac]] += 1

    for a in range(len(ALPHAS)):
        mc = matches_counts[a]
        ass_a = mc / np.maximum(1, gt_id_count + tracker_id_count - mc)
        res["AssA"][a] = float(np.sum(mc * ass_a) / max(1, res["HOTA_TP"][a]))
        ass_re = mc / np.maximum(1, gt_id_count)
        res["AssRe"][a] = float(np.sum(mc * ass_re) / max(1, res["HOTA_TP"][a]))
        ass_pr = mc / np.maximum(1, tracker_id_count)
        res["AssPr"][a] = float(np.sum(mc * ass_pr) / max(1, res["HOTA_TP"][a]))

    res["LocA"] = np.maximum(1e-10, res["LocA"]) / np.maximum(1e-10, res["HOTA_TP"])
    return _finalize_hota(res)


def combine_sequences(all_res: List[dict]) -> dict:
    """TrackEval ``combine_sequences``: sum TP/FN/FP, weight Ass* / LocA by TP."""
    out = {f: np.zeros(len(ALPHAS), dtype=float) for f in ("HOTA_TP", "HOTA_FN", "HOTA_FP")}
    for r in all_res:
        for f in out:
            out[f] += r[f]
    for f in ("AssA", "AssRe", "AssPr"):
        out[f] = sum(r[f] * r["HOTA_TP"] for r in all_res) / np.maximum(
            1e-10, out["HOTA_TP"]
        )
    out["LocA"] = sum(r["LocA"] * r["HOTA_TP"] for r in all_res) / np.maximum(
        1e-10, out["HOTA_TP"]
    )
    return _finalize_hota(out)


def mean_over_alphas(res: dict) -> Dict[str, float]:
    return {
        k: float(np.mean(res[k]))
        for k in ("HOTA", "DetA", "AssA", "DetRe", "DetPr", "LocA", "OWTA")
    }


# ---------------------------------------------------------------------------
# Per-keypoint sequence packing
# ---------------------------------------------------------------------------

def extract_per_kp_sequence(
    gt_labels: Labels, pred_labels: Labels, kp_idx: int, stddev: float
) -> Tuple[List[np.ndarray], List[np.ndarray], List[np.ndarray]]:
    pred_by = {lf.frame_idx: lf for lf in pred_labels.labeled_frames}
    gt_ids_list: List[np.ndarray] = []
    tr_ids_list: List[np.ndarray] = []
    sims: List[np.ndarray] = []

    for glf in sorted(gt_labels.labeled_frames, key=lambda x: x.frame_idx):
        plf = pred_by.get(glf.frame_idx)
        g_ids, g_xy, g_area = [], [], []
        for inst in glf.instances:
            if inst.track is None:
                continue
            pts = inst.numpy()[:, :2]
            xy = pts[kp_idx]
            if not np.isfinite(xy).all():
                continue
            g_ids.append(str(inst.track.name))
            g_xy.append(xy)
            g_area.append(bbox_area(pts))

        t_ids, t_xy = [], []
        if plf is not None:
            for inst in plf.instances:
                if inst.track is None:
                    continue
                pts = inst.numpy()[:, :2]
                xy = pts[kp_idx]
                if not np.isfinite(xy).all():
                    continue
                t_ids.append(str(inst.track.name))
                t_xy.append(xy)

        sim = np.zeros((len(g_ids), len(t_ids)), dtype=float)
        for i in range(len(g_ids)):
            for j in range(len(t_ids)):
                sim[i, j] = single_kp_oks(g_xy[i], t_xy[j], g_area[i], stddev)

        gt_ids_list.append(np.array(g_ids, dtype=object))
        tr_ids_list.append(np.array(t_ids, dtype=object))
        sims.append(sim)

    return gt_ids_list, tr_ids_list, sims


# ---------------------------------------------------------------------------
# Prediction loading (preserve raw track names)
# ---------------------------------------------------------------------------

def dlc_to_labels_with_tracks(
    pred_dir: Path, gt_labels: Labels, name_to_idx: Dict[str, int]
) -> Labels:
    """Same as ``proto.dlc_to_labels``, but builds Track objects named individual0/1 etc. (without mapping to GT)."""
    df = proto._read_dlc_table(pred_dir)
    dfx = df.xs("x", level="coords", axis=1)
    dfy = df.xs("y", level="coords", axis=1)
    try:
        dfl = df.xs("likelihood", level="coords", axis=1)
    except KeyError:
        dfl = None
    if "scorer" in (dfx.columns.names or []):
        scorer = dfx.columns.get_level_values("scorer").unique()[0]
        dfx = dfx.xs(scorer, level="scorer", axis=1)
        dfy = dfy.xs(scorer, level="scorer", axis=1)
        if dfl is not None:
            dfl = dfl.xs(scorer, level="scorer", axis=1)

    indivs = list(dfx.columns.get_level_values("individuals").unique())
    video = gt_labels.videos[0]
    skeleton = gt_labels.skeletons[0]
    tracks = {name: Track(name=str(name)) for name in indivs}

    by_idx: Dict[int, List[PredictedInstance]] = {}
    for row_idx in dfx.index:
        name = Path(str(row_idx)).name
        if name not in name_to_idx:
            continue
        frame_idx = name_to_idx[name]
        insts: List[PredictedInstance] = []
        for indiv in indivs:
            pts = np.full((len(PARTS), 2), np.nan, dtype=np.float64)
            scores = np.full(len(PARTS), np.nan, dtype=np.float64)
            for k, part in enumerate(PARTS):
                try:
                    pts[k, 0] = float(dfx.loc[row_idx, (indiv, part)])
                    pts[k, 1] = float(dfy.loc[row_idx, (indiv, part)])
                except (KeyError, TypeError, ValueError):
                    continue
                if dfl is not None:
                    try:
                        scores[k] = float(dfl.loc[row_idx, (indiv, part)])
                    except (KeyError, TypeError, ValueError):
                        pass
            if np.all(np.isnan(pts)):
                continue
            ps = np.where(np.isnan(scores), 0.0, scores)
            sc = float(np.nanmean(scores)) if np.any(~np.isnan(scores)) else 1.0
            insts.append(
                PredictedInstance.from_numpy(
                    points_data=pts,
                    skeleton=skeleton,
                    point_scores=ps,
                    score=sc,
                    track=tracks[indiv],
                )
            )
        by_idx[frame_idx] = insts

    lfs = [
        LabeledFrame(
            video=video, frame_idx=lf.frame_idx, instances=by_idx.get(lf.frame_idx, [])
        )
        for lf in gt_labels.labeled_frames
    ]
    return Labels(
        labeled_frames=lfs,
        videos=[video],
        skeletons=[skeleton],
        tracks=list(tracks.values()),
    )


def ensure_pred_tracks(pred: Labels) -> Labels:
    """Attach a temporary Track to instances that lack one (use sparingly; the DLC path already builds tracks explicitly)."""
    track_objs = {t.name: t for t in (pred.tracks or [])}
    anon = 0
    new_lfs = []
    for lf in pred.labeled_frames:
        insts = []
        for inst in lf.instances:
            if inst.track is None:
                name = f"untracked_{anon}"
                anon += 1
                track_objs.setdefault(name, Track(name=name))
                pts = inst.numpy()
                ps = getattr(inst, "point_scores", None)
                if ps is None:
                    ps = np.ones(len(pts), dtype=float)
                sc = float(getattr(inst, "score", 1.0) or 1.0)
                inst = PredictedInstance.from_numpy(
                    points_data=pts,
                    skeleton=inst.skeleton,
                    point_scores=np.asarray(ps, dtype=float),
                    score=sc,
                    track=track_objs[name],
                )
            else:
                track_objs.setdefault(inst.track.name, inst.track)
            insts.append(inst)
        new_lfs.append(
            LabeledFrame(video=lf.video, frame_idx=lf.frame_idx, instances=insts)
        )
    return Labels(
        labeled_frames=new_lfs,
        videos=pred.videos,
        skeletons=pred.skeletons,
        tracks=list(track_objs.values()),
    )


# ---------------------------------------------------------------------------
# EloFTR prediction loading
# ---------------------------------------------------------------------------

def find_eloftr_match_dir(
    seg: str, match_root: Path, tag: Optional[str] = None, dot_tag: str = "nodot"
) -> Optional[Path]:
    """Find logs/match_zzzworm_seq{N}_r16_blk_<dot_tag>_<timestamp>/; tag may pin a timestamp.

    ``dot_tag``: corresponds to inference DRAW_CENTROID_DOT -- nodot (dot-free weights) or dot (dot weights).
    """
    suffix = f"{tag}*" if tag else "*"
    cands = sorted(
        p
        for p in match_root.glob(f"match_zzzworm_{seg}_r16_blk_{dot_tag}_{suffix}")
        if p.is_dir()
    )
    return cands[-1] if cands else None


def parse_anchor_id_points(path: Path) -> np.ndarray:
    """anchor_id_points_seq{N}.txt -> (6, 3, 2), NaN for missing.

    The file is a single line shaped like ``1:(176,106),(173,139),(167,173);2:(...);...;6:(...)``.
    """
    out = np.full((6, 3, 2), np.nan, dtype=np.float64)
    text = path.read_text(encoding="utf-8").strip()
    for m in re.finditer(r"(\d+)\s*:\s*([^;]*)", text):
        iid = int(m.group(1)) - 1
        if not 0 <= iid < 6:
            continue
        xy = re.findall(r"\(\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*\)", m.group(2))
        for k, (x, y) in enumerate(xy[:3]):
            out[iid, k] = (float(x), float(y))
    return out


def _read_pred_points(path: Path) -> np.ndarray:
    """frameB_*_pred.txt (x y per line, usually 3 lines) -> (3, 2), NaN for missing lines."""
    pts = np.full((3, 2), np.nan, dtype=np.float64)
    if not path.is_file():
        return pts
    lines = [ln.strip() for ln in path.read_text().splitlines() if ln.strip()]
    # Tolerate a possible "# x y" comment first line
    lines = [ln for ln in lines if not ln.startswith("#")]
    for k, ln in enumerate(lines[:3]):
        vals = ln.split()
        if len(vals) >= 2:
            try:
                pts[k] = (float(vals[0]), float(vals[1]))
            except ValueError:
                pass
    return pts


def eloftr_to_labels(
    seg: str,
    gt_labels: Labels,
    name_to_idx: Dict[str, int],
    match_root: Path,
    tag: Optional[str] = None,
    dot_tag: str = "nodot",
) -> Optional[Labels]:
    """EloFTR predictions -> Labels, track = worm{i} (id_01..id_06 consistent with the anchor identity)."""
    match_dir = find_eloftr_match_dir(seg, match_root, tag, dot_tag=dot_tag)
    if match_dir is None:
        return None
    anchor_path = ELOFTR_TESTSET / f"anchor_id_points_{seg}.txt"
    anchor = parse_anchor_id_points(anchor_path) if anchor_path.is_file() else None

    video = gt_labels.videos[0]
    skeleton = gt_labels.skeletons[0]
    tracks = {t.name: t for t in gt_labels.tracks}

    by_idx: Dict[int, List[PredictedInstance]] = {}
    for name, frame_idx in name_to_idx.items():
        f = int(Path(name).stem.rsplit("_", 1)[-1])
        insts: List[PredictedInstance] = []
        for i in range(1, 7):
            tname = f"worm{i}"
            if f == 0:
                if anchor is None:
                    continue
                pts = anchor[i - 1].copy()
            else:
                pf = (
                    match_dir
                    / f"id_{i:02d}"
                    / f"frameB_{f:06d}_id_{i:02d}_pred.txt"
                )
                pts = _read_pred_points(pf)
            if np.all(np.isnan(pts)):
                continue
            insts.append(
                PredictedInstance.from_numpy(
                    points_data=pts,
                    skeleton=skeleton,
                    point_scores=np.ones(3, dtype=np.float64),
                    score=1.0,
                    track=tracks.get(tname),
                )
            )
        by_idx[frame_idx] = insts

    lfs = [
        LabeledFrame(video=video, frame_idx=lf.frame_idx, instances=by_idx.get(lf.frame_idx, []))
        for lf in gt_labels.labeled_frames
    ]
    return Labels(
        labeled_frames=lfs,
        videos=[video],
        skeletons=[skeleton],
        tracks=list(gt_labels.tracks),
    )


def load_pred(
    method: str,
    seed: int,
    N: int,
    seg: str,
    gt: Labels,
    name_to_idx: Dict[str, int],
    dlc_fullseq: Path,
    dlc_projects: Path,
    sleap_gui: Path,
    pred_root: Path,
    eloftr_tag: Optional[str] = None,
    eloftr_dot_tag: str = "nodot",
) -> Optional[Labels]:
    """Load the prediction Labels for one method at one (seed,N,seg).

    ``pred_root``: in EloFTR mode this is the logs root (where match_zzzworm_* directories live).
    ``eloftr_dot_tag``: the match directory dot segment (nodot/dot), corresponding to inference DRAW_CENTROID_DOT.
    """
    if method.startswith("eloftr"):
        return eloftr_to_labels(
            seg, gt, name_to_idx, pred_root, eloftr_tag, dot_tag=eloftr_dot_tag
        )

    if method.startswith("dlc"):
        mode = "sa" if "sa" in method else "plain"
        projects_root = (
            dlc_projects if mode == "plain" else Path(f"{dlc_projects}_sa")
        )
        proj_pat = (
            f"6worm_ma_N{N:03d}_seed{seed}_*"
            if mode == "plain"
            else f"6worm_sa_N{N:03d}_seed{seed}_*"
        )
        fullseq = dlc_fullseq / mode / f"seed{seed}" / f"N{N:03d}" / seg
        if fullseq.is_dir() and (
            list(fullseq.glob("image_predictions*.csv")) or list(fullseq.glob("*.h5"))
        ):
            return dlc_to_labels_with_tracks(fullseq, gt, name_to_idx)

        cands = sorted(projects_root.glob(f"{proj_pat}/test_eval"))
        if cands:
            return dlc_to_labels_with_tracks(cands[-1], gt, name_to_idx)
        return None

    # sleap_gui: predictions.slp of the 31 even frames sampled from the full-sequence inference
    slp = sleap_gui / f"seed{seed}" / f"N{N:03d}" / seg / "predictions.slp"
    if slp.is_file():
        return ensure_pred_tracks(proto.sleap_slp_to_labels(slp, gt))
    return None


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--N", type=int, default=100)
    ap.add_argument(
        "--methods",
        nargs="+",
        default=["dlc_plain", "dlc_sa", "sleap_gui", "eloftr_r16"],
        choices=["dlc_plain", "dlc_sa", "sleap_gui", "eloftr_r16"],
    )
    ap.add_argument("--oks-stddev", type=float, default=0.1)
    ap.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT,
        help="Output directory (writes by_kp_hota_oks.csv + README.md)",
    )
    ap.add_argument("--split-root", type=Path, default=DLC_SPLIT_ROOT)
    ap.add_argument("--frames-root", type=Path, default=DATA_WORM)
    ap.add_argument("--dlc-fullseq", type=Path, default=DLC_FULLSEQ_OUT)
    ap.add_argument(
        "--dlc-projects", type=Path, default=DLC_PROJECTS
    )
    ap.add_argument(
        "--sleap-gui",
        type=Path,
        default=SLEAP_GUI_PRED,
    )
    ap.add_argument(
        "--eloftr-root",
        type=Path,
        default=ELOFTR_MATCH_ROOT,
        help="logs root where the EloFTR match_* directories live",
    )
    ap.add_argument(
        "--eloftr-tag",
        default=None,
        help="EloFTR match directory timestamp, e.g. 20260913_104208; defaults to the latest per sequence",
    )
    return ap.parse_args()


def main() -> int:
    ns = parse_args()

    split_root = ns.split_root / (
        "train_size_sweep" if ns.seed == 42 else f"train_size_sweep_seed{ns.seed}"
    )
    if not split_root.is_dir():
        raise SystemExit(f"split root missing: {split_root}")

    gt_cache = {
        seg: proto.build_gt_labels(
            seg, split_root, ns.frames_root, interpolate_missing=False
        )
        for seg in SEGS
    }

    ns.out.mkdir(parents=True, exist_ok=True)
    rows: List[dict] = []

    for method in ns.methods:
        per_kp: Dict[str, List[dict]] = {kp: [] for kp in PARTS}
        for seg in SEGS:
            gt, name_to_idx = gt_cache[seg]
            pred_raw = load_pred(
                method,
                ns.seed,
                ns.N,
                seg,
                gt,
                name_to_idx,
                ns.dlc_fullseq,
                ns.dlc_projects,
                ns.sleap_gui,
                ns.eloftr_root,
                eloftr_tag=ns.eloftr_tag,
            )
            if pred_raw is None:
                print(f"[skip] {method} seed{ns.seed} N{ns.N} {seg}", flush=True)
                continue
            names = sorted(
                {
                    i.track.name
                    for lf in pred_raw.labeled_frames
                    for i in lf.instances
                    if i.track
                }
            )
            print(
                f"{method} {seg}: tracks={names} n_lf={len(pred_raw.labeled_frames)}",
                flush=True,
            )
            pred, _ = proto.interpolate_pred_tracks(pred_raw)
            for ki, kp in enumerate(PARTS):
                gids, tids, sims = extract_per_kp_sequence(
                    gt, pred, ki, ns.oks_stddev
                )
                res = hota_eval_sequence(gids, tids, sims)
                m = mean_over_alphas(res)
                per_kp[kp].append(res)
                rows.append(
                    {
                        "dataset": "6worm",
                        "method": method,
                        "seed": ns.seed,
                        "N": ns.N,
                        "seg": seg,
                        "keypoint": kp,
                        **{k: f"{m[k]:.6f}" for k in m},
                        "HOTA(0)": f"{res['HOTA(0)']:.6f}",
                    }
                )

        print(f"--- {method} COMBINED ---", flush=True)
        hota_list: List[float] = []
        for kp in PARTS:
            if not per_kp[kp]:
                continue
            comb = combine_sequences(per_kp[kp])
            m = mean_over_alphas(comb)
            hota_list.append(m["HOTA"])
            rows.append(
                {
                    "dataset": "6worm",
                    "method": method,
                    "seed": ns.seed,
                    "N": ns.N,
                    "seg": "COMBINED",
                    "keypoint": kp,
                    **{k: f"{m[k]:.6f}" for k in m},
                    "HOTA(0)": f"{comb['HOTA(0)']:.6f}",
                }
            )
            print(
                f"{method:11} {kp:8} HOTA={m['HOTA']:.4f} "
                f"DetA={m['DetA']:.4f} AssA={m['AssA']:.4f} LocA={m['LocA']:.4f}",
                flush=True,
            )
        if hota_list:
            mk = float(np.mean(hota_list))
            rows.append(
                {
                    "dataset": "6worm",
                    "method": method,
                    "seed": ns.seed,
                    "N": ns.N,
                    "seg": "COMBINED",
                    "keypoint": "MEAN_KP",
                    "HOTA": f"{mk:.6f}",
                    "DetA": "",
                    "AssA": "",
                    "DetRe": "",
                    "DetPr": "",
                    "LocA": "",
                    "OWTA": "",
                    "HOTA(0)": "",
                }
            )
            print(f"{method:11} MEAN_KP  HOTA={mk:.4f}", flush=True)

    keys = [
        "dataset",
        "method",
        "seed",
        "N",
        "seg",
        "keypoint",
        "HOTA",
        "DetA",
        "AssA",
        "DetRe",
        "DetPr",
        "LocA",
        "OWTA",
        "HOTA(0)",
    ]
    out_csv = ns.out / "by_kp_hota_oks.csv"
    with out_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in keys})

    (ns.out / "README.md").write_text(
        """# Per-keypoint HOTA (OKS replaces IoU) — 6worm

- Input: raw inference tracks (DLC individual*, SLEAP track_*, EloFTR worm1..6), **no GT rematch**
- Per keypoint separately (point1..point3); similarity = **single-keypoint OKS** (COCO-style),
  scale = GT worm bbox area
- OKS stddev default 0.1; alphas = 0.05..0.95 (TrackEval HOTA)
- Pred missing keypoints filled along own tracks only
- `COMBINED` = TrackEval `combine_sequences` over 5 segs; `MEAN_KP` = mean over 3 keypoints
""",
        encoding="utf-8",
    )

    print("\n===== COMBINED per-kp HOTA =====", flush=True)
    print(
        f"{'method':11} "
        + " ".join(f"{kp[:6]:>7}" for kp in PARTS)
        + f" {'MEAN':>7}",
        flush=True,
    )
    for method in ns.methods:
        vals = []
        for kp in PARTS:
            r = next(
                (
                    x
                    for x in rows
                    if x["method"] == method
                    and x["seg"] == "COMBINED"
                    and x["keypoint"] == kp
                ),
                None,
            )
            vals.append(float(r["HOTA"]) if r else float("nan"))
        print(
            f"{method:11} "
            + " ".join(f"{v:7.4f}" for v in vals)
            + f" {float(np.nanmean(vals)):7.4f}",
            flush=True,
        )
    print(f"wrote {out_csv}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
