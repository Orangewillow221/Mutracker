#!/usr/bin/env python3
"""global100 scheme evaluation: train on the first 100 global frames, test on the remaining 210 frames split evenly into 5 cross-video chunks.

Differences from eval_rmse_hota_n_sweep.py:
  - Test units are test1..test5 (described by chunks.csv), 42 frames per chunk, global frame numbers 100..309;
    test1/3/4 cross original seq boundaries, the time axis uses global frame numbers, and interpolation can bridge the seams.
  - GT / DLC / SLEAP predictions are taken by (src_seg, local_idx), LabeledFrame.frame_idx = global frame number.
  - EloFTR re-propagates with each chunk's first frame as anchor (match_zzzworm_chunk{c}_...),
    local frames 0..41 inside the chunk, local 0 = anchor.

Metric definitions are exactly the same as n_sweep: RMSE(OKS rematch -> align -> interpolate) + per-kp HOTA x2.
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import sleap_io as sio
from sleap_io import Instance, LabeledFrame, Labels, PredictedInstance, Track, Video

import eval_protocol as proto
from _env import (
    DATA_WORM,
    DLC_FULLSEQ_OUT,
    DLC_PROJECTS,
    DLC_SPLIT_ROOT,
    ELOFTR_MATCH_ROOT,
    METRICS_OUT,
    SLEAP_GUI_PRED,
)
from eval_per_kp_hota_oks import (
    _read_pred_points,
    find_eloftr_match_dir,
    parse_anchor_id_points,
)
from eval_rmse_hota_n_sweep import (
    mean5,
    mean_kp_hota,
    mean_kp_hota_combined,
    rematch_then_interp_rmse,
    rmse_wframe,
    hota_wframe,
)

CHUNKS = ["test1", "test2", "test3", "test4", "test5"]
CHUNK_SIZE = 42
METHODS_DEFAULT = ["dlc_plain", "dlc_sa", "sleap_gui", "eloftr_r16"]


def read_chunks(split_root: Path) -> Dict[str, List[Tuple[int, str, int, str]]]:
    """chunks.csv -> {chunk: [(global_idx, src_seg, src_idx, frame_name), ...]}。"""
    path = split_root / "chunks.csv"
    if not path.is_file():
        raise FileNotFoundError(f"missing {path}")
    out: Dict[str, List[Tuple[int, str, int, str]]] = {}
    with path.open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            out.setdefault(r["chunk"], []).append(
                (int(r["global_idx"]), r["src_seg"], int(r["src_idx"]), r["frame_name"])
            )
    for chunk in out:
        out[chunk].sort(key=lambda x: x[0])
    return out


def _points_from_inst(inst: sio.Instance) -> np.ndarray:
    return np.asarray(inst.numpy()[:, :2], dtype=np.float64)


def build_chunk_gt(
    rows: List[Tuple[int, str, int, str]],
    gt_maps: Dict[str, Dict[str, np.ndarray]],
    frame_dirs: Dict[str, Path],
    interpolate_missing: bool,
) -> Tuple[Labels, Dict[Tuple[str, str], int]]:
    """Build the chunk GT Labels (may span source videos), frame_idx = global frame number."""
    skeleton = proto.build_skeleton()
    tracks = [Track(name=n) for n in proto.TRACK_NAMES]
    track_by = {t.name: t for t in tracks}

    names_by_src: Dict[str, List[str]] = {}
    raw: List[np.ndarray] = []
    globals_: List[int] = []
    keys: List[Tuple[str, str]] = []
    for global_idx, src, _local, name in rows:
        names_by_src.setdefault(src, []).append(name)
        raw.append(gt_maps[src][name].copy())
        globals_.append(global_idx)
        keys.append((src, name))
    raw_arr = np.stack(raw, axis=0)
    times = np.asarray(globals_, dtype=np.float64)
    if interpolate_missing:
        raw_arr, stats = proto.interpolate_instance_tensor(raw_arr, times, max_gap=None)
        nmiss = stats["n_missing_before"]
        if nmiss:
            print(
                f"[interp-gt] {stats['n_filled']}/{nmiss} kp filled, "
                f"leftover={stats['n_missing_after']}",
                flush=True,
            )

    videos: Dict[str, Video] = {
        src: Video(backend="image", filename=[str(frame_dirs[src] / n) for n in names])
        for src, names in names_by_src.items()
    }

    lfs: List[LabeledFrame] = []
    key_to_gidx: Dict[Tuple[str, str], int] = {}
    for t, (global_idx, src, _local, name) in enumerate(rows):
        pts = raw_arr[t]
        key_to_gidx[(src, name)] = global_idx
        insts = [
            Instance(skeleton=skeleton, points=pts[i], track=track_by[proto.TRACK_NAMES[i]])
            for i in range(proto.N_INDIV)
            if not np.all(np.isnan(pts[i]))
        ]
        # frame_idx uses the global frame number (video is metadata only; metrics pair/interpolate by frame_idx)
        lfs.append(LabeledFrame(video=videos[src], frame_idx=global_idx, instances=insts))
    return Labels(
        labeled_frames=lfs, videos=list(videos.values()),
        skeletons=[skeleton], tracks=tracks,
    ), key_to_gidx


def _pred_labels_from_pts(
    rows: List[Tuple[int, str, int, str]],
    frame_dirs: Dict[str, Path],
    skeleton: sio.Skeleton,
    per_frame_pts: Dict[Tuple[str, str], List[Tuple[str, np.ndarray, float]]],
) -> Labels:
    """Generic prediction Labels construction: per_frame_pts[(src,name)] = [(track_name, (3,2), score)]."""
    names_by_src: Dict[str, List[str]] = {}
    for _g, src, _l, name in rows:
        names_by_src.setdefault(src, []).append(name)
    videos = {
        src: Video(backend="image", filename=[str(frame_dirs[src] / n) for n in names])
        for src, names in names_by_src.items()
    }
    track_objs: Dict[str, Track] = {}

    lfs: List[LabeledFrame] = []
    for global_idx, src, _local, name in rows:
        insts: List[PredictedInstance] = []
        for tname, pts, score in per_frame_pts.get((src, name), []):
            if np.all(np.isnan(pts)):
                continue
            tr = track_objs.setdefault(tname, Track(name=tname))
            insts.append(
                PredictedInstance.from_numpy(
                    points_data=np.asarray(pts, dtype=np.float64),
                    skeleton=skeleton,
                    point_scores=np.ones(len(proto.PARTS), dtype=np.float64),
                    score=float(score),
                    track=tr,
                )
            )
        lfs.append(LabeledFrame(video=videos[src], frame_idx=global_idx, instances=insts))
    return Labels(
        labeled_frames=lfs, videos=list(videos.values()),
        skeletons=[skeleton], tracks=list(track_objs.values()),
    )


def load_dlc_chunk_pts(
    rows: List[Tuple[int, str, int, str]],
    seed: int,
    n: int,
    dlc_fullseq: Path,
    dlc_projects: Path,
    mode: str = "plain",
) -> Dict[Tuple[str, str], List[Tuple[str, np.ndarray, float]]]:
    """Read each source video's DLC fullseq csv -> instance points for the chunk frames (track = source video individual i)."""
    from visualize_predictions import load_dlc_pred

    projects_root = dlc_projects if mode == "plain" else Path(f"{dlc_projects}_sa")
    proj_pat = (
        f"6worm_ma_N{n:03d}_seed{seed}_*"
        if mode == "plain"
        else f"6worm_sa_N{n:03d}_seed{seed}_*"
    )
    cache: Dict[str, Dict[str, np.ndarray]] = {}
    out: Dict[Tuple[str, str], List[Tuple[str, np.ndarray, float]]] = {}
    for _g, src, _l, name in rows:
        if src not in cache:
            d = dlc_fullseq / mode / f"seed{seed}" / f"N{n:03d}" / src
            csvs = list(d.glob("image_predictions*.csv"))
            if not csvs:
                cands = sorted(projects_root.glob(f"{proj_pat}/test_eval"))
                if cands:
                    csvs = list(cands[-1].glob("image_predictions*.csv"))
            if not csvs:
                raise FileNotFoundError(f"DLC predictions missing for {src} under {d}")
            cache[src] = load_dlc_pred(csvs[0])
        pts6 = cache[src].get(name)
        if pts6 is None:
            continue
        out[(src, name)] = [
            (f"{src}#indiv{i}", pts6[i], 1.0)
            for i in range(pts6.shape[0])
            if not np.all(np.isnan(pts6[i]))
        ]
    return out


def load_sleap_chunk_pts(
    rows: List[Tuple[int, str, int, str]],
    seed: int,
    n: int,
    sleap_pred: Path,
) -> Dict[Tuple[str, str], List[Tuple[str, np.ndarray, float]]]:
    """Read each source video's predictions.slp, keeping the track_* identity (prefixed with the source)."""
    cache: Dict[str, Dict[int, List[Tuple[str, np.ndarray, float]]]] = {}
    out: Dict[Tuple[str, str], List[Tuple[str, np.ndarray, float]]] = {}
    for _g, src, local, name in rows:
        if src not in cache:
            slp = sleap_pred / f"seed{seed}" / f"N{n:03d}" / src / "predictions.slp"
            if not slp.is_file():
                raise FileNotFoundError(slp)
            lp = sio.load_slp(slp)
            m: Dict[int, List[Tuple[str, np.ndarray, float]]] = {}
            for lf in lp:
                items = []
                for k, inst in enumerate(lf.instances):
                    tname = f"{src}#{inst.track.name}" if inst.track is not None else f"{src}#u{k}"
                    items.append((tname, _points_from_inst(inst), float(getattr(inst, "score", 1.0) or 1.0)))
                m[int(lf.frame_idx)] = items
            cache[src] = m
        out[(src, name)] = cache[src].get(local, [])
    return out


def load_eloftr_chunk(
    chunk: str,
    rows: List[Tuple[int, str, int, str]],
    frame_dirs: Dict[str, Path],
    skeleton: sio.Skeleton,
    gt_tracks: List[Track],
    match_root: Path,
    stage_root: Path,
    tag: Optional[str],
    dot_tag: str = "nodot",
) -> Labels:
    """Chunk EloFTR predictions: local 0 = anchor, 1..41 = frameB_{local:06d}_pred."""
    cnum = int(chunk.replace("test", ""))
    match_dir = find_eloftr_match_dir(f"chunk{cnum}", match_root, tag, dot_tag=dot_tag)
    if match_dir is None:
        raise FileNotFoundError(
            f"missing match_zzzworm_chunk{cnum}_r16_blk_{dot_tag}_{tag or '*'} under {match_root}"
        )
    anchor_path = stage_root / f"anchor_id_points_chunk{cnum}.txt"
    anchor = parse_anchor_id_points(anchor_path)

    names_by_src: Dict[str, List[str]] = {}
    for _g, src, _l, name in rows:
        names_by_src.setdefault(src, []).append(name)
    videos = {
        src: Video(backend="image", filename=[str(frame_dirs[src] / nname) for nname in names])
        for src, names in names_by_src.items()
    }
    track_by = {t.name: t for t in gt_tracks}

    lfs: List[LabeledFrame] = []
    for local, (global_idx, src, _local_idx, name) in enumerate(rows):
        insts: List[PredictedInstance] = []
        for i in range(1, 7):
            if local == 0:
                pts = anchor[i - 1].copy()
            else:
                pts = _read_pred_points(
                    match_dir / f"id_{i:02d}" / f"frameB_{local:06d}_id_{i:02d}_pred.txt"
                )
            if np.all(np.isnan(pts)):
                continue
            insts.append(
                PredictedInstance.from_numpy(
                    points_data=pts,
                    skeleton=skeleton,
                    point_scores=np.ones(3, dtype=np.float64),
                    score=1.0,
                    track=track_by[f"worm{i}"],
                )
            )
        lfs.append(LabeledFrame(video=videos[src], frame_idx=global_idx, instances=insts))
    return Labels(
        labeled_frames=lfs, videos=list(videos.values()),
        skeletons=[skeleton], tracks=gt_tracks,
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--split-root", type=Path, default=DLC_SPLIT_ROOT / "global100")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--data-worm", type=Path, default=DATA_WORM)
    ap.add_argument("--dlc-fullseq", type=Path, default=DLC_FULLSEQ_OUT)
    ap.add_argument("--dlc-projects", type=Path, default=DLC_PROJECTS)
    ap.add_argument("--sleap-pred", type=Path, default=SLEAP_GUI_PRED)
    ap.add_argument("--eloftr-root", type=Path, default=ELOFTR_MATCH_ROOT)
    ap.add_argument(
        "--eloftr-stage",
        type=Path,
        default=Path(os.environ.get("TAP_EVAL_DATA", "data/ourdataset/zzzworm_global100")),
    )
    ap.add_argument("--eloftr-tag", default=None, help="match directory timestamp (default: latest)")
    ap.add_argument("--eloftr-dot-tag", default="nodot",
                    help="match directory dot segment (nodot/dot_cross_r8/dot_tilted_cross_r12)")
    ap.add_argument("--methods", nargs="+", default=METHODS_DEFAULT)
    ap.add_argument("--oks-stddev", type=float, default=0.1)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--no-interpolate-gt", action="store_true")
    args = ap.parse_args()

    out_dir = args.out or METRICS_OUT.parent / "metrics_global100"
    out_dir.mkdir(parents=True, exist_ok=True)

    chunks_rows = read_chunks(args.split_root)
    frame_dirs = {
        f"seq{i}": args.data_worm / str(i) / "1" for i in range(1, 6)
    }
    gt_maps = {
        f"seq{i}": proto.parse_gt_csv(args.data_worm / str(i) / "1.csv")
        for i in range(1, 6)
    }

    summary_rows: List[dict] = []
    byseg_rows: List[dict] = []

    for method in args.methods:
        print(f"\n===== {method} =====", flush=True)
        seg_pairs: List[Tuple[Labels, Labels]] = []
        rmses: List[float] = []
        hota_d: List[float] = []
        hota_i: List[float] = []

        for chunk in CHUNKS:
            rows = chunks_rows[chunk]
            gt, _ = build_chunk_gt(
                rows, gt_maps, frame_dirs, interpolate_missing=not args.no_interpolate_gt
            )
            skel = gt.skeletons[0]

            if method.startswith("eloftr"):
                pred = load_eloftr_chunk(
                    chunk, rows, frame_dirs, skel, gt.tracks,
                    args.eloftr_root, args.eloftr_stage, args.eloftr_tag,
                    dot_tag=args.eloftr_dot_tag,
                )
            elif method.startswith("dlc"):
                mode = "sa" if "sa" in method else "plain"
                pts = load_dlc_chunk_pts(
                    rows, args.seed, args.n, args.dlc_fullseq, args.dlc_projects, mode
                )
                pred = _pred_labels_from_pts(rows, frame_dirs, skel, pts)
            elif method.startswith("sleap"):
                pts = load_sleap_chunk_pts(rows, args.seed, args.n, args.sleap_pred)
                pred = _pred_labels_from_pts(rows, frame_dirs, skel, pts)
            else:
                raise ValueError(method)

            rmse = rematch_then_interp_rmse(gt, pred, args.oks_stddev)
            hd = mean_kp_hota(gt, pred, args.oks_stddev, ignore_fp=False)
            hi = mean_kp_hota(gt, pred, args.oks_stddev, ignore_fp=True)
            seg_pairs.append((gt, pred))
            rmses.append(rmse)
            hota_d.append(hd)
            hota_i.append(hi)
            byseg_rows.append(
                {
                    "dataset": "6worm_global100",
                    "seed": args.seed,
                    "method": method,
                    "N": args.n,
                    "seg": chunk,
                    "n_frames": CHUNK_SIZE,
                    "RMSE_oks_match": rmse,
                    "HOTA_direct": hd,
                    "HOTA_ignore": hi,
                }
            )
            print(f"  {chunk}: RMSE={rmse:8.3f}  HOTA_d={hd:.4f}  HOTA_i={hi:.4f}", flush=True)

        weights = [CHUNK_SIZE] * len(CHUNKS)
        hota_comb_d = mean_kp_hota_combined(seg_pairs, args.oks_stddev, ignore_fp=False)
        hota_comb_i = mean_kp_hota_combined(seg_pairs, args.oks_stddev, ignore_fp=True)
        summary_rows.append(
            {
                "dataset": "6worm_global100",
                "seed": args.seed,
                "method": method,
                "N": args.n,
                "n_segs": len(CHUNKS),
                "n_frames": len(CHUNKS) * CHUNK_SIZE,
                "RMSE_oks_match": mean5(rmses),
                "RMSE_oks_match_wframe": rmse_wframe(rmses, weights),
                "HOTA_direct": hota_comb_d,
                "HOTA_direct_wframe": hota_wframe(hota_d, weights),
                "HOTA_ignore": hota_comb_i,
                "HOTA_ignore_wframe": hota_wframe(hota_i, weights),
            }
        )

    summary_path = out_dir / f"summary_seed{args.seed}.csv"
    fields = [
        "dataset", "seed", "method", "N", "n_segs", "n_frames",
        "RMSE_oks_match", "RMSE_oks_match_wframe",
        "HOTA_direct", "HOTA_direct_wframe", "HOTA_ignore", "HOTA_ignore_wframe",
    ]
    with summary_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(summary_rows)

    byseg_path = out_dir / f"by_seg_seed{args.seed}.csv"
    with byseg_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["dataset", "seed", "method", "N", "seg", "n_frames",
                        "RMSE_oks_match", "HOTA_direct", "HOTA_ignore"],
        )
        w.writeheader()
        w.writerows(byseg_rows)

    print(f"\nwrote {summary_path}")
    print(f"wrote {byseg_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
