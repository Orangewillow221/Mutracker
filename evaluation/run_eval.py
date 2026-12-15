#!/usr/bin/env python3
"""Evaluation CLI (run in the sleap environment): read the project config and compute metrics for all test videos that have GT."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from evaluation.generic_eval import combined, evaluate_video  # noqa: E402
from tap.config import ProjectConfig  # noqa: E402
from tap.stages.prepare import masks_for  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--only", default=None)
    ap.add_argument("--stddev", type=float, default=0.1)
    args = ap.parse_args()

    cfg = ProjectConfig.load(args.config)
    n_kp = int(cfg.sec("evaluation")["keypoints_per_id"])
    out_dir = cfg.metrics_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    match_root = cfg.match_dir()

    rows, pairs = [], []
    for v in cfg.test_videos:
        if args.only and v.name != args.only:
            continue
        if v.gt is None:
            print(f"[skip] {v.name} has no gt")
            continue
        match_dir = match_root / v.name
        if not match_dir.is_dir():
            raise FileNotFoundError(f"missing prediction directory {match_dir}; run inference first")
        r = evaluate_video(v.frames, v.gt, match_dir, v.anchor_points,
                           v.anchor_frame, len(cfg.ids), n_kp, args.stddev)
        pairs.append(r.pop("_pair"))
        r["video"] = v.name
        rows.append(r)
        print(f"{v.name:16} n={r['n_frames']:3d}  RMSE(all)={r['rmse_all']:7.2f} "
              f"RMSE(end)={r['rmse_endpoints']:7.2f}  HOTA(all)={r['hota_all']:.3f} "
              f"HOTA(end)={r['hota_endpoints']:.3f}", flush=True)

    if not rows:
        print("No videos to evaluate (test videos need gt)")
        return 1

    # Summary: equal-weight mean + frame-weighted
    def wmean(key):
        wsum = sum(r["n_frames"] for r in rows)
        return sum(r[key] * r["n_frames"] for r in rows) / wsum
    summary = {k: {
        "mean": sum(r[k] for r in rows) / len(rows),
        "wframe": wmean(k),
    } for k in ("rmse_all", "rmse_endpoints", "hota_all", "hota_endpoints")}
    comb = combined(pairs, n_kp, args.stddev)
    summary["hota_all"]["combined"] = comb["hota_all_combined"]
    summary["hota_endpoints"]["combined"] = comb["hota_endpoints_combined"]

    with (out_dir / "per_video.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["video", "n_frames", "rmse_all",
                                          "rmse_endpoints", "hota_all", "hota_endpoints"])
        w.writeheader(); w.writerows(rows)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\nSUMMARY (mean / frame-weighted):")
    for k, v in summary.items():
        print(f"  {k:16} mean={v['mean']:.3f}  wframe={v['wframe']:.3f}")
    print(f"\nWrote {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
