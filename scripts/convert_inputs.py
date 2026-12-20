#!/usr/bin/env python3
"""Legacy/common annotation formats -> mutracker standard format conversion tool.

Subcommands:
  anchor   legacy anchor string file ("1:(x,y),..;2:..") -> anchor_points.json
  gt       DLC multi-animal csv -> standard gt.csv (--frame-step 10; --only-even keeps only even annotated frames)
  prompt   one annotated frame of a DLC multi-animal csv -> SAM3 prompt_points.json

Examples:
  python scripts/convert_inputs.py anchor anchor_seq1.txt seq1_anchor.json
  python scripts/convert_inputs.py gt 1.csv seq1_gt.csv --frame-step 10 --only-even
  python scripts/convert_inputs.py prompt 1.csv seq2_prompt.json --dlc-frame 0 --frame-step 10
"""
from __future__ import annotations

import argparse
import csv as _csv
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from tap.formats import (  # noqa: E402
    convert_dlc_multianimal_csv,
    parse_legacy_anchor_spec,
    save_anchor_json,
    save_prompt_json,
    write_gt_csv,
)


def read_dlc_frame_points(csv_path: Path, dlc_frame: int):
    """Read one frame's {id: {kp0based: (x,y)}} from a DLC csv."""
    lines = Path(csv_path).read_text(encoding="utf-8-sig").splitlines()
    header = next(_csv.reader([lines[0]]))
    cols = []
    for j in range((len(header) - 1) // 2):
        m = re.match(r"^point(\d+)/(\d+)$", header[1 + 2 * j].strip())
        if m:
            cols.append((j, int(m.group(1)) - 1, int(m.group(2))))
    for rec in _csv.reader(lines[2:]):
        m = re.search(r"frame_(\d+)\.(?:png|jpg)", rec[0]) if rec else None
        if m and int(m.group(1)) == dlc_frame:
            pts = {}
            for j, kp, oid in cols:
                ix, iy = 1 + 2 * j, 2 + 2 * j
                if len(rec) <= iy:
                    continue
                x, y = rec[ix].strip(), rec[iy].strip()
                if x and y:
                    pts.setdefault(oid, {})[kp] = (float(x), float(y))
            return pts
    raise ValueError(f"annotated frame {dlc_frame} not found in {csv_path}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("anchor")
    a.add_argument("spec_file"); a.add_argument("out_json"); a.add_argument("--frame", type=int, default=0)

    g = sub.add_parser("gt")
    g.add_argument("csv"); g.add_argument("out_csv")
    g.add_argument("--frame-step", type=int, default=10)
    g.add_argument("--seg-offset", type=int, default=0)
    g.add_argument("--only-even", action="store_true")

    p = sub.add_parser("prompt")
    p.add_argument("csv"); p.add_argument("out_json")
    p.add_argument("--dlc-frame", type=int, required=True)
    p.add_argument("--frame-step", type=int, default=10)
    p.add_argument("--n-points-per-id", type=int, default=3)
    args = ap.parse_args()

    if args.cmd == "anchor":
        spec = Path(args.spec_file).read_text(encoding="utf-8").strip()
        pts = parse_legacy_anchor_spec(spec)
        save_anchor_json(Path(args.out_json), args.frame, pts)
        print(f"wrote {args.out_json}: {len(pts)} ids @ frame {args.frame}")

    elif args.cmd == "gt":
        if args.only_even:
            tmp = Path(args.out_csv).with_suffix(".tmp.csv")
            convert_dlc_multianimal_csv(Path(args.csv), tmp,
                                        frame_step=args.frame_step, seg_offset=args.seg_offset)
            rows = []
            with tmp.open() as f:
                for r in _csv.DictReader(f):
                    if (int(r["frame"]) // args.frame_step) % 2 == 0:
                        rows.append((int(r["frame"]), int(r["id"]), int(r["kp"]),
                                     float(r["x"]), float(r["y"])))
            write_gt_csv(Path(args.out_csv), rows)
            tmp.unlink()
            print(f"wrote {args.out_csv}: {len(rows)} rows (even annotated frames only)")
        else:
            n = convert_dlc_multianimal_csv(Path(args.csv), Path(args.out_csv),
                                            frame_step=args.frame_step, seg_offset=args.seg_offset)
            print(f"wrote {args.out_csv}: {n} rows")

    else:
        pts = read_dlc_frame_points(Path(args.csv), args.dlc_frame)
        id_points = {}
        for oid, kps in pts.items():
            id_points[oid] = np.asarray(
                [kps[k] for k in sorted(kps)[:args.n_points_per_id]], dtype=float)
        ann = args.dlc_frame * args.frame_step
        save_prompt_json(Path(args.out_json), ann, id_points)
        print(f"wrote {args.out_json}: ann_frame={ann}, ids={sorted(id_points)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
