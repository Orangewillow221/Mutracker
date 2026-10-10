#!/usr/bin/env python3
"""为中间帧播种标注 prompt 点（每 ID 3 个正点）。

两种模式：

A. 交互式（本机有显示器 / X 转发 / VNC）：
   python midseed_annotate_points.py \
     --frame /path/to/frames/000400.png --frame-idx 400 \
     --out /path/to/seed_points_seq1_f400.json
   鼠标左键加点；每 ID 采满 3 点自动切下一个 ID。
   按键： u=撤销上一点  n=下一ID  p=上一ID  r=清空当前ID
          s=保存并退出  q=不保存退出

B. 无显示器（服务器）—— 生成带坐标网格的 JPG，看图读数后手写 JSON：
   python midseed_annotate_points.py \
     --frame /path/to/frames/000400.png --frame-idx 400 \
     --out /path/to/seed_points_seq1_f400.json --grid-only
   然后用 --validate 校验手写 JSON：
   python midseed_annotate_points.py --frame ... --frame-idx 400 \
     --out seed_points.json --validate

JSON 格式（sam3_track_fused_v3_midseed.py 直接消费）：
  {"ann_frame_idx": 400,
   "id_points": {"1": [[x,y],...3个], ..., "6": [...]}}
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

ID_COLORS_BGR = {
    1: (0, 0, 255), 2: (0, 200, 0), 3: (255, 0, 0),
    4: (0, 255, 255), 5: (255, 0, 255), 6: (255, 160, 0),
}
N_PER_ID = 3


def draw_grid(img: np.ndarray, step: int = 50) -> np.ndarray:
    vis = img.copy()
    h, w = vis.shape[:2]
    for x in range(0, w, step):
        cv2.line(vis, (x, 0), (x, h), (0, 255, 255), 1)
        cv2.putText(vis, str(x), (x + 2, 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 200, 255), 1)
    for y in range(0, h, step):
        cv2.line(vis, (0, y), (w, y), (0, 255, 255), 1)
        cv2.putText(vis, str(y), (2, y + 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 200, 255), 1)
    return vis


def validate(out_json: Path, frame_idx: int, ids: list[int], h: int, w: int):
    data = json.loads(out_json.read_text())
    assert int(data["ann_frame_idx"]) == frame_idx, "ann_frame_idx mismatch"
    pts = data["id_points"]
    for oid in ids:
        key = str(oid)
        assert key in pts, f"missing ID{oid}"
        arr = np.asarray(pts[key], dtype=float)
        assert arr.shape == (N_PER_ID, 2), f"ID{oid} needs {N_PER_ID} (x,y) points"
        assert bool((arr[:, 0] >= 0).all()) and bool((arr[:, 0] < w).all()), f"ID{oid} x out of range"
        assert bool((arr[:, 1] >= 0).all()) and bool((arr[:, 1] < h).all()), f"ID{oid} y out of range"
    print(f"[validate] OK: {out_json} ({len(ids)} IDs x {N_PER_ID} pts "
          f"@ frame {frame_idx})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frame", required=True, help="帧图路径")
    ap.add_argument("--frame-idx", type=int, required=True)
    ap.add_argument("--frames-dir", default=None,
                    help="可选：帧目录；给了则 --frame 可省略，自动拼 %06d.png")
    ap.add_argument("--out", required=True, help="输出/待校验 points.json")
    ap.add_argument("--ids", default="1,2,3,4,5,6")
    ap.add_argument("--grid-only", action="store_true",
                    help="无显示器模式：输出带网格 JPG 供读数")
    ap.add_argument("--grid-step", type=int, default=50)
    ap.add_argument("--validate", action="store_true",
                    help="校验 --out 指向的手写 JSON")
    ap.add_argument("--resume", action="store_true",
                    help="若 --out 已存在则载入继续标注")
    args = ap.parse_args()

    ids = [int(x) for x in args.ids.split(",")]
    if args.frames_dir:
        frame_path = Path(args.frames_dir) / f"{args.frame_idx:06d}.png"
    else:
        frame_path = Path(args.frame)
    img = cv2.imread(str(frame_path))
    if img is None:
        raise SystemExit(f"cannot read frame: {frame_path}")
    h, w = img.shape[:2]
    out_json = Path(args.out)

    if args.validate:
        validate(out_json, args.frame_idx, ids, h, w)
        return

    if args.grid_only:
        vis = draw_grid(img, args.grid_step)
        grid_path = out_json.with_name(
            out_json.stem + f"_grid_f{args.frame_idx:06d}.jpg")
        cv2.imwrite(str(grid_path), vis, [cv2.IMWRITE_JPEG_QUALITY, 92])
        print(f"wrote {grid_path}")
        print(f"读图上的像素坐标，在每条虫身上各取 {N_PER_ID} 个点，"
              f"手写 {out_json}，再用 --validate 校验。")
        print("模板：")
        tpl = {"ann_frame_idx": args.frame_idx,
               "id_points": {str(i): [[0, 0]] * N_PER_ID for i in ids}}
        print(json.dumps(tpl, indent=2))
        return

    pts = {i: [] for i in ids}
    if args.resume and out_json.exists():
        data = json.loads(out_json.read_text())
        for k, v in data.get("id_points", {}).items():
            if int(k) in pts:
                pts[int(k)] = [list(map(float, p)) for p in v]
        print(f"resumed from {out_json}")

    cur = ids[0]
    for i in ids:
        if len(pts[i]) < N_PER_ID:
            cur = i
            break

    def redraw():
        vis = img.copy()
        for oid in ids:
            col = ID_COLORS_BGR[oid]
            for k, (x, y) in enumerate(pts[oid]):
                cv2.circle(vis, (int(x), int(y)), 5, col, -1)
                cv2.putText(vis, f"{oid}.{k+1}", (int(x) + 6, int(y) - 6),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 2)
        c = ID_COLORS_BGR[cur]
        cv2.rectangle(vis, (0, 0), (w, 34), (0, 0, 0), -1)
        cv2.putText(
            vis,
            f"ID{cur} ({len(pts[cur])}/{N_PER_ID})  click=add u=undo "
            f"n/p=switch r=reset s=save q=quit",
            (6, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.55, c, 2)
        return vis

    def on_mouse(event, x, y, flags, param):
        nonlocal cur
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        if len(pts[cur]) >= N_PER_ID:
            return
        pts[cur].append([float(x), float(y)])
        if len(pts[cur]) == N_PER_ID:
            rest = [i for i in ids if i > cur and len(pts[i]) < N_PER_ID]
            if rest:
                cur = rest[0]

    win = f"mid-seed annotate f{args.frame_idx}"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(win, on_mouse)
    while True:
        cv2.imshow(win, redraw())
        key = cv2.waitKey(20) & 0xFF
        if key in (ord("q"), 27):
            print("quit without saving")
            break
        if key == ord("u"):
            if pts[cur]:
                pts[cur].pop()
        elif key == ord("r"):
            pts[cur] = []
        elif key == ord("n"):
            cur = ids[(ids.index(cur) + 1) % len(ids)]
        elif key == ord("p"):
            cur = ids[(ids.index(cur) - 1) % len(ids)]
        elif key in (ord("s"), ord("S"), 13):
            if any(len(pts[i]) != N_PER_ID for i in ids):
                miss = [i for i in ids if len(pts[i]) != N_PER_ID]
                print(f"not saved: IDs {miss} still need points")
                continue
            data = {"ann_frame_idx": args.frame_idx,
                    "id_points": {str(i): pts[i] for i in ids}}
            out_json.parent.mkdir(parents=True, exist_ok=True)
            out_json.write_text(json.dumps(data, indent=2))
            print(f"saved {out_json}")
            break
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
