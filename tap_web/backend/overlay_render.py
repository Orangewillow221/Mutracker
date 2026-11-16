"""分割 mask 叠加渲染（进程内实现）。

cv2 装在 eloftr_web 环境里（与流水线 eloftr_sam3 的 cv2 4.12 对齐），
Web 服务直接在本进程完成渲染，省掉每次请求起子进程 + `import cv2`
的约 0.3s 固定开销。

坐标约定：输出图默认与原帧同分辨率（max_width=0）。标注/修正视图按
`img.naturalWidth` 换算点击坐标，**绝不能**给它们传 max_width；缩略图
只允许用于只读预览。
"""
from __future__ import annotations

import cv2
import numpy as np

# BGR 调色板，与前端 ID_COLORS 一一对应（标注点与 mask 同色）
PALETTE = [
    (68, 68, 239), (246, 130, 59), (94, 197, 34), (8, 179, 234),
    (247, 85, 168), (22, 115, 249), (166, 184, 20), (153, 72, 236),
    (241, 102, 99), (22, 204, 132),
]


def render_overlay(frame_path: str, mask_paths: list[str], ids: list[str],
                   alpha: float, max_width: int = 0,
                   video: str = "", filename: str = "") -> bytes:
    """把一帧的所有 ID mask 叠加到原图上，返回 PNG 字节。

    max_width > 0 时先把原图与 mask 缩到该宽度（只读预览用）。
    """
    img = cv2.imread(frame_path)
    if img is None:
        raise RuntimeError(f"Failed to read frame: {frame_path}")

    # 先把原图缩到目标宽度，mask 随后跟着缩；轮廓与文字都按目标分辨率绘制
    if max_width and img.shape[1] > max_width:
        nh = max(1, int(round(img.shape[0] * max_width / img.shape[1])))
        img = cv2.resize(img, (max_width, nh), interpolation=cv2.INTER_AREA)

    # 先把所有 mask 画到同一条彩色层上，再只对 mask 像素做叠混：
    # 背景保持原图不做任何变暗，alpha 只控制 mask 的不透明度。
    # （早先逐个 addWeighted 回同一张图会把背景亮度乘以 (1-alpha)^ID数，整帧发黑）
    colored = np.zeros_like(img)
    union = np.zeros(img.shape[:2], dtype=np.uint8)
    for i, mp in enumerate(mask_paths):
        # 按真实 ID 取色（与前端 idColor(id)=(id-1)%N 一致），避免某 ID 缺失时颜色整体错位
        try:
            cidx = (int(ids[i]) - 1) % len(PALETTE)
        except (ValueError, IndexError):
            cidx = i % len(PALETTE)
        m = cv2.imread(mp, cv2.IMREAD_GRAYSCALE)
        if m is None:
            continue
        if max_width and m.shape[1] != img.shape[1]:
            m = cv2.resize(m, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_AREA)
        if m.shape[:2] != img.shape[:2]:
            m = cv2.resize(m, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
        _, bm = cv2.threshold(m, 127, 255, cv2.THRESH_BINARY)
        if not bm.any():
            continue
        colored[bm > 0] = PALETTE[cidx]
        union = cv2.bitwise_or(union, bm)

    overlay = img.copy()
    if union.any():
        sel = union > 0
        overlay[sel] = cv2.addWeighted(img, 1 - alpha, colored, alpha, 0)[sel]

    cnts, _ = cv2.findContours(union, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, cnts, -1, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(overlay, f"{video}  {filename}  n={len(mask_paths)}",
                (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.putText(overlay, ' '.join(ids), (8, 42),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)

    # 缩略图用稍高的 PNG 压缩级别（传输量降 ~40%）；原尺寸路径保持默认参数，
    # 输出与既有实现逐字节一致。
    if max_width:
        ok, buf = cv2.imencode('.png', overlay, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    else:
        ok, buf = cv2.imencode('.png', overlay)
    if not ok:
        raise RuntimeError("PNG encoding failed")
    return buf.tobytes()
