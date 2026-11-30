"""Stage: 推理后的轨迹平滑（topology_smooth_export 原样接入）。

对 ``match/<video>`` 里的预测做「空间图平滑（按点序链式）+ 自适应时间平滑」，
写出一份 ``match/<video>_smooth``；原始预测一个字节都不改。

推理结束后会自动执行（与 cycle 一样挂在 infer 分支里），也可单独
``--stage smooth`` 重跑，例如在结果修正之后。
"""
from __future__ import annotations

import shutil

from ..config import ProjectConfig
from ..postproc.run_match import smooth_match_dir
from ..util import log, parse_only


def run(cfg: ProjectConfig, only: str | None = None) -> None:
    root = cfg.match_dir()
    only_names = parse_only(only)
    all_names = {v.name for v in cfg.videos}
    for v in cfg.videos:
        if only_names and v.name not in only_names:
            continue
        src = root / v.name
        if not src.is_dir() or not any(src.glob("id_*/frameB_*_pred.txt")):
            log("smooth", f"[{v.name}] no predictions found, skipping (run infer first)")
            continue
        out = root / f"{v.name}_smooth"
        if v.name + "_smooth" in all_names:
            raise RuntimeError(
                f"[{v.name}] 平滑输出目录 {out.name} 与项目里的另一个视频同名，"
                "会互相覆盖；请先重命名其中一个视频")
        if out.exists():
            # 预测可能被修正后重跑，旧文件数量变少时要清干净，避免残留帧
            shutil.rmtree(out)
        meta = smooth_match_dir(src, out)
        log("smooth", f"[{v.name}] ids={len(meta['ids'])} spikes={meta['spikes_replaced']} -> {out}")
