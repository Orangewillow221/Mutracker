"""Stage: post-inference trajectory smoothing (topology_smooth_export integrated as-is).

Applies adaptive temporal smoothing (despike + adaptive Gaussian) to the predictions in ``match/<video>``,
with chained spatial (Laplacian) smoothing disabled by default; writes ``match/<video>_smooth``,
leaving the original predictions untouched byte for byte.

It runs automatically after inference (hooked into the infer branch like cycle), and can also be re-run
on its own with ``--stage smooth``, e.g. after correcting results.
"""
from __future__ import annotations

import shutil

from ..config import ProjectConfig, _as_bool
from ..postproc.run_match import smooth_match_dir
from ..util import log, parse_only


def run(cfg: ProjectConfig, only: str | None = None) -> None:
    root = cfg.match_dir()
    enable_spatial = _as_bool((cfg.raw.get("postprocess") or {}).get("spatial_smooth"))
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
                f"[{v.name}] Smooth output directory {out.name} has the same name as another video "
                "in this project and would overwrite it; rename one of the videos first")
        if out.exists():
            # Predictions may be rerun after a correction; clean out the old directory so no stale frames remain when the count shrinks
            shutil.rmtree(out)
        meta = smooth_match_dir(src, out, enable_spatial=enable_spatial)
        log("smooth", f"[{v.name}] ids={len(meta['ids'])} spikes={meta['spikes_replaced']} "
                      f"spatial={'on' if enable_spatial else 'off'} -> {out}")
