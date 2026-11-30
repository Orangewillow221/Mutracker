"""子进程辅助：读取 tensorboard events 文件，把 scalar 指标导出为 JSON。

Web 服务自身的 python 没装 tensorboard，但跑训练用的 eloftr_sam3 环境有。
这个脚本由 web 后端通过 subprocess 调用（用 pipeline_python 执行），
从 stdout 拿到 JSON 后返回给前端。

用法:
    python tb_reader.py <log_dir> [max_age_seconds] [out_json]
输出（stdout，或给了 out_json 时写文件）:
    {"runs": [{"run": "version_0", "scalars": {"train/loss": [{"step":0,"value":1.2}], ...}}], "error": null}
进度: 每个 run 解析前后向 stderr 打一行 "[tb] 解析 <run> <done>/<total>"。

缓存说明：
每个 version 目录下写 .tap_curves_cache.json。events 文件动辄数百 MB
（val 可视化图会以 DT_STRING tensor 形式写进 events），完整解析要 100s 级，
不缓存的话每次打开"曲线"页都要重跑，且容易撞上接口超时导致曲线空白。
- events 文件 size+mtime 未变 → 直接返回缓存（毫秒级）
- 文件在增长（训练中）→ 距上次解析不足 max_age 秒时先返回旧缓存，避免频繁重解析
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

CACHE_NAME = ".tap_curves_cache.json"


def cache_path(run_dir: Path) -> Path:
    return run_dir / CACHE_NAME


def _event_file(run_dir: Path) -> Path | None:
    evs = sorted(run_dir.glob("events.out.tfevents*"))
    return evs[-1] if evs else None


def read_run(run_dir: Path) -> dict:
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    ea = EventAccumulator(
        str(run_dir),
        # scalars 上限 1000：reservoir 采样，保证大训练日志（>1GB）也能在数秒内返回。
        # 前端画图 1000 点足够平滑；如需全量可自行解析 tfevents。
        size_guidance={"scalars": 1000},
    )
    ea.Reload()
    out = {}
    for tag in ea.Tags().get("scalars", []):
        try:
            events = ea.Scalars(tag)
        except Exception:
            continue
        out[tag] = [
            {"step": int(e.step), "value": float(e.value), "wall_time": float(e.wall_time)}
            for e in events
        ]
    return out


def read_run_cached(run_dir: Path, max_age: float) -> tuple[dict, str]:
    """返回 (scalars, status)。status: cache | stale | parsed | empty"""
    ev = _event_file(run_dir)
    if ev is None:
        return {}, "empty"
    try:
        st = ev.stat()
    except OSError:
        return {}, "empty"
    size, mtime = int(st.st_size), float(st.st_mtime)

    cached = None
    cp = cache_path(run_dir)
    if cp.is_file():
        try:
            cached = json.loads(cp.read_text())
        except Exception:
            cached = None
    if isinstance(cached, dict) and isinstance(cached.get("scalars"), dict):
        if cached.get("src_size") == size and cached.get("src_mtime") == mtime:
            return cached["scalars"], "cache"
        if max_age > 0 and (time.time() - float(cached.get("parsed_at") or 0)) < max_age:
            # 文件还在写（训练中）：先给旧数据，避免每次刷新都重解析 100s
            return cached["scalars"], "stale"

    scalars = read_run(run_dir)
    try:
        cp.write_text(json.dumps({
            "src_size": size, "src_mtime": mtime,
            "parsed_at": time.time(), "scalars": scalars,
        }))
    except Exception:
        pass
    return scalars, "parsed"


def main() -> int:
    out_path = Path(sys.argv[3]) if len(sys.argv) > 3 else None

    def emit(payload: dict) -> None:
        """有 out 参数时写文件（Web 端据此读 JSON），否则打到 stdout。"""
        text = json.dumps(payload)
        if out_path is not None:
            try:
                out_path.write_text(text, encoding="utf-8")
                return
            except OSError:
                pass
        print(text)

    if len(sys.argv) < 2:
        emit({"runs": [], "error": "missing log_dir"})
        return 1
    log_dir = Path(sys.argv[1])
    if not log_dir.is_dir():
        emit({"runs": [], "error": f"log_dir not found: {log_dir}"})
        return 0
    # 训练中文件持续增长，强制重解析的间隔（秒）；0 = 每次都重解析
    max_age = float(sys.argv[2]) if len(sys.argv) > 2 else 300.0

    runs = []
    # 按 mtime 升序遍历 version_*，让前端展示顺序稳定
    version_dirs = sorted(
        [p for p in log_dir.iterdir() if p.is_dir() and p.name.startswith("version_")],
        key=lambda p: p.stat().st_mtime,
    )
    todo = [vd for vd in version_dirs if _event_file(vd) is not None]
    for i, vd in enumerate(todo):
        # 首次解析大 events 文件可达 100s 级，逐 run 报进度给 Web 前端
        print(f"[tb] 解析 {vd.name} {i}/{len(todo)}", file=sys.stderr, flush=True)
        try:
            scalars, status = read_run_cached(vd, max_age)
        except Exception as e:
            runs.append({"run": vd.name, "scalars": {}, "error": repr(e)})
            continue
        runs.append({"run": vd.name, "scalars": scalars, "status": status})
        print(f"[tb] 解析 {vd.name} {i + 1}/{len(todo)}", file=sys.stderr, flush=True)

    emit({"runs": runs, "error": None})
    return 0


if __name__ == "__main__":
    sys.exit(main())
