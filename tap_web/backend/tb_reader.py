"""Subprocess helper: read tensorboard events files and export scalar metrics as JSON.

The web service's own python does not have tensorboard installed, but the
mutracker training environment does. This script is invoked by the web backend
via subprocess (running under pipeline_python), and the JSON on stdout is
returned to the frontend.

Usage:
    python tb_reader.py <log_dir> [max_age_seconds] [out_json]
Output (stdout, or a file when out_json is given):
    {"runs": [{"run": "version_0", "scalars": {"train/loss": [{"step":0,"value":1.2}], ...}}], "error": null}
Progress: prints one line to stderr before and after parsing each run: "[tb] parsing <run> <done>/<total>".

Caching notes:
A .tap_curves_cache.json file is written under each version directory. events
files are often hundreds of MB (val visualization images are written into events
as DT_STRING tensors), and a full parse takes ~100s; without caching every visit
to the "curves" page would re-parse and easily hit request timeouts, leaving the
curves blank.
- events file size+mtime unchanged -> return the cache directly (milliseconds)
- file still growing (training in progress) -> return the old cache if less than
  max_age seconds have passed since the last parse, to avoid frequent re-parsing
"""
from __future__ import annotations

import json
import random
import struct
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
    """Read scalar summaries from the newest events file in run_dir.

    A raw TFRecord scan instead of EventAccumulator: training writes validation
    images into the same events file (thousands of multi-MB image records), and
    EventAccumulator decodes every one of those tensors before discarding them,
    which takes tens of minutes on a multi-GB file. Only the scalar values are
    touched here, so the same file is scanned in a few seconds.
    """
    from tensorboard.compat.proto import event_pb2

    ev = _event_file(run_dir)
    if ev is None:
        return {}
    max_points = 1000
    out: dict = {}
    seen: dict = {}
    with open(ev, "rb", buffering=16 * 1024 * 1024) as f:
        while True:
            hdr = f.read(12)
            if len(hdr) < 12:
                break
            length = struct.unpack("<Q", hdr[:8])[0]
            rec = f.read(length + 4)
            if len(rec) < length + 4:
                break
            event = event_pb2.Event()
            event.ParseFromString(rec[:-4])
            step = int(event.step)
            wall_time = float(event.wall_time)
            for value in event.summary.value:
                if value.WhichOneof("value") != "simple_value":
                    continue
                tag = value.tag
                series = out.setdefault(tag, [])
                idx = seen.get(tag, 0)
                seen[tag] = idx + 1
                point = {"step": step, "value": float(value.simple_value), "wall_time": wall_time}
                if len(series) < max_points:
                    series.append(point)
                else:
                    j = random.randrange(idx + 1)
                    if j < max_points:
                        series[j] = point
    return out


def read_run_cached(run_dir: Path, max_age: float) -> tuple[dict, str]:
    """Return (scalars, status). status: cache | stale | parsed | empty"""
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
            # File is still being written (training): serve old data first to avoid
            # re-parsing for 100s on every refresh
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
        """Write to a file when out is given (the web side reads JSON from it), otherwise print to stdout."""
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
    # Minimum interval (seconds) to force a re-parse while the file keeps growing
    # during training; 0 = re-parse every time
    max_age = float(sys.argv[2]) if len(sys.argv) > 2 else 300.0

    runs = []
    # Traverse version_* in ascending mtime so the frontend display order is stable
    version_dirs = sorted(
        [p for p in log_dir.iterdir() if p.is_dir() and p.name.startswith("version_")],
        key=lambda p: p.stat().st_mtime,
    )
    todo = [vd for vd in version_dirs if _event_file(vd) is not None]
    for i, vd in enumerate(todo):
        # The first parse of a large events file can take ~100s, so report progress
        # per run to the web frontend
        print(f"[tb] parsing {vd.name} {i}/{len(todo)}", file=sys.stderr, flush=True)
        try:
            scalars, status = read_run_cached(vd, max_age)
        except Exception as e:
            runs.append({"run": vd.name, "scalars": {}, "error": repr(e)})
            continue
        runs.append({"run": vd.name, "scalars": scalars, "status": status})
        print(f"[tb] parsing {vd.name} {i + 1}/{len(todo)}", file=sys.stderr, flush=True)

    emit({"runs": runs, "error": None})
    return 0


if __name__ == "__main__":
    sys.exit(main())
