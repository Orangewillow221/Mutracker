"""Lightweight in-memory progress registry.

Some operations are synchronous HTTP requests (anchor selection, trajectory video
rendering, first-time parsing of training curves) and therefore cannot go through
the async Job queue, yet they can take minutes. Their state is registered here so
the frontend can poll /api/tasks/progress?key=... during the request to show a
progress bar.

Stored in memory only: lost on service restart; kept briefly after completion so
the frontend can finish up.
"""
from __future__ import annotations

import collections
import subprocess
import threading
import time
from typing import Any, Callable, Dict, Optional, Tuple

_LOCK = threading.Lock()
_TASKS: Dict[str, Dict[str, Any]] = {}
_KEEP_SECONDS = 60.0


def _pct(cur: float, total: float) -> float:
    if total <= 0:
        return 0.0
    return round(min(max(cur / total, 0.0), 1.0) * 100, 1)


def _prune_locked(now: float) -> None:
    for k in [k for k, t in _TASKS.items()
              if t.get("state") != "running" and now - float(t.get("updated_at") or 0) > _KEEP_SECONDS]:
        _TASKS.pop(k, None)


def start(key: str, label: str = "", total: int = 0, **extra: Any) -> None:
    now = time.time()
    with _LOCK:
        _TASKS[key] = {
            "key": key, "state": "running", "label": label,
            "cur": 0, "total": int(total), "pct": 0.0,
            "started_at": now, "updated_at": now, "error": None,
            **extra,
        }
        _prune_locked(now)


def update(key: str, cur: Optional[int] = None, total: Optional[int] = None,
           label: Optional[str] = None, **extra: Any) -> None:
    """Update only the given fields; pct is capped at 99% while running."""
    with _LOCK:
        t = _TASKS.get(key)
        if t is None:
            return
        if cur is not None:
            t["cur"] = int(cur)
        if total is not None:
            t["total"] = int(total)
        if label is not None:
            t["label"] = label
        if extra:
            t.update(extra)
        t["pct"] = min(_pct(t["cur"], t["total"]), 99.0)
        t["updated_at"] = time.time()


def finish(key: str, ok: bool = True, error: Optional[str] = None, **extra: Any) -> None:
    with _LOCK:
        t = _TASKS.get(key)
        if t is None:
            return
        t["state"] = "done" if ok else "failed"
        t["error"] = error
        if ok:
            if t["total"] > 0:
                t["cur"] = t["total"]
            t["pct"] = 100.0
        if extra:
            t.update(extra)
        t["updated_at"] = time.time()


def run_with_progress(
    cmd: list,
    key: str,
    *,
    env: Optional[Dict[str, str]] = None,
    timeout: float = 1800.0,
    parse: Optional[Callable[[str], Optional[Tuple[int, int, str]]]] = None,
    tail_lines: int = 60,
) -> Tuple[int, str]:
    """Run a subprocess and parse its output line by line into progress.

    stdout/stderr are read together to avoid the two pipes deadlocking each other;
    when parse(line) returns (cur, total, label), the progress registry is updated.
    Returns (rc, last few lines of output). Raises subprocess.TimeoutExpired on
    timeout (the process has already been killed).
    """
    proc = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, env=env, bufsize=1,
    )
    tail: collections.deque = collections.deque(maxlen=tail_lines)

    def _read() -> None:
        for ln in proc.stdout:
            ln = ln.rstrip("\n")
            if ln.strip():
                tail.append(ln)
            if parse is None:
                continue
            try:
                pr = parse(ln)
            except Exception:
                pr = None
            if pr:
                update(key, cur=pr[0], total=pr[1], label=pr[2])

    th = threading.Thread(target=_read, daemon=True)
    th.start()
    try:
        rc = proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
        raise
    finally:
        th.join(timeout=5)
    return rc, "\n".join(tail)


def snapshot(key: str) -> Optional[Dict[str, Any]]:
    now = time.time()
    with _LOCK:
        _prune_locked(now)
        t = _TASKS.get(key)
        if t is None:
            return None
        out = dict(t)
    out["elapsed"] = round(now - float(out["started_at"]), 1)
    return out
