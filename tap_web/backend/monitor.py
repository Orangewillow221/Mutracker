"""In-memory monitoring for the web service.

Periodically logs the web process, its descendant processes (GPU jobs / ffmpeg)
and whole-machine memory, to help diagnose problems after an OOM or a hang.
Re-renders and slow requests get their own line so they can be attributed to a
specific endpoint.

The log defaults to <repo>/tap_web/logs/web_memory.log and can be overridden
with the TAP_WEB_MEMLOG environment variable.

It can also run standalone to monitor an already-running old process (no need to
restart the web service):
    python -m tap_web.backend.monitor --pid 518871
Once the monitored process exits (e.g. a restart), the standalone monitor writes
one final line and exits.
"""
from __future__ import annotations

import os
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

_LOCK = threading.Lock()
_STARTED = False
_LOG_PATH: Optional[Path] = None
_MAX_BYTES = 20 * 1024 * 1024
_INTERVAL = 10.0

# Log WARN when web process RSS exceeds 4 GiB, children total exceeds 32 GiB,
# or machine available memory drops below 8 GiB
_WARN_WEB_KB = 4 * 1024 * 1024
_WARN_CHILD_KB = 32 * 1024 * 1024
_WARN_AVAIL_KB = 8 * 1024 * 1024


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def default_log_path() -> Path:
    env = os.environ.get("TAP_WEB_MEMLOG")
    if env:
        return Path(env)
    return _repo_root() / "tap_web" / "logs" / "web_memory.log"


def _read_status(pid: int) -> Tuple[int, int, str]:
    """Return (VmRSS, VmHWM, Name) in KB; returns (0, 0, "") if the process does not exist."""
    rss = hwm = 0
    name = ""
    try:
        with open(f"/proc/{pid}/status", encoding="utf-8", errors="replace") as f:
            for line in f:
                if line.startswith("Name:"):
                    name = line.split(":", 1)[1].strip()[:20]
                elif line.startswith("VmRSS:"):
                    rss = int(line.split()[1])
                elif line.startswith("VmHWM:"):
                    hwm = int(line.split()[1])
    except (OSError, ValueError, IndexError):
        return 0, 0, ""
    return rss, hwm, name


def _ppid_map() -> Dict[int, int]:
    """pid -> ppid, used to find all descendants of the web process (jobs fork the real process through job_runner)."""
    out: Dict[int, int] = {}
    try:
        entries = os.scandir("/proc")
    except OSError:
        return out
    with entries:
        for e in entries:
            if not e.name.isdigit():
                continue
            pid = int(e.name)
            try:
                with open(f"/proc/{pid}/stat", encoding="utf-8", errors="replace") as f:
                    s = f.read()
                rest = s[s.rfind(")") + 1:].split()
                out[pid] = int(rest[1])
            except (OSError, ValueError, IndexError):
                continue
    return out


def _descendants(root: int, pp: Dict[int, int]) -> List[int]:
    kids: Dict[int, List[int]] = {}
    for pid, ppid in pp.items():
        kids.setdefault(ppid, []).append(pid)
    out: List[int] = []
    stack = [root]
    while stack:
        for k in kids.get(stack.pop(), ()):
            out.append(k)
            stack.append(k)
    return out


def _meminfo() -> Dict[str, int]:
    d: Dict[str, int] = {}
    try:
        with open("/proc/meminfo", encoding="utf-8", errors="replace") as f:
            for line in f:
                k, _, v = line.partition(":")
                if k in ("MemTotal", "MemAvailable", "SwapTotal", "SwapFree"):
                    d[k] = int(v.split()[0])
    except (OSError, ValueError, IndexError):
        pass
    return d


def _g(kb: float) -> str:
    return f"{kb / 1024 / 1024:.2f}G"


def _top_procs(pp: Dict[int, int], n: int = 3) -> str:
    """The few processes with the largest current RSS (>0.5 GiB), showing at a glance who is eating memory."""
    rows: List[Tuple[int, str, int]] = []
    for pid in pp:
        rss, _, name = _read_status(pid)
        if rss > 512 * 1024:
            rows.append((rss, name or "?", pid))
    rows.sort(reverse=True)
    return ",".join(f"{name}:{_g(rss)}" for rss, name, _ in rows[:n]) or "-"


def snapshot(root_pid: Optional[int] = None) -> str:
    """One-line full snapshot: web process, descendants total, machine memory, top processes."""
    pid = root_pid or os.getpid()
    rss, hwm, _ = _read_status(pid)
    pp = _ppid_map()
    kids = _descendants(pid, pp)
    c_rss = c_hwm = 0
    for k in kids:
        r, h, _ = _read_status(k)
        c_rss += r
        c_hwm += h
    mi = _meminfo()
    total = mi.get("MemTotal", 0)
    avail = mi.get("MemAvailable", 0)
    swt = mi.get("SwapTotal", 0)
    swf = mi.get("SwapFree", 0)
    line = (f"web pid={pid} rss={_g(rss)} hwm={_g(hwm)} | "
            f"children n={len(kids)} rss={_g(c_rss)} hwm={_g(c_hwm)} | "
            f"sys avail={_g(avail)}/{_g(total)} swap={_g(swf)}/{_g(swt)} | "
            f"top={_top_procs(pp)}")
    if rss > _WARN_WEB_KB or c_rss > _WARN_CHILD_KB or (total and avail < _WARN_AVAIL_KB):
        line = "[WARN] " + line
    return line


def _write(line: str) -> None:
    path = _LOG_PATH or default_log_path()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with _LOCK:
            try:
                if path.stat().st_size > _MAX_BYTES:
                    path.replace(path.with_name(path.name + ".1"))
            except OSError:
                pass
            ts = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S%z")
            with open(path, "a", encoding="utf-8") as f:
                f.write(f"{ts} | {line}\n")
    except OSError:
        pass


def self_rss_kb() -> int:
    return _read_status(os.getpid())[0]


def log_request(method: str, path: str, status: int, seconds: float,
                rss_before_kb: Optional[int] = None, root_pid: Optional[int] = None) -> None:
    """Log the duration and memory change of a heavy request (called from the app.py middleware)."""
    pid = root_pid or os.getpid()
    rss_now, hwm, _ = _read_status(pid)
    if rss_before_kb:
        delta = rss_now - rss_before_kb
        mem = (f"rss {_g(rss_before_kb)}->{_g(rss_now)} "
               f"({delta / 1024 / 1024:+.2f}G) hwm={_g(hwm)}")
    else:
        mem = f"rss={_g(rss_now)} hwm={_g(hwm)}"
    _write(f"[req] {method} {path} {seconds:.2f}s status={status} {mem}")


def _loop(pid: int, interval: float, stop_when_gone: bool) -> None:
    while True:
        if stop_when_gone and not Path(f"/proc/{pid}").exists():
            _write(f"pid={pid} exited; monitor stop")
            return
        _write(snapshot(pid))
        time.sleep(interval)


def start(interval: float = _INTERVAL, log_path: Optional[Path] = None) -> Optional[Path]:
    """Called when the web service starts: spawn a daemon thread that logs periodically. Repeated calls have no side effects."""
    global _STARTED, _LOG_PATH, _INTERVAL
    if _STARTED:
        return _LOG_PATH
    _LOG_PATH = Path(log_path) if log_path else default_log_path()
    _INTERVAL = interval
    _STARTED = True
    pid = os.getpid()
    _write(f"=== monitor start pid={pid} interval={interval:g}s ===")
    threading.Thread(target=_loop, args=(pid, interval, False),
                     daemon=True, name="mem-monitor").start()
    return _LOG_PATH


def _find_tap_web_pid() -> int:
    try:
        entries = os.scandir("/proc")
    except OSError:
        return 0
    me = os.getpid()
    with entries:
        for e in entries:
            if not e.name.isdigit() or int(e.name) == me:
                continue
            try:
                with open(f"/proc/{e.name}/cmdline", "rb") as f:
                    parts = f.read().split(b"\x00")
            except OSError:
                continue
            if any(p == b"tap_web" for p in parts) and any(b"python" in p for p in parts):
                return int(e.name)
    return 0


def _main(argv: Optional[List[str]] = None) -> int:
    import argparse

    global _LOG_PATH
    ap = argparse.ArgumentParser(description="Log memory usage of a running process tree")
    ap.add_argument("--pid", type=int, default=0,
                    help="root pid to watch (default: auto-detect `python -m tap_web`)")
    ap.add_argument("--out", default=None,
                    help="log file (default: web_memory_external.log next to web_memory.log)")
    ap.add_argument("--interval", type=float, default=10.0, help="seconds between samples (default 10)")
    a = ap.parse_args(argv)
    pid = a.pid or _find_tap_web_pid()
    if not pid:
        print("no running tap_web process found; pass --pid", file=sys.stderr)
        return 2
    _LOG_PATH = Path(a.out) if a.out else default_log_path().with_name("web_memory_external.log")
    _write(f"=== external monitor start watching pid={pid} interval={a.interval:g}s ===")
    print(f"monitoring pid={pid} -> {_LOG_PATH}", flush=True)
    try:
        _loop(pid, a.interval, True)
    except KeyboardInterrupt:
        return 0
    return 0


if __name__ == "__main__":
    sys.exit(_main())
