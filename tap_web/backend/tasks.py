"""轻量内存进度登记。

有些操作是同步 HTTP 请求（选锚、渲染轨迹视频、首次解析训练曲线），
走不了 Job 队列那套异步任务，但耗时可达分钟级。这里登记它们的状态，
前端在请求期间轮询 /api/tasks/progress?key=... 显示进度条。

只存在内存：服务重启即丢失；结束后保留一小段时间供前端收尾。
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
    """只更新传入的字段；running 期间 pct 最多 99%。"""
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
    """运行子进程并把输出逐行解析成进度。

    stdout/stderr 合并读取，避免两路管道互相卡死；parse(line) 返回
    (cur, total, label) 时更新进度登记。返回 (rc, 末尾若干行输出)。
    超时抛 subprocess.TimeoutExpired（进程已被 kill）。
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
