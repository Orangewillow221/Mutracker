"""单帧"自动发现同类实例"的 GPU worker 管理。

Web 服务跑在 eloftr_web（无 torch），SAM3 只能跑在 eloftr_sam3 里，所以这里
用常驻子进程：启动一次加载 SAM3，之后每个请求只走一行 JSON，避免每次点击
都等几十秒的模型加载。
"""
from __future__ import annotations

import atexit
import json
import os
import select
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Dict, Optional

REPO = Path(__file__).resolve().parents[2]
WORKER = REPO / "inference" / "discover_instances.py"
LOG = Path(tempfile.gettempdir()) / "tap_discover_worker.log"
CKPT = os.environ.get("TAP_SAM3_CKPT", str(REPO / "checkpoints" / "sam3.pt"))

# Worker is killed after this many seconds without a request, to free GPU memory.
IDLE_TIMEOUT = 15 * 60
_SWEEP_INTERVAL = 60


class _Worker:
    def __init__(self, python: str, gpu: str):
        self.python = python
        self.gpu = gpu
        self.proc: Optional[subprocess.Popen] = None
        self.lock = threading.Lock()
        self.last_used = 0.0

    def _spawn(self) -> None:
        LOG.parent.mkdir(parents=True, exist_ok=True)
        self._log = open(LOG, "a", encoding="utf-8")
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = self.gpu
        self.proc = subprocess.Popen(
            [self.python, str(WORKER), "--serve", "--ckpt_path", CKPT, "--gpu_id", self.gpu],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self._log,
            text=True, bufsize=1, env=env,
        )
        # 等模型加载完（SAM3 会先打几行日志），避免请求排在建模型之前超时
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError("Auto-discovery worker failed to start, see " + str(LOG))
            if "SAM3 ready" in line:
                break
        self.last_used = time.time()

    def _alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def _kill(self) -> None:
        if self.proc is not None:
            try:
                self.proc.kill()
            except Exception:
                pass
            self.proc = None

    def _read_json(self, timeout: float) -> Dict[str, Any]:
        """读到第一个 JSON 行为止，跳过模型自身的日志行。"""
        import time
        end = time.time() + timeout
        while True:
            left = end - time.time()
            if left <= 0:
                raise TimeoutError(f"Auto-discovery timed out ({timeout:.0f}s)")
            r, _, _ = select.select([self.proc.stdout], [], [], left)
            if not r:
                raise TimeoutError(f"Auto-discovery timed out ({timeout:.0f}s)")
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError("Auto-discovery worker exited, see " + str(LOG))
            line = line.strip()
            if line.startswith("{"):
                return json.loads(line)

    def request(self, payload: Dict[str, Any], timeout: float = 240.0) -> Dict[str, Any]:
        with self.lock:
            if not self._alive():
                self._kill()
                self._spawn()
            self.last_used = time.time()
            try:
                self.proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
                self.proc.stdin.flush()
                res = self._read_json(timeout)
                self.last_used = time.time()
                return res
            except Exception:
                # 进程可能已崩：杀掉，下次请求重建（同一个请求不重试，避免卡双倍时间）
                self._kill()
                raise


_WORKERS: Dict[str, _Worker] = {}
_REG: Dict[str, None] = {}
_REG_LOCK = threading.Lock()
_SWEEPER_STARTED = False
_SWEEPER_LOCK = threading.Lock()


def _sweep_loop() -> None:
    while True:
        time.sleep(_SWEEP_INTERVAL)
        now = time.time()
        with _REG_LOCK:
            workers = list(_WORKERS.values())
        for w in workers:
            with w.lock:
                if w._alive() and now - w.last_used > IDLE_TIMEOUT:
                    w._kill()


def _ensure_sweeper() -> None:
    global _SWEEPER_STARTED
    with _SWEEPER_LOCK:
        if not _SWEEPER_STARTED:
            threading.Thread(
                target=_sweep_loop, name="tap-discover-sweeper", daemon=True
            ).start()
            _SWEEPER_STARTED = True


def get_worker(python: str, gpu: str) -> _Worker:
    _ensure_sweeper()
    key = f"{python}|{gpu}"
    with _REG_LOCK:
        w = _WORKERS.get(key)
        if w is None:
            w = _Worker(python, gpu)
            _WORKERS[key] = w
    return w


@atexit.register
def _shutdown() -> None:
    for w in list(_WORKERS.values()):
        w._kill()
