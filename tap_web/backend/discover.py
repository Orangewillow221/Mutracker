"""GPU worker management for single-frame "automatic discovery of similar instances".

The web service runs in eloftr_web (without torch), and SAM3 can only run in
eloftr_sam3, so a long-lived subprocess is used here: SAM3 is loaded once at
startup, and each request only exchanges one line of JSON, avoiding tens of
seconds of model loading on every click.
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
# The weight path is no longer a module-level global constant: the caller (pipeline
# router) resolves it from the current project settings and passes it to
# get_worker, ensuring each project uses its own configured sam3 weights.

# Worker is killed after this many seconds without a request, to free GPU memory.
IDLE_TIMEOUT = 15 * 60
_SWEEP_INTERVAL = 60


def _tail_log(n: int = 12) -> str:
    """Read the last n lines of the worker log file (for context when it crashes)."""
    try:
        if not LOG.is_file():
            return ""
        lines = LOG.read_text(encoding="utf-8", errors="replace").splitlines()
        return "\n".join(lines[-n:])
    except Exception:
        return ""


def _preflight(python: str, gpu: str, ckpt_path: str) -> Optional[str]:
    """Sanity check before starting the worker; returns an error description on failure (None = all good)."""
    if not Path(WORKER).is_file():
        return f"Worker script not found: {WORKER} (the repository may be incomplete)"
    p = Path(ckpt_path)
    if not p.is_file():
        return (f"SAM3 checkpoint not found: {p}\n"
                f"  Download: hf download facebook/sam3 sam3.pt --local-dir checkpoints\n"
                f"  Or set the correct path in the project settings ('Segment: SAM3 weights')")
    if not Path(python).is_file():
        return f"Interpreter not found: {python} (from pipeline_python() detection)"
    # Only check that torch can be imported (do not import sam3; sam3 needs CUDA
    # initialization, which is too slow)
    try:
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = gpu
        r = subprocess.run(
            [python, "-c", "import torch, sam3; print('ok')"],
            capture_output=True, text=True, timeout=30, env=env,
        )
        if r.returncode != 0:
            last = (r.stderr or r.stdout or "").strip()
            return (f"Interpreter {python} cannot import torch+sam3\n"
                    f"  stderr/tail: {last[-400:]}\n"
                    f"  Make sure the eloftr_sam3 conda env is installed: conda env create -f environments/eloftr_sam3.yml")
    except subprocess.TimeoutExpired:
        return "torch+sam3 import timed out (30s); CUDA initialization may be stuck"
    except Exception as e:
        return f"Interpreter preflight error: {e}"
    return None


class _Worker:
    def __init__(self, python: str, gpu: str, ckpt_path: str):
        self.python = python
        self.gpu = gpu
        self.ckpt_path = ckpt_path
        self.proc: Optional[subprocess.Popen] = None
        self.lock = threading.Lock()
        self.last_used = 0.0

    def _spawn(self, on_progress=None) -> None:
        # Run a sanity check first so a crashed worker does not just produce a vague "failed to start"
        pre = _preflight(self.python, self.gpu, self.ckpt_path)
        if pre:
            raise RuntimeError("Auto-discovery worker failed preflight check:\n  " + pre)

        LOG.parent.mkdir(parents=True, exist_ok=True)
        self._log = open(LOG, "a", encoding="utf-8")
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = self.gpu
        self.proc = subprocess.Popen(
            [self.python, str(WORKER), "--serve", "--ckpt_path", self.ckpt_path, "--gpu_id", self.gpu],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self._log,
            text=True, bufsize=1, env=env,
        )
        # Wait for the model to finish loading (SAM3 prints a few log lines first), so
        # the request does not time out before the model is built
        # Allow a 90s grace period (cold-start loading of SAM3 weights is slow); any
        # EOF during this window is reported immediately as a crash
        lines_seen = []
        deadline = time.time() + 180.0
        while time.time() < deadline:
            line = self.proc.stdout.readline()
            if not line:
                rc = self.proc.poll()
                tail = _tail_log(15)
                self._kill()
                hint = ""
                if tail:
                    hint = f"\n  worker stderr/tail:\n  ---{tail}---"
                raise RuntimeError(
                    f"Auto-discovery worker exited before 'SAM3 ready' "
                    f"(rc={rc or 'None'}). Full log: {LOG}{hint}"
                )
            s = line.strip()
            lines_seen.append(s)
            # While the model loads, the worker emits {"_progress":{...}}: forward it to
            # the frontend so 0% does not look like a hang
            if s.startswith("{") and on_progress is not None:
                try:
                    obj = json.loads(s)
                    if isinstance(obj, dict) and "_progress" in obj:
                        on_progress(obj["_progress"])
                        continue
                except Exception:
                    pass
            if "SAM3 ready" in line:
                break
        else:
            # Timed out: "SAM3 ready" never appeared; kill the process and report an error
            rc = self.proc.poll()
            self._kill()
            raise RuntimeError(
                f"Auto-discovery worker timed out (180s) before 'SAM3 ready'. "
                f"Seen: {lines_seen[-5:]}. Full log: {LOG}"
            )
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

    def _read_json(self, timeout: float, on_progress=None) -> Dict[str, Any]:
        """Read until the first JSON line, skipping the model's own log lines.

        During long tasks the worker first emits {"_progress": {...}} lines; those do
        not end the request: they are handed to the on_progress callback and waiting
        for the final result continues.
        """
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
                obj = json.loads(line)
                if on_progress is not None and isinstance(obj, dict) and "_progress" in obj:
                    try:
                        on_progress(obj["_progress"])
                    except Exception:
                        pass
                    end = time.time() + timeout   # progress means it is still alive, restart the timer
                    continue
                return obj

    def request(self, payload: Dict[str, Any], timeout: float = 240.0,
                on_progress=None) -> Dict[str, Any]:
        with self.lock:
            if not self._alive():
                self._kill()
                self._spawn(on_progress=on_progress)
            self.last_used = time.time()
            try:
                self.proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
                self.proc.stdin.flush()
                res = self._read_json(timeout, on_progress)
                self.last_used = time.time()
                return res
            except Exception:
                # The process may have crashed: kill it and rebuild on the next request
                # (do not retry the same request, to avoid waiting twice as long)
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


def get_worker(python: str, gpu: str, ckpt_path: str) -> _Worker:
    """Get (or create) the long-lived worker.

    The cache key includes ckpt_path: different projects with different weights each
    get their own worker, while the same project with the same weights reuses one.
    After changing the weight path on the settings page, the next request naturally
    starts a new worker with the new path, and the old worker is killed by the idle
    reclamation thread (IDLE_TIMEOUT).
    """
    _ensure_sweeper()
    key = f"{python}|{gpu}|{ckpt_path}"
    with _REG_LOCK:
        w = _WORKERS.get(key)
        if w is None:
            w = _Worker(python, gpu, ckpt_path)
            _WORKERS[key] = w
    return w


@atexit.register
def _shutdown() -> None:
    for w in list(_WORKERS.values()):
        w._kill()
