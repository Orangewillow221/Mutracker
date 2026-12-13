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
# 权重路径不再用模块级全局常量：改由调用方（pipeline router）按当前项目设置
# 解析后传入 get_worker，确保每个项目用自己配置的 sam3 权重。

# Worker is killed after this many seconds without a request, to free GPU memory.
IDLE_TIMEOUT = 15 * 60
_SWEEP_INTERVAL = 60


def _tail_log(n: int = 12) -> str:
    """从 worker 日志文件末尾读 n 行（用于崩溃时带上下文）。"""
    try:
        if not LOG.is_file():
            return ""
        lines = LOG.read_text(encoding="utf-8", errors="replace").splitlines()
        return "\n".join(lines[-n:])
    except Exception:
        return ""


def _preflight(python: str, gpu: str, ckpt_path: str) -> Optional[str]:
    """worker 启动前的 sanity check，失败时返回错误描述（None = 没问题）。"""
    if not Path(WORKER).is_file():
        return f"worker 脚本不存在: {WORKER}（仓库可能没拉全）"
    p = Path(ckpt_path)
    if not p.is_file():
        return (f"SAM3 权重不存在: {p}\n"
                f"  下载命令: hf download facebook/sam3 sam3.pt --local-dir checkpoints\n"
                f"  或在项目设置页「分割 SAM3 权重」里填入正确路径")
    if not Path(python).is_file():
        return f"解释器不存在: {python}（pipeline_python() 探测结果）"
    # 只检查 torch 能 import（不 import sam3，sam3 依赖 CUDA 初始化太慢）
    try:
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = gpu
        r = subprocess.run(
            [python, "-c", "import torch, sam3; print('ok')"],
            capture_output=True, text=True, timeout=30, env=env,
        )
        if r.returncode != 0:
            last = (r.stderr or r.stdout or "").strip()
            return (f"解释器 {python} 不能 import torch+sam3\n"
                    f"  stderr/tail: {last[-400:]}\n"
                    f"  请确认 eloftr_sam3 conda env 已安装: conda env create -f environments/eloftr_sam3.yml")
    except subprocess.TimeoutExpired:
        return f"torch+sam3 import 超时（30s），可能 CUDA 初始化卡住"
    except Exception as e:
        return f"解释器预检查异常: {e}"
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
        # 启动前先做 sanity check，避免 worker 崩了只给个空泛的 "failed to start"
        pre = _preflight(self.python, self.gpu, self.ckpt_path)
        if pre:
            raise RuntimeError("Auto-discovery worker 启动前检查失败:\n  " + pre)

        LOG.parent.mkdir(parents=True, exist_ok=True)
        self._log = open(LOG, "a", encoding="utf-8")
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = self.gpu
        self.proc = subprocess.Popen(
            [self.python, str(WORKER), "--serve", "--ckpt_path", self.ckpt_path, "--gpu_id", self.gpu],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self._log,
            text=True, bufsize=1, env=env,
        )
        # 等模型加载完（SAM3 会先打几行日志），避免请求排在建模型之前超时
        # 给 90s 宽限期（冷启动加载 SAM3 权重较慢），期间任何 EOF 都立即报崩溃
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
            # 模型加载期 worker 会吐 {"_progress":{...}}：转发给前端，避免 0% 看起来卡死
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
            # 超期：还没看到 SAM3 ready，杀进程、报错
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
        """读到第一个 JSON 行为止，跳过模型自身的日志行。

        worker 在长任务中会先输出 {"_progress": {...}} 行；这类行不结束请求，
        交给 on_progress 回调后继续等最终结果。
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
                    end = time.time() + timeout   # 有进度说明仍活着，重新计时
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


def get_worker(python: str, gpu: str, ckpt_path: str) -> _Worker:
    """获取（或新建）常驻 worker。

    缓存 key 含 ckpt_path：不同项目配不同权重时各自起 worker，
    同一项目同一权重复用；在设置页改了权重路径后，下次请求自然用新路径起新 worker，
    旧 worker 会被空闲回收线程（IDLE_TIMEOUT）杀掉。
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
