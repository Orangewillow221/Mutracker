"""任务执行器：asyncio 子进程 + 流式日志 + 任务表 + SSE 推送。

设计：
- Job：一条 segment/prepare/train/infer/eval 或 all 任务
- 状态：pending → running → (done | failed | cancelled)
- 日志：asyncio.create_subprocess_exec 实时读 stdout/stderr，逐行 append
- SSE：前端 EventSource 订阅 /api/jobs/{id}/stream
- GPU 并发：Semaphore(1)，同一时刻只跑一个 GPU 任务
- 取消：terminate → 等 5s → kill
- 解释器：优先 TAP_PYTHON，其次自动探测本机带 torch 的 conda 环境（默认 eloftr_sam3），
  因为 run_pipeline 依赖 torch/SAM3；Web 服务自身的 python 通常没有 torch。
"""
from __future__ import annotations

import asyncio
import json
import os
import re
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

STAGES = ["segment", "prepare", "train", "infer", "correct", "cycle", "smooth"]

# 内存中每任务保留的日志行上限（与前端 JOB_LOG_MAX 对齐）：
# 避免长任务/恢复认领时一次性把整份大日志灌进内存并灌给 SSE，撑爆浏览器。
MAX_LOG_LINES = 2000
JOB_RUNNER = Path(__file__).resolve().parent / "job_runner.py"

# tqdm 进度条（segment/correct 的 frame loading、propagate in video、train epoch 等）：
#   "frame loading (JPEG):  12%|█▏        | 1800/15000 [00:03<00:20,  8.1it/s]"
#   "propagate in video:  80%|████████  | 1654/2058 [06:12<01:24, 1.08s/it]"
# tqdm 用 \r 刷新、不换行，所以下一行 print 会和它粘在同一行：
#   "... 3/15000 [00:00<39:07, 6.39it/s]    ID1: 4 pos + 0 neg -> 18791 px"
_TQDM_OPEN_RE = re.compile(r"(\d+)/(\d+)\s*\[")
_TQDM_HINTS = ("it/s", "s/it", "%|")

# tqdm 重绘进度条时会写控制序列，浏览器 `<pre>` 里显示成乱码：
#   "\x1b[A"（光标上移，重绘多行进度条时每次刷新一条）
#   "\x1b[?25l"（隐藏光标）、"\x1b]0;标题\x07"（改窗口标题）等
_ANSI_RE = re.compile(
    r"\x1b\[[0-9;?]*[A-Za-z]"                  # CSI：光标移动 / 清行 / 光标显隐
    r"|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)"      # OSC：设置标题等
    r"|\x1b[()][A-Za-z0-9]"                    # 字符集切换
)
_CTRL_RE = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")


def _clean_line(line: str) -> str:
    """去掉 ANSI 转义与不可打印控制符（保留制表符），返回可安全显示的一行。"""
    line = _ANSI_RE.sub("", line)
    line = _CTRL_RE.sub("", line)
    return line.rstrip("\r")


def _split_progress(line: str):
    """拆 tqdm 进度条。返回 (cur, total, rest)；非进度行返回 None。

    rest 是同一行里粘在进度条后面的真实日志（tqdm 用 \\r 刷新、print 直接接写）。
    """
    m = _TQDM_OPEN_RE.search(line)
    if m is None or not any(h in line for h in _TQDM_HINTS):
        return None
    end = line.find("]", m.end())
    if end < 0:
        return None
    return int(m.group(1)), int(m.group(2)), line[end + 1:].strip()


REPO_ROOT = Path(__file__).resolve().parents[2]


_pipeline_python_cache: Optional[str] = None


def _has_torch(py: str) -> bool:
    try:
        r = subprocess.run([py, "-c", "import torch"], capture_output=True, timeout=120)
        return r.returncode == 0
    except Exception:
        return False


def _conda_base() -> Optional[Path]:
    exe = os.environ.get("CONDA_EXE")
    if exe:
        p = Path(exe).resolve()
        if p.parent.name == "bin":
            return p.parent.parent
    prefix = os.environ.get("CONDA_PREFIX")
    if prefix:
        p = Path(prefix)
        return p.parent.parent if p.parent.name == "envs" else p
    for cand in (Path.home() / "miniconda3", Path.home() / "anaconda3", Path("/opt/conda")):
        if cand.is_dir():
            return cand
    return None


def _detect_pipeline_python() -> str:
    """找本机带 torch 的解释器：当前解释器 → 常用环境名 → 名字含 eloftr/sam3 的环境。"""
    if _has_torch(sys.executable):
        return sys.executable
    base = _conda_base()
    if base is not None:
        envs = base / "envs"
        if envs.is_dir():
            preferred = ["eloftr_sam3", "eloftr", "trackanypoint"]
            names = sorted(d.name for d in envs.iterdir() if d.is_dir())
            ordered = [n for n in preferred if n in names] + [
                n for n in names
                if n not in preferred and ("eloftr" in n.lower() or "sam3" in n.lower())
            ]
            for name in ordered:
                py = envs / name / "bin" / "python"
                if py.is_file() and _has_torch(str(py)):
                    return str(py)
    return sys.executable


def pipeline_python() -> str:
    """跑流水线用的解释器。

    优先级：TAP_PYTHON > 当前解释器（若带 torch）> 自动探测带 torch 的 conda 环境
    > 当前解释器。探测结果缓存，避免每次请求都起子进程。
    """
    global _pipeline_python_cache
    env = os.environ.get("TAP_PYTHON")
    if env:
        return env
    if _pipeline_python_cache is None:
        _pipeline_python_cache = _detect_pipeline_python()
    return _pipeline_python_cache


def sleep_env() -> str:
    """eval 阶段用 sleap 环境，缺省回退到流水线解释器。"""
    env = os.environ.get("TAP_PYTHON_SLEAP")
    if env:
        return env
    return pipeline_python()


@dataclass
class Job:
    id: str
    project_name: str
    stage: str
    gpus: str = "0"
    only: Optional[str] = None
    shared_template: Optional[str] = None   # infer/cycle: "on" 单模板 / "off" 多模板 / None 自动
    resume: Optional[str] = None            # train: "auto"/"best"/"last"/"off" 续训权重来源
    finetune_epochs: Optional[int] = None   # train: 从本项目 best ckpt 微调 N 轮（weights-only，无 warmup）
    status: str = "pending"
    created_at: float = field(default_factory=time.time)
    started_at: Optional[float] = None
    finished_at: Optional[float] = None
    returncode: Optional[int] = None
    log_path: Optional[Path] = None
    pid: Optional[int] = None
    lines: List[str] = field(default_factory=list)
    total_lines: int = 0            # 历史累计行数（单调递增，供 SSE 定位）
    error: Optional[str] = None
    progress: Optional[dict] = None
    notices: List[dict] = field(default_factory=list)  # 自动处理提示，经 SSE 给前端弹 toast
    _notice_keys: set = field(default_factory=set, repr=False)
    _progress_at: float = 0.0

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "project": self.project_name,
            "stage": self.stage,
            "gpus": self.gpus,
            "only": self.only,
            "shared_template": self.shared_template,
            "resume": self.resume,
            "finetune_epochs": self.finetune_epochs,
            "status": self.status,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "returncode": self.returncode,
            "log_path": str(self.log_path) if self.log_path else None,
            "n_lines": len(self.lines),
            "last_line": self.lines[-1] if self.lines else None,
            "error": self.error,
            "progress": self.progress,
            "notices": self.notices,
        }


def _persist_job(job: Job) -> None:
    """任务结束（done/failed/cancelled）后追加一行到 <workspace>/<project>/logs/jobs_history.jsonl。
    失败不抛错——持久化只是备份，不影响任务本身。
    """
    try:
        from . import configs as _cfg
        p = _cfg.DEFAULT_WORKSPACE / job.project_name / "logs" / "jobs_history.jsonl"
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "a", encoding="utf-8") as f:
            f.write(json.dumps(job.to_dict(), ensure_ascii=False) + "\n")
    except Exception:
        pass


class JobManager:
    def __init__(self):
        self._jobs: Dict[str, Job] = {}
        self._procs: Dict[str, asyncio.subprocess.Process] = {}
        self._tail_offsets: Dict[str, int] = {}
        self._lock = asyncio.Lock()
        self._next_id = 0

    def new_id(self) -> str:
        self._next_id += 1
        return f"j{self._next_id:04d}"

    async def submit(self, project_name: str, stage: str, gpus: str = "0",
                     only: Optional[str] = None,
                     shared_template: Optional[str] = None,
                     resume: Optional[str] = None,
                     finetune_epochs: Optional[int] = None) -> Job:
        job = Job(id=self.new_id(), project_name=project_name, stage=stage,
                  gpus=gpus, only=only, shared_template=shared_template, resume=resume,
                  finetune_epochs=finetune_epochs)
        self._jobs[job.id] = job
        asyncio.create_task(self._run(job))
        return job

    def get(self, job_id: str) -> Optional[Job]:
        return self._jobs.get(job_id)

    def refresh_progress(self, job: Job) -> None:
        """刷新 job.progress（1 秒节流；失败静默，进度只是锦上添花）。"""
        now = time.time()
        if now - job._progress_at < 1.0:
            return
        job._progress_at = now
        if job.status == "done" and job.progress:
            job.progress = {**job.progress, "cur": job.progress["total"], "pct": 100.0}
            return
        if job.status not in ("pending", "running"):
            return
        try:
            from .progress import compute_progress
            job.progress = compute_progress(job.project_name, job.stage, job.only, job.lines)
        except Exception:
            job.progress = None

    def list(self) -> List[Job]:
        return sorted(self._jobs.values(), key=lambda j: j.created_at, reverse=True)

    def active_for(self, project: str) -> Optional[Job]:
        for j in self.list():
            if j.project_name == project and j.status in ("pending", "running"):
                return j
        return None

    @staticmethod
    def _signal_group(pid: int, sig: int) -> None:
        """向任务进程组发信号；组不存在时回退到单进程。

        任务以 start_new_session 启动，leader 的 pid 即 pgid；
        run_pipeline 派生的 sh / sam3 python 都在同一组内，
        必须 killpg 才能整树终结，否则只杀 leader 会把孙进程孤儿化、继续占 GPU。
        """
        try:
            os.killpg(pid, sig)
        except OSError:
            try:
                os.kill(pid, sig)
            except OSError:
                pass

    async def cancel(self, job_id: str) -> bool:
        job = self._jobs.get(job_id)
        if job is None or job.status in ("done", "failed", "cancelled"):
            return False
        job.status = "cancelled"
        proc = self._procs.get(job_id)
        if proc is not None and proc.returncode is None:
            self._signal_group(proc.pid, signal.SIGTERM)
            try:
                await asyncio.wait_for(proc.wait(), timeout=5)
            except asyncio.TimeoutError:
                self._signal_group(proc.pid, signal.SIGKILL)
                try:
                    await asyncio.wait_for(proc.wait(), timeout=5)
                except asyncio.TimeoutError:
                    pass
        elif job.pid:
            # 重启后认领的任务没有 asyncio Process，同样按进程组终止
            self._signal_group(job.pid, signal.SIGTERM)
            try:
                await asyncio.wait_for(self._wait_pid_gone(job.pid), timeout=5)
            except asyncio.TimeoutError:
                self._signal_group(job.pid, signal.SIGKILL)
                try:
                    await asyncio.wait_for(self._wait_pid_gone(job.pid), timeout=5)
                except asyncio.TimeoutError:
                    pass
        return True

    async def _tail_log(self, job: Job, proc) -> None:
        """只读尾随日志文件 → job.lines（服务存活期间的实时回显）。

        任务进程的 stdout 已直落日志文件，这里不参与任务生命周期；
        从任务启动时的文件末尾开始尾随（跳过历史残留），进程退出后读到 EOF 即返回。
        """
        try:
            start = os.path.getsize(job.log_path)
        except OSError:
            start = 0
        try:
            with open(job.log_path, "r", errors="replace") as f:
                f.seek(start)
                while True:
                    line = f.readline()
                    if line:
                        self._append_line(job, line.rstrip("\n"))
                        continue
                    if proc.returncode is not None:
                        break
                    await asyncio.sleep(0.2)
        except asyncio.CancelledError:
            raise
        except Exception:
            pass

    @staticmethod
    def _pid_alive(pid: int) -> bool:
        """按 /proc/pid/cmdline 判断是否为仍在运行的 run_pipeline 任务进程（避免 pid 复用误判）。"""
        if pid <= 0:
            return False
        try:
            with open(f"/proc/{pid}/cmdline", "rb") as f:
                cmdline = f.read().decode("utf-8", errors="replace")
        except OSError:
            return False
        return "run_pipeline.py" in cmdline

    async def _wait_pid_gone(self, pid: int) -> None:
        while self._pid_alive(pid):
            await asyncio.sleep(0.2)

    def _running_marker_path(self, project: str, job_id: str) -> Path:
        from . import configs as _cfg
        return _cfg.DEFAULT_WORKSPACE / project / "logs" / "running" / f"{job_id}.json"

    def _rc_path(self, project: str, job_id: str) -> Path:
        """任务退出码 sidecar（由 job_runner.py 写入，服务重启后据此判 done/failed）。"""
        return self._running_marker_path(project, job_id).with_suffix(".rc")

    @staticmethod
    def _read_rc(path: Path) -> Optional[int]:
        try:
            return int(path.read_text().strip())
        except (OSError, ValueError):
            return None

    @staticmethod
    def _unlink_quiet(p: Path) -> None:
        try:
            p.unlink()
        except OSError:
            pass

    def _write_running_marker(self, job: Job, pid: int, log_start_offset: int) -> None:
        try:
            p = self._running_marker_path(job.project_name, job.id)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps({
                "job_id": job.id,
                "project": job.project_name,
                "stage": job.stage,
                "gpus": job.gpus,
                "only": job.only,
                "shared_template": job.shared_template,
                "resume": job.resume,
                "finetune_epochs": job.finetune_epochs,
                "pid": pid,
                "log_path": str(job.log_path) if job.log_path else None,
                "log_start_offset": log_start_offset,
                "started_at": job.started_at,
                "created_at": job.created_at,
            }, ensure_ascii=False))
        except Exception:
            pass

    def _remove_running_marker(self, project: str, job_id: str) -> None:
        try:
            self._running_marker_path(project, job_id).unlink()
        except OSError:
            pass

    def _raise_next_id(self, job_id: str) -> None:
        try:
            n = int(job_id[1:])
            if n > self._next_id:
                self._next_id = n
        except (ValueError, IndexError):
            pass

    def _ingest_log(self, job: Job) -> None:
        """把日志文件新增行读到 job.lines（从记录的偏移继续），供 SSE/进度。"""
        path = job.log_path
        if not path or not path.is_file():
            return
        off = self._tail_offsets.get(job.id, 0)
        try:
            with open(path, "r", errors="replace") as f:
                f.seek(off)
                for line in f:
                    self._append_line(job, line.rstrip("\n"))
                off = f.tell()
        except OSError:
            return
        self._tail_offsets[job.id] = off

    @staticmethod
    def _append_line(job: Job, line: str) -> None:
        """追加一行日志并裁剪到上限，避免内存/SSE 无界增长。

        tqdm 每秒刷数条进度（segment/correct 的 frame loading 一次就有 15000 条），
        全量回显会把浏览器压垮：纯进度行按 5% 降频保留，精确进度由
        progress.compute_progress 提供；进度条后面粘着的真实日志内容照常保留。
        tqdm 重绘用的 ANSI 控制序列（\\x1b[A 等）必须清掉，否则在浏览器里是乱码。
        """
        line = _clean_line(line)
        if not line.strip():
            return
        if "[gui-notice]" in line:
            try:
                data = json.loads(line.split("[gui-notice]", 1)[1].strip())
                if isinstance(data, dict) and data.get("code"):
                    key = str(data.get("key") or json.dumps(data, sort_keys=True, ensure_ascii=False))
                    if key not in job._notice_keys:
                        job._notice_keys.add(key)
                        job.notices.append({**data, "key": key})
            except (TypeError, ValueError, json.JSONDecodeError):
                pass
        pr = _split_progress(line)
        if pr is not None:
            cur, total, rest = pr
            if rest:
                line = rest            # 只丢进度条，真实日志一条不丢
            else:
                step = max(total // 20, 1)
                if total > 0 and cur != total and cur % step != 0:
                    return
        job.lines.append(line)
        job.total_lines += 1
        if len(job.lines) > MAX_LOG_LINES:
            job.lines = job.lines[-MAX_LOG_LINES:]

    def recover_running(self) -> None:
        """启动时扫描运行标记，把仍在跑的任务重新纳回内存并恢复监视。"""
        from . import configs as _cfg
        ws = _cfg.DEFAULT_WORKSPACE
        if not ws.is_dir():
            return
        for proj_dir in sorted(ws.iterdir()):
            if not proj_dir.is_dir():
                continue
            running_dir = proj_dir / "logs" / "running"
            if not running_dir.is_dir():
                continue
            for mf in sorted(running_dir.glob("*.json")):
                try:
                    data = json.loads(mf.read_text())
                except Exception:
                    continue
                job_id = str(data.get("job_id") or "")
                pid = int(data.get("pid") or 0)
                if not job_id:
                    continue
                if not self._pid_alive(pid):
                    # 任务已结束：清掉标记与退出码 sidecar（历史记录另有 jobs_history）
                    self._unlink_quiet(mf)
                    self._unlink_quiet(self._rc_path(proj_dir.name, job_id))
                    continue
                job = Job(
                    id=job_id,
                    project_name=str(data.get("project") or proj_dir.name),
                    stage=str(data.get("stage") or "segment"),
                    gpus=str(data.get("gpus") or "0"),
                    only=data.get("only"),
                    shared_template=data.get("shared_template"),
                    resume=data.get("resume"),
                    finetune_epochs=data.get("finetune_epochs"),
                    pid=pid,
                )
                job.status = "running"
                job.started_at = data.get("started_at")
                job.created_at = data.get("created_at") or time.time()
                if data.get("log_path"):
                    job.log_path = Path(str(data["log_path"]))
                    self._tail_offsets[job_id] = int(data.get("log_start_offset") or 0)
                    self._ingest_log(job)
                self._jobs[job_id] = job
                self._raise_next_id(job_id)
                asyncio.create_task(self._monitor_adopted(job, pid))

    async def _monitor_adopted(self, job: Job, pid: int) -> None:
        """监视一个恢复过来的、仍在跑的任务：按 pid 轮询 + 尾随日志。"""
        try:
            while self._pid_alive(pid):
                self._ingest_log(job)
                await asyncio.sleep(0.5)
            self._ingest_log(job)   # 收最后一波日志
            job.finished_at = time.time()
            rc = self._read_rc(self._rc_path(job.project_name, job.id))
            if rc is not None:
                job.returncode = rc
            if job.status != "cancelled":
                if rc == 0:
                    job.status = "done"
                elif rc is None:
                    # 包装器没来得及写 sidecar（被强杀）：不能当成成功
                    job.status = "failed"
                    job.error = ("service restarted while the job was running; "
                                 "exit status unavailable (see log)")
                else:
                    job.status = "failed"
                    job.error = f"exit code {rc}"
        except asyncio.CancelledError:
            # 服务关闭导致监视协程被取消：任务进程仍在跑，保留标记供下次重启认领
            raise
        except Exception:
            job.status = "failed"
            job.error = "monitor error"
            job.finished_at = time.time()
        finally:
            # 同样只在任务进程确实结束后才清理标记并落历史
            if not self._pid_alive(pid):
                self._remove_running_marker(job.project_name, job.id)
                self._unlink_quiet(self._rc_path(job.project_name, job.id))
                _persist_job(job)

    async def _run(self, job: Job):
        from . import configs as _cfg
        from .project_paths import load_project

        log_fh = None
        async with self._lock:          # 单 GPU 串行
            if job.status == "cancelled":
                return
            try:
                job.status = "running"
                job.started_at = time.time()

                cfg_path = _cfg.DEFAULT_WORKSPACE / job.project_name / "project.yaml"
                if not cfg_path.exists():
                    raise FileNotFoundError(f"project.yaml not found: {cfg_path}")

                # 项目可绑定外部工作仓库（web.repo_root）；流水线脚本与产物都在那边
                ref = load_project(job.project_name)
                runner = ref.repo / "run_pipeline.py"
                if not runner.is_file():
                    raise FileNotFoundError(f"Work repository is missing run_pipeline.py: {runner}")

                py = ref.python() or pipeline_python()
                cmd = [
                    py, str(runner),
                    "--config", str(cfg_path),
                    "--stage", job.stage,
                    "--gpus", job.gpus,
                ]
                # prepare / train 始终按 role 的全量训练集执行，不接受视频筛选
                if job.only and job.stage in ("segment", "infer", "correct", "cycle", "smooth"):
                    cmd += ["--only", job.only]
                # 推理模式由标注界面决定：单模板标注传 on，多模板标注传 off
                if job.shared_template in ("on", "off") and job.stage in ("infer", "cycle"):
                    cmd += ["--shared-template", job.shared_template]
                # 训练卡勾选「续训」时显式传 auto/off，覆盖 project.yaml 的 training.resume_from
                if job.stage == "train" and job.resume in ("auto", "best", "last", "off"):
                    cmd += ["--resume", job.resume]
                if job.stage == "train" and job.finetune_epochs:
                    cmd += ["--finetune-epochs", str(job.finetune_epochs)]
                # train/infer 的前置数据没准备过时自动先跑 prepare（已准备则整段跳过），
                # 用户不必再单独点一次「准备数据集」。
                if job.stage in ("train", "infer"):
                    cmd += ["--auto-prepare"]

                env = os.environ.copy()
                env["CUDA_VISIBLE_DEVICES"] = job.gpus
                env["PYTHONUNBUFFERED"] = "1"      # 实时日志的关键
                env["TAP_PYTHON_SLEAP"] = ref.sleap_python() or sleep_env()

                # 包一层 job_runner：任务进程退出时把 exit code 落盘，
                # Web 服务重启后据此判定 done / failed（拿不到子进程状态时）。
                rc_file = self._rc_path(job.project_name, job.id)
                rc_file.parent.mkdir(parents=True, exist_ok=True)
                self._unlink_quiet(rc_file)
                env["TAP_JOB_RC_FILE"] = str(rc_file)
                cmd = [py, str(JOB_RUNNER), *cmd]

                job.log_path = (_cfg.DEFAULT_WORKSPACE / job.project_name / "logs"
                                / f"job_{job.id}_{job.stage}.log")
                job.log_path.parent.mkdir(parents=True, exist_ok=True)
                log_fh = open(job.log_path, "a", buffering=1)
                log_start_offset = os.path.getsize(job.log_path)

                # 任务进程与 Web 服务解耦：
                #  - stdout 直接重定向到日志文件（不经管道），服务死后日志/任务照常写
                #  - start_new_session 让其脱离服务进程组/会话，Ctrl+C / kill 服务不波及任务
                proc = await asyncio.create_subprocess_exec(
                    *cmd,
                    stdout=log_fh,
                    stderr=asyncio.subprocess.STDOUT,
                    env=env,
                    cwd=str(ref.repo),
                    start_new_session=True,
                )
                self._procs[job.id] = proc
                job.pid = proc.pid

                # 写运行标记，服务重启后据此重新认领仍在跑的任务
                self._write_running_marker(job, proc.pid, log_start_offset)

                # 服务存活期间，只读尾随日志文件回显到 job.lines（供前端 SSE/进度）
                tail_task = asyncio.create_task(self._tail_log(job, proc))

                rc = await proc.wait()
                try:
                    await asyncio.wait_for(tail_task, timeout=5)
                except (asyncio.TimeoutError, Exception):
                    tail_task.cancel()
                    try:
                        await tail_task
                    except Exception:
                        pass

                job.returncode = rc
                job.finished_at = time.time()

                if job.status == "cancelled":
                    pass
                elif rc == 0:
                    job.status = "done"
                else:
                    job.status = "failed"
                    job.error = f"exit code {rc}"

            except Exception as e:
                job.status = "failed"
                job.error = getattr(e, "detail", None) or repr(e)
                job.finished_at = time.time()
            finally:
                proc = self._procs.pop(job.id, None)
                # 仅当子进程确实结束（正常/失败/取消）时才清理运行标记。
                # 服务关闭时协程被取消，但任务进程已 start_new_session 脱离会话仍在跑，
                # 此时必须保留标记，供下次启动 recover_running() 重新认领。
                if proc is None or proc.returncode is not None:
                    self._remove_running_marker(job.project_name, job.id)
                    self._unlink_quiet(self._rc_path(job.project_name, job.id))
                if log_fh is not None:
                    log_fh.close()
                if job.status in ("done", "failed", "cancelled"):
                    _persist_job(job)


_jm = JobManager()


def get_job_manager() -> JobManager:
    return _jm


async def job_sse_stream(job_id: str):
    """SSE：推日志行 + 状态变更。"""
    jm = get_job_manager()
    job = jm.get(job_id)
    if job is None:
        yield f"event: error\ndata: {json.dumps({'msg': 'job not found'})}\n\n"
        return

    # 用绝对行号定位：job.lines 只保留最近 MAX_LOG_LINES 行，
    # 裁剪后 base 会上移，按绝对号换算成列表下标即可，避免重复/漏发。
    base = job.total_lines - len(job.lines)
    last_sent = base
    while True:
        base = job.total_lines - len(job.lines)
        pending: List[str] = []
        while last_sent < job.total_lines:
            pos = last_sent - base
            if 0 <= pos < len(job.lines):
                pending.append(job.lines[pos])
            last_sent += 1

        # 合并成一条事件：一次轮询可能新增上百行，逐行发会让浏览器每秒重排上百次。
        if pending:
            yield (f"event: log\ndata: "
                   f"{json.dumps({'lines': pending, 'idx': last_sent - 1})}\n\n")

        jm.refresh_progress(job)
        yield f"event: status\ndata: {json.dumps(job.to_dict())}\n\n"
        if job.status in ("done", "failed", "cancelled"):
            yield f"event: done\ndata: {json.dumps(job.to_dict())}\n\n"
            break

        await asyncio.sleep(0.5)
