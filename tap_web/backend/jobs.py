"""Job executor: asyncio subprocess + streaming logs + job table + SSE push.

Design:
- Job: one segment/prepare/train/infer/eval or all job
- Status: pending -> running -> (done | failed | cancelled)
- Logs: asyncio.create_subprocess_exec reads stdout/stderr in real time, appending line by line
- SSE: the frontend EventSource subscribes to /api/jobs/{id}/stream
- GPU concurrency: Semaphore(1), only one GPU job runs at a time
- Cancel: terminate -> wait 5s -> kill
- Interpreter: prefer TAP_PYTHON, then auto-detect the local conda env with torch
  (default mutracker), because run_pipeline depends on torch/SAM3; the web
  service's own python usually does not have torch.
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

# Upper bound on log lines kept in memory per job (aligned with the frontend
# JOB_LOG_MAX): prevents a long job or recovery adoption from pumping a whole large
# log into memory and over SSE at once, which would crash the browser.
MAX_LOG_LINES = 2000
JOB_RUNNER = Path(__file__).resolve().parent / "job_runner.py"

# tqdm progress bars (segment/correct's frame loading, propagate in video, train epoch, etc.):
#   "frame loading (JPEG):  12%|█▏        | 1800/15000 [00:03<00:20,  8.1it/s]"
#   "propagate in video:  80%|████████  | 1654/2058 [06:12<01:24, 1.08s/it]"
# tqdm refreshes with \r and does not emit a newline, so the next print line sticks to it:
#   "... 3/15000 [00:00<39:07, 6.39it/s]    ID1: 4 pos + 0 neg -> 18791 px"
_TQDM_OPEN_RE = re.compile(r"(\d+)/(\d+)\s*\[")
_TQDM_HINTS = ("it/s", "s/it", "%|")

# tqdm writes control sequences when redrawing progress bars, which show up as
# garbage in the browser's `<pre>`:
#   "\x1b[A" (cursor up, one line per refresh when redrawing multi-line bars)
#   "\x1b[?25l" (hide cursor), "\x1b]0;title\x07" (set window title), etc.
_ANSI_RE = re.compile(
    r"\x1b\[[0-9;?]*[A-Za-z]"                  # CSI: cursor movement / clear line / cursor visibility
    r"|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)"      # OSC: set title, etc.
    r"|\x1b[()][A-Za-z0-9]"                    # charset switching
)
_CTRL_RE = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")


def _clean_line(line: str) -> str:
    """Strip ANSI escapes and non-printable control characters (keeping tabs) and return a safely displayable line."""
    line = _ANSI_RE.sub("", line)
    line = _CTRL_RE.sub("", line)
    return line.rstrip("\r")


def _split_progress(line: str):
    """Split a tqdm progress bar. Returns (cur, total, rest); returns None for non-progress lines.

    rest is the real log text stuck after the progress bar on the same line (tqdm
    refreshes with \\r and print writes straight after it).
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
    """Find the interpreter on this machine that has torch: current interpreter -> common env names -> envs whose names contain mutracker/eloftr/sam3."""
    if _has_torch(sys.executable):
        return sys.executable
    base = _conda_base()
    if base is not None:
        envs = base / "envs"
        if envs.is_dir():
            preferred = ["mutracker", "eloftr"]
            names = sorted(d.name for d in envs.iterdir() if d.is_dir())
            ordered = [n for n in preferred if n in names] + [
                n for n in names
                if n not in preferred and ("mutracker" in n.lower() or "eloftr" in n.lower() or "sam3" in n.lower())
            ]
            for name in ordered:
                py = envs / name / "bin" / "python"
                if py.is_file() and _has_torch(str(py)):
                    return str(py)
    return sys.executable


def pipeline_python() -> str:
    """Interpreter used to run the pipeline.

    Priority: TAP_PYTHON > current interpreter (if it has torch) > auto-detected
    conda env with torch > current interpreter. The detection result is cached so no
    subprocess is spawned on every request.
    """
    global _pipeline_python_cache
    env = os.environ.get("TAP_PYTHON")
    if env:
        return env
    if _pipeline_python_cache is None:
        _pipeline_python_cache = _detect_pipeline_python()
    return _pipeline_python_cache


def sleep_env() -> str:
    """The eval stage uses the sleap environment, falling back to the pipeline interpreter when absent."""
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
    shared_template: Optional[str] = None   # infer/cycle: "on" single template / "off" multi template / None auto
    resume: Optional[str] = None            # train: "auto"/"best"/"last"/"off" resume weight source
    finetune_epochs: Optional[int] = None   # train: fine-tune N epochs from this project's best ckpt (weights-only, no warmup)
    status: str = "pending"
    created_at: float = field(default_factory=time.time)
    started_at: Optional[float] = None
    finished_at: Optional[float] = None
    returncode: Optional[int] = None
    log_path: Optional[Path] = None
    pid: Optional[int] = None
    lines: List[str] = field(default_factory=list)
    total_lines: int = 0            # historical cumulative line count (monotonic, used by SSE for positioning)
    error: Optional[str] = None
    progress: Optional[dict] = None
    notices: List[dict] = field(default_factory=list)  # auto-processing notices, pushed to the frontend as toasts via SSE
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
    """Append one line to <workspace>/<project>/logs/jobs_history.jsonl after the job ends (done/failed/cancelled).
    Failures are not raised -- persistence is only a backup and does not affect the job itself.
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
        """Refresh job.progress (throttled to 1 second; failures are silent, progress is only a nicety)."""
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
        """Send a signal to the job process group; fall back to a single process if the group does not exist.

        Jobs are started with start_new_session, so the leader's pid is the pgid;
        the sh / sam3 python spawned by run_pipeline are all in the same group, so
        killpg is required to terminate the whole tree, otherwise killing only the
        leader orphans the grandchildren, which keep occupying the GPU.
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
            # Jobs adopted after a restart have no asyncio Process; terminate by process group as well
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
        """Read-only tail of the log file -> job.lines (live echo while the service is alive).

        The job process's stdout already goes straight to the log file; this does not
        participate in the job lifecycle. Tailing starts at the file offset recorded
        when the job started (skipping leftover history), and returns on EOF after the
        process exits.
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
        """Check /proc/pid/cmdline to see if this is a still-running run_pipeline job process (avoiding pid-reuse false positives)."""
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
        """Job exit code sidecar (written by job_runner.py; used to decide done/failed after a service restart)."""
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
        """Read newly appended lines of the log file into job.lines (resuming from the recorded offset), for SSE/progress."""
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
        """Append one log line and trim to the limit to prevent unbounded memory/SSE growth.

        tqdm refreshes several progress lines per second (one frame loading pass in
        segment/correct alone produces 15000), and echoing them all would crush the
        browser: pure progress lines are kept downsampled to 5% steps, while precise
        progress comes from progress.compute_progress; real log content stuck after
        the progress bar is kept as usual.
        The ANSI control sequences tqdm uses for redrawing (\\x1b[A etc.) must be
        stripped, otherwise they are garbage in the browser.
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
                line = rest            # drop only the progress bar, never a real log line
            else:
                step = max(total // 20, 1)
                if total > 0 and cur != total and cur % step != 0:
                    return
        job.lines.append(line)
        job.total_lines += 1
        if len(job.lines) > MAX_LOG_LINES:
            job.lines = job.lines[-MAX_LOG_LINES:]

    def recover_running(self) -> None:
        """On startup, scan the running markers and re-adopt still-running jobs into memory and resume monitoring."""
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
                    # Job already finished: remove the marker and exit-code sidecar (history is in jobs_history)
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
        """Monitor a recovered, still-running job: poll by pid + tail the log."""
        try:
            while self._pid_alive(pid):
                self._ingest_log(job)
                await asyncio.sleep(0.5)
            self._ingest_log(job)   # ingest the last batch of logs
            job.finished_at = time.time()
            rc = self._read_rc(self._rc_path(job.project_name, job.id))
            if rc is not None:
                job.returncode = rc
            if job.status != "cancelled":
                if rc == 0:
                    job.status = "done"
                elif rc is None:
                    # The wrapper did not manage to write the sidecar (force-killed): must not be treated as success
                    job.status = "failed"
                    job.error = ("service restarted while the job was running; "
                                 "exit status unavailable (see log)")
                else:
                    job.status = "failed"
                    job.error = f"exit code {rc}"
        except asyncio.CancelledError:
            # Service shutdown cancelled the monitor coroutine: the job process is still
            # running, so keep the marker for the next restart to re-adopt
            raise
        except Exception:
            job.status = "failed"
            job.error = "monitor error"
            job.finished_at = time.time()
        finally:
            # Likewise, only clean up the marker and persist history once the job process has really exited
            if not self._pid_alive(pid):
                self._remove_running_marker(job.project_name, job.id)
                self._unlink_quiet(self._rc_path(job.project_name, job.id))
                _persist_job(job)

    async def _run(self, job: Job):
        from . import configs as _cfg
        from .project_paths import load_project

        log_fh = None
        async with self._lock:          # single GPU, serialized
            if job.status == "cancelled":
                return
            try:
                job.status = "running"
                job.started_at = time.time()

                cfg_path = _cfg.DEFAULT_WORKSPACE / job.project_name / "project.yaml"
                if not cfg_path.exists():
                    raise FileNotFoundError(f"project.yaml not found: {cfg_path}")

                # A project can be bound to an external working repo (web.repo_root); the pipeline scripts and artifacts live there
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
                # prepare / train always run over the full training set by role and do not accept video filters
                if job.only and job.stage in ("segment", "infer", "correct", "cycle", "smooth"):
                    cmd += ["--only", job.only]
                # The inference mode is decided by the annotation UI: single-template annotation passes on, multi-template passes off
                if job.shared_template in ("on", "off") and job.stage in ("infer", "cycle"):
                    cmd += ["--shared-template", job.shared_template]
                # When "resume" is checked on the training card, pass auto/off explicitly to override project.yaml's training.resume_from
                if job.stage == "train" and job.resume in ("auto", "best", "last", "off"):
                    cmd += ["--resume", job.resume]
                if job.stage == "train" and job.finetune_epochs:
                    cmd += ["--finetune-epochs", str(job.finetune_epochs)]
                # If the prerequisite data for train/infer has never been prepared, run
                # prepare first automatically (skipped entirely when already prepared), so
                # the user does not have to click "prepare dataset" separately.
                if job.stage in ("train", "infer"):
                    cmd += ["--auto-prepare"]

                env = os.environ.copy()
                env["CUDA_VISIBLE_DEVICES"] = job.gpus
                env["PYTHONUNBUFFERED"] = "1"      # key to real-time logs
                env["TAP_PYTHON_SLEAP"] = ref.sleap_python() or sleep_env()

                # Wrap in job_runner: the job process persists its exit code when it exits,
                # so after a web service restart done / failed can be decided from it (when
                # the child process status is unavailable).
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

                # Decouple the job process from the web service:
                #  - stdout is redirected straight to the log file (no pipe), so logs/jobs keep working after the service dies
                #  - start_new_session detaches it from the service's process group/session, so Ctrl+C / killing the service does not affect jobs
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

                # Write the running marker so still-running jobs can be re-adopted after a service restart
                self._write_running_marker(job, proc.pid, log_start_offset)

                # While the service is alive, tail the log file read-only into job.lines (for frontend SSE/progress)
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
                # Only clean up the running marker when the child process has really
                # finished (normally/failed/cancelled).
                # When the service shuts down the coroutine is cancelled, but the job
                # process already detached via start_new_session and is still running, so
                # the marker must be kept for recover_running() on the next startup.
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
    """SSE: push log lines + status changes."""
    jm = get_job_manager()
    job = jm.get(job_id)
    if job is None:
        yield f"event: error\ndata: {json.dumps({'msg': 'job not found'})}\n\n"
        return

    # Position by absolute line number: job.lines only keeps the last MAX_LOG_LINES
    # lines, and base shifts up after trimming, so converting the absolute number to a
    # list index avoids duplicates or gaps.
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

        # Merge into a single event: one poll can add hundreds of lines, and sending
        # them one by one would make the browser re-layout hundreds of times per second.
        if pending:
            yield (f"event: log\ndata: "
                   f"{json.dumps({'lines': pending, 'idx': last_sent - 1})}\n\n")

        jm.refresh_progress(job)
        yield f"event: status\ndata: {json.dumps(job.to_dict())}\n\n"
        if job.status in ("done", "failed", "cancelled"):
            yield f"event: done\ndata: {json.dumps(job.to_dict())}\n\n"
            break

        await asyncio.sleep(0.5)
