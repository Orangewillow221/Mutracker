"""Shared utilities: logging, subprocesses, stage markers."""
from __future__ import annotations

import datetime as _dt
import json
import shlex
import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Sequence

if TYPE_CHECKING:          # for type annotations only, avoiding a config -> util circular import
    from .config import ProjectConfig


def log(stage: str, msg: str) -> None:
    ts = _dt.datetime.now().strftime("%H:%M:%S")
    print(f"[{ts}] [{stage}] {msg}", flush=True)


def gui_notice(code: str, key: str, **params) -> None:
    """Send a deduplicatable auto-handling notice to the Web Job; the original log stays in the job log file."""
    payload = {"code": code, "key": key, **params}
    print(f"[gui-notice] {json.dumps(payload, ensure_ascii=False, sort_keys=True)}", flush=True)


def parse_only(only) -> set[str] | None:
    """Normalize --only into a set of video names: supports "a" / "a,b" / ["a","b"] / None.

    None or an empty set means "all videos"; the caller decides whether to skip the whole stage accordingly.
    """
    if not only:
        return None
    names = only.split(",") if isinstance(only, str) else [str(x) for x in only]
    names = [x.strip() for x in names if x and x.strip()]
    return set(names) or None


def run_cmd(cmd: Sequence[str], log_path: Path | None = None,
            env_extra: dict | None = None, cwd: Path | None = None) -> None:
    """Run a subprocess and stream stdout+stderr in **real time** to both log_path and the current stdout.

    Uses shell=True with an env prefix to pass environment variables,
    avoiding issues with subprocess env= under the sandbox regarding GPU device permission propagation.
    Streaming is mandatory: segmentation/inference can take tens of minutes, and buffering until the end
    would leave the GUI with no logs and no progress estimate.
    """
    import os
    log_path = Path(log_path) if log_path else None
    if log_path:
        log_path.parent.mkdir(parents=True, exist_ok=True)

    # Build the shell command: env vars as a prefix to ensure GPU device visibility is propagated correctly
    parts = []
    envs = {"PYTHONUNBUFFERED": "1"}
    if env_extra:
        envs.update({k: str(v) for k, v in env_extra.items()})
    for k, v in envs.items():
        parts.append(f"{k}={shlex.quote(str(v))}")
    for c in cmd:
        parts.append(shlex.quote(str(c)))
    shell_cmd = " ".join(parts)
    # cwd must be entered with cd before the shell command
    if cwd:
        shell_cmd = f"cd {shlex.quote(str(cwd))} && {shell_cmd}"

    printable = " ".join(str(c) for c in cmd)
    log("cmd", printable)
    tail: list[str] = []
    with open(log_path, "w", buffering=1) if log_path else subprocess.DEVNULL as lf:
        proc = subprocess.Popen(shell_cmd, shell=True, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, bufsize=1,
                                errors="replace")
        assert proc.stdout is not None
        for line in proc.stdout:
            if log_path:
                lf.write(line)
            sys.stdout.write(line)
            sys.stdout.flush()
            tail.append(line.rstrip("\n"))
            if len(tail) > 30:
                tail.pop(0)
        rc = proc.wait()
    if rc != 0:
        if log_path:
            sys.stderr.write("\n".join(tail) + "\n")
        raise RuntimeError(f"command failed (exit {rc}): {printable}\nlog: {log_path}")


def stage_done(marker_dir: Path, stage: str, fingerprint: str | None = None) -> bool:
    """Check whether a stage is done. If fingerprint is given, the marker file name contains the fingerprint,
    so old markers are automatically invalidated after a config change."""
    if fingerprint:
        return (marker_dir / f"{stage}_{fingerprint}.done").exists()
    return (marker_dir / f"{stage}.done").exists()


def mark_done(marker_dir: Path, stage: str, fingerprint: str | None = None) -> None:
    marker_dir.mkdir(parents=True, exist_ok=True)
    if fingerprint:
        (marker_dir / f"{stage}_{fingerprint}.done").touch()
    else:
        (marker_dir / f"{stage}.done").touch()


def config_fingerprint(cfg: ProjectConfig, stage: str) -> str:
    """Generate an 8-char fingerprint from the config section for the stage; the fingerprint changes when the config changes, invalidating old markers."""
    import hashlib, json
    section_map = {
        "segment": "segmentation",
        "prepare": "preparation",
        "train": "training",
    }
    sec_name = section_map.get(stage, stage)
    sec = dict(cfg.sec(sec_name)) if hasattr(cfg, 'sec') else {}
    if stage == "prepare":
        # workers is only a performance parameter and does not affect artifacts, so it is excluded from the fingerprint
        sec.pop("workers", None)
    if stage == "train":
        # Resume / save strategy are execution options only and do not change training results, so they are excluded from the fingerprint
        sec.pop("ckpt_save", None)
        sec.pop("resume_from", None)
        # backbone normalization: repvgg is equivalent to "not written", so it is excluded from the fingerprint (avoids the GUI
        # filling in a default when saving settings and invalidating existing training markers); case differences should not produce different fingerprints.
        bb = str(sec.get("backbone") or "repvgg").strip().lower()
        if bb == "repvgg":
            sec.pop("backbone", None)
        elif "backbone" in sec:
            sec["backbone"] = bb
    data = {"ids": cfg.ids, "name": cfg.name, "sec": sec}
    if stage == "prepare":
        # A change in the training video set (adding/removing videos, changing frame directories) also requires rebuilding the dataset
        data["train_videos"] = [
            {"name": v.name, "frames": str(v.frames)} for v in cfg.train_videos
        ]
    raw = json.dumps(data, sort_keys=True, default=str)
    return hashlib.md5(raw.encode()).hexdigest()[:8]
