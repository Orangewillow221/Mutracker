"""通用工具：日志、子进程、断点标记。"""
from __future__ import annotations

import datetime as _dt
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Sequence


def log(stage: str, msg: str) -> None:
    ts = _dt.datetime.now().strftime("%H:%M:%S")
    print(f"[{ts}] [{stage}] {msg}", flush=True)


def run_cmd(cmd: Sequence[str], log_path: Path | None = None,
            env_extra: dict | None = None, cwd: Path | None = None) -> None:
    """运行子进程，捕获 stdout+stderr 到 log_path。

    使用 shell=True + env 前缀方式传递环境变量，
    避免 subprocess env= 在沙箱下 GPU 设备权限传递的问题。
    """
    import os
    log_path = Path(log_path) if log_path else None
    if log_path:
        log_path.parent.mkdir(parents=True, exist_ok=True)

    # 构建 shell 命令：env vars 作为前缀，确保 GPU 设备可见性正确传递
    parts = []
    if env_extra:
        for k, v in env_extra.items():
            parts.append(f"{k}={shlex.quote(str(v))}")
    for c in cmd:
        parts.append(shlex.quote(str(c)))
    shell_cmd = " ".join(parts)
    # cwd 需要在 shell 命令前 cd 进入
    if cwd:
        shell_cmd = f"cd {shlex.quote(str(cwd))} && {shell_cmd}"

    printable = " ".join(str(c) for c in cmd)
    log("cmd", printable)
    with open(log_path, "w") if log_path else subprocess.DEVNULL as lf:
        proc = subprocess.run(shell_cmd, shell=True, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT)
        out = proc.stdout.decode("utf-8", errors="replace") if proc.stdout else ""
        if log_path:
            lf.write(out)
        else:
            sys.stdout.write(out)
    if proc.returncode != 0:
        if log_path:
            tail = "\n".join(out.splitlines()[-30:])
            sys.stderr.write(tail + "\n")
        raise RuntimeError(f"命令失败 (exit {proc.returncode}): {printable}\n日志: {log_path}")


def stage_done(marker_dir: Path, stage: str, fingerprint: str | None = None) -> bool:
    """检查阶段是否已完成。若提供 fingerprint，标记文件名包含指纹，
    配置变更后旧标记自动失效。"""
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
    """根据阶段对应的 config 段生成 8 位指纹；配置变更时指纹变化，旧标记自动失效。"""
    import hashlib, json
    section_map = {
        "segment": "segmentation",
        "prepare": "preparation",
        "train": "training",
    }
    sec_name = section_map.get(stage, stage)
    sec = cfg.sec(sec_name) if hasattr(cfg, 'sec') else {}
    data = {"ids": cfg.ids, "name": cfg.name, "sec": sec}
    raw = json.dumps(data, sort_keys=True, default=str)
    return hashlib.md5(raw.encode()).hexdigest()[:8]
