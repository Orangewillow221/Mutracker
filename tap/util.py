"""通用工具：日志、子进程、断点标记。"""
from __future__ import annotations

import datetime as _dt
import json
import shlex
import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Sequence

if TYPE_CHECKING:          # 仅用于类型注解，避免 config → util 的循环导入
    from .config import ProjectConfig


def log(stage: str, msg: str) -> None:
    ts = _dt.datetime.now().strftime("%H:%M:%S")
    print(f"[{ts}] [{stage}] {msg}", flush=True)


def gui_notice(code: str, key: str, **params) -> None:
    """给 Web Job 发一条可去重的自动处理通知；原日志仍保留在任务日志文件中。"""
    payload = {"code": code, "key": key, **params}
    print(f"[gui-notice] {json.dumps(payload, ensure_ascii=False, sort_keys=True)}", flush=True)


def parse_only(only) -> set[str] | None:
    """把 --only 归一化成视频名集合：支持 "a" / "a,b" / ["a","b"] / None。

    None 或空集合表示「全部视频」，调用方据此决定是否跳过整个阶段。
    """
    if not only:
        return None
    names = only.split(",") if isinstance(only, str) else [str(x) for x in only]
    names = [x.strip() for x in names if x and x.strip()]
    return set(names) or None


def run_cmd(cmd: Sequence[str], log_path: Path | None = None,
            env_extra: dict | None = None, cwd: Path | None = None) -> None:
    """运行子进程，**实时**把 stdout+stderr 同时写到 log_path 和当前 stdout。

    使用 shell=True + env 前缀方式传递环境变量，
    避免 subprocess env= 在沙箱下 GPU 设备权限传递的问题。
    必须流式读取：分割/推理动辄几十分钟，憋到结束才输出的话
    GUI 上既看不到日志也无法估算进度。
    """
    import os
    log_path = Path(log_path) if log_path else None
    if log_path:
        log_path.parent.mkdir(parents=True, exist_ok=True)

    # 构建 shell 命令：env vars 作为前缀，确保 GPU 设备可见性正确传递
    parts = []
    envs = {"PYTHONUNBUFFERED": "1"}
    if env_extra:
        envs.update({k: str(v) for k, v in env_extra.items()})
    for k, v in envs.items():
        parts.append(f"{k}={shlex.quote(str(v))}")
    for c in cmd:
        parts.append(shlex.quote(str(c)))
    shell_cmd = " ".join(parts)
    # cwd 需要在 shell 命令前 cd 进入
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
    sec = dict(cfg.sec(sec_name)) if hasattr(cfg, 'sec') else {}
    if stage == "prepare":
        # workers 只是性能参数，不影响产物，不参与指纹
        sec.pop("workers", None)
    if stage == "train":
        # 续训 / 保存策略只是执行选项，不改变训练结果，不参与指纹
        sec.pop("ckpt_save", None)
        sec.pop("resume_from", None)
        # backbone 归一化：repvgg 与「不写」等价，不参与指纹（避免 GUI 保存设置
        # 时补上默认值让已有训练标记失效）；大小写差异也不该产生不同指纹。
        bb = str(sec.get("backbone") or "repvgg").strip().lower()
        if bb == "repvgg":
            sec.pop("backbone", None)
        elif "backbone" in sec:
            sec["backbone"] = bb
    data = {"ids": cfg.ids, "name": cfg.name, "sec": sec}
    if stage == "prepare":
        # 训练视频集合变化（增删视频、换帧目录）也要重建数据集
        data["train_videos"] = [
            {"name": v.name, "frames": str(v.frames)} for v in cfg.train_videos
        ]
    raw = json.dumps(data, sort_keys=True, default=str)
    return hashlib.md5(raw.encode()).hexdigest()[:8]
