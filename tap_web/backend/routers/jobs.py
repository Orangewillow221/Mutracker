"""任务管理路由：提交、查询、取消、SSE 日志流。"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse

from .. import configs as _cfg
from ..jobs import STAGES, get_job_manager, job_sse_stream

router = APIRouter()


def _parse_only(only: Optional[str]) -> Optional[set[str]]:
    if not only:
        return None
    parts = {p.strip() for p in only.split(",") if p.strip()}
    return parts or None


def _validate_before_submit(project: str, stage: str, only: Optional[str]) -> None:
    """前置输入校验：在 spawn GPU 子进程之前把能在 Web 同步完成的校验做完。

    CLI 入口 run_pipeline.py:81 已经会调 ProjectConfig.validate_inputs，
    但 Web 端原来直接绕过了——导致用户看到"任务已提交"后空转 5-10 秒
    （子进程启动 + torch import + CUDA init）才报错。这里把校验前置，
    有问题直接 HTTP 400 返回，不 spawn。
    """
    cfg_path = _cfg.DEFAULT_WORKSPACE / project / "project.yaml"
    if not cfg_path.is_file():
        raise HTTPException(404, f"Project not found: {project}")
    try:
        from tap.config import ProjectConfig
        pc = ProjectConfig.load(cfg_path)
    except Exception as e:
        raise HTTPException(400, f"Failed to parse project.yaml: {e}")
    stages = None if stage == "all" else [stage]
    problems = pc.validate_inputs(stages=stages, only=_parse_only(only))
    if problems:
        # 多个问题拼成可读的多行消息，每行一条 [视频] 缺什么
        raise HTTPException(400, "Input validation failed:\n" + "\n".join(problems))


@router.get("")
def list_jobs():
    jm = get_job_manager()
    jobs = jm.list()
    for j in jobs:
        jm.refresh_progress(j)
    return {"jobs": [j.to_dict() for j in jobs]}


@router.get("/{job_id}")
def get_job(job_id: str):
    jm = get_job_manager()
    j = jm.get(job_id)
    if j is None:
        raise HTTPException(404, "job not found")
    jm.refresh_progress(j)
    return j.to_dict()


@router.post("")
async def submit_job(body: dict):
    """提交一个 pipeline 任务。

    body:
      project:  str  项目名（必需）
      stage:    str  segment|prepare|train|infer|eval|all（必需）
      gpus:     str  "0" 或 "0,1"（默认 "0"）
      only:     str  可选，只处理某视频名（train 阶段无效）
      shared_template: bool 可选，infer 用单模板（true）/多模板（false）；缺省按标注自动判断
      resume:   str  可选，train 续训权重来源 auto|best|last|off；缺省用项目配置
      finetune_epochs: int 可选，train 从本项目 best ckpt 微调 N 轮；
                       与 resume 互斥，微调时忽略 resume
    """
    project = body.get("project")
    stage = body.get("stage")
    gpus = body.get("gpus", "0")
    only = body.get("only")
    if isinstance(only, (list, tuple)):
        only = ",".join(str(x).strip() for x in only if str(x).strip()) or None

    shared_template = None
    if "shared_template" in body and body["shared_template"] is not None:
        shared_template = "on" if bool(body["shared_template"]) else "off"

    resume = body.get("resume")
    if resume is not None:
        resume = str(resume).strip().lower()
        if resume not in ("auto", "best", "last", "off"):
            raise HTTPException(400, "resume must be one of auto/best/last/off")

    finetune_epochs = body.get("finetune_epochs")
    if finetune_epochs is not None:
        try:
            finetune_epochs = int(finetune_epochs)
        except (TypeError, ValueError):
            raise HTTPException(400, "finetune_epochs must be an integer")
        if finetune_epochs <= 0 or finetune_epochs > 1000:
            raise HTTPException(400, "finetune_epochs must be in 1..1000")
        if stage != "train":
            raise HTTPException(400, "finetune_epochs is only supported for stage=train")

    if not project:
        raise HTTPException(400, "project cannot be empty")
    if not stage or stage not in STAGES + ["all"]:
        raise HTTPException(400, f"stage must be one of {STAGES + ['all']}")

    jm = get_job_manager()
    if jm.active_for(project) is not None:
        raise HTTPException(409, f"{project} already has a queued/running job; cancel it or wait for it to finish")

    # 前置输入校验：缺 prompt_points / frames 目录不存在 / SAM3 ckpt 缺失 →
    # HTTP 400 立即返回，不 spawn GPU 子进程（避免用户空等 5-10 秒才报错）
    _validate_before_submit(project, stage, only)

    job = await jm.submit(project_name=project, stage=stage, gpus=gpus, only=only,
                          shared_template=shared_template, resume=resume,
                          finetune_epochs=finetune_epochs)
    return job.to_dict()


@router.post("/{job_id}/cancel")
async def cancel_job(job_id: str):
    jm = get_job_manager()
    ok = await jm.cancel(job_id)
    if not ok:
        raise HTTPException(404, "job not found")
    return {"ok": True}


@router.get("/{job_id}/stream")
def stream_job(job_id: str):
    """SSE 日志流。前端用 EventSource('.../stream') 订阅。"""
    jm = get_job_manager()
    if jm.get(job_id) is None:
        raise HTTPException(404, "job not found")
    return StreamingResponse(
        job_sse_stream(job_id),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
