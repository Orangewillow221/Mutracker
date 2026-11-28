"""任务管理路由：提交、查询、取消、SSE 日志流。"""
from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse

from ..jobs import STAGES, get_job_manager, job_sse_stream

router = APIRouter()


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

    if not project:
        raise HTTPException(400, "project cannot be empty")
    if not stage or stage not in STAGES + ["all"]:
        raise HTTPException(400, f"stage must be one of {STAGES + ['all']}")

    jm = get_job_manager()
    if jm.active_for(project) is not None:
        raise HTTPException(409, f"{project} already has a queued/running job; cancel it or wait for it to finish")
    job = await jm.submit(project_name=project, stage=stage, gpus=gpus, only=only,
                          shared_template=shared_template)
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
