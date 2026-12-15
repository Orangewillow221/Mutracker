"""Job management routes: submit, query, cancel, SSE log stream."""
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
    """Input pre-validation: finish, before spawning the GPU subprocess, every check that can be done synchronously in the web service.

    The CLI entry run_pipeline.py:81 already calls ProjectConfig.validate_inputs, but
    the web side used to bypass it -- so the user saw "job submitted" and then waited
    5-10 idle seconds (subprocess start + torch import + CUDA init) before an error.
    Validation is moved up front here, so problems return HTTP 400 immediately
    without spawning.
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
        # Join multiple problems into a readable multi-line message, one [video] per line missing what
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
    """Submit a pipeline job.

    body:
      project:  str  project name (required)
      stage:    str  segment|prepare|train|infer|eval|all (required)
      gpus:     str  "0" or "0,1" (default "0")
      only:     str  optional, process only the named videos (has no effect on the train stage)
      shared_template: bool optional, infer with a single template (true) / multiple templates (false); auto-detected from annotations when absent
      resume:   str  optional, train resume weight source auto|best|last|off; project config used when absent
      finetune_epochs: int optional, train fine-tunes N epochs from this project's best ckpt;
                       mutually exclusive with resume; resume is ignored when fine-tuning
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

    # Input pre-validation: missing prompt_points / nonexistent frames dir / missing SAM3 ckpt ->
    # return HTTP 400 immediately without spawning a GPU subprocess (so the user does not idle for 5-10 seconds before the error)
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
    """SSE log stream. The frontend subscribes with EventSource('.../stream')."""
    jm = get_job_manager()
    if jm.get(job_id) is None:
        raise HTTPException(404, "job not found")
    return StreamingResponse(
        job_sse_stream(job_id),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
