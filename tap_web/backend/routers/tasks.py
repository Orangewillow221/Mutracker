"""Progress query for synchronous long tasks (anchor selection / video rendering / training curve parsing).

These operations do not go through the job queue, so the frontend polls here while
waiting for the HTTP response.
"""
from __future__ import annotations

from fastapi import APIRouter

from ..tasks import snapshot

router = APIRouter()


@router.get("/progress")
def task_progress(key: str):
    t = snapshot(key)
    if t is None:
        return {"key": key, "state": "unknown"}
    return t
