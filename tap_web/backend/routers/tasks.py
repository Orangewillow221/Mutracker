"""同步长任务进度查询（选锚 / 渲染视频 / 训练曲线解析）。

这些操作不走 Job 队列，前端在等待 HTTP 响应时轮询这里。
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
