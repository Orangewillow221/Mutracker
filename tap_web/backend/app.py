"""FastAPI 应用入口。

职责：
- 实例化 FastAPI、挂载路由、serve 前端静态文件
- 提供 CLI main() 函数（被 __main__.py 调用）
- 暴露 create_app() 方便测试时单独拿 app 实例
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

# 确保 trackanypoint 仓库根在 sys.path
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


@asynccontextmanager
async def _lifespan(app: FastAPI):
    """启动时把仍在跑的 GPU 任务重新纳回内存并恢复监视（服务被重启后）。"""
    from . import monitor
    from .jobs import get_job_manager

    get_job_manager().recover_running()
    log = monitor.start()
    if log:
        print(f"[tap_web] memory log -> {log}")
    yield


def create_app() -> FastAPI:
    app = FastAPI(
        title="trackanypoint Web",
        description="Multi-object keypoint tracking — Web GUI",
        version="0.1.0",
        lifespan=_lifespan,
    )

    # CORS（开发期方便；生产可收紧）
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # 内存日志：重渲染 / 导入 / 长任务请求各记一行，便于把内存峰值归因到具体接口。
    # 周期快照由 monitor.start()（lifespan）负责，两者写同一个文件。
    _HEAVY = ("/seg_overlay/", "/seg_thumb/", "/render_video",
              "/download_zip", "/videos/import_file", "/auto_seed")

    @app.middleware("http")
    async def _mem_log(request, call_next):
        from . import monitor

        path = request.url.path
        heavy = any(k in path for k in _HEAVY)
        t0 = time.perf_counter()
        rss0 = monitor.self_rss_kb() if heavy else 0
        try:
            response = await call_next(request)
        except Exception:
            monitor.log_request(request.method, path, 500,
                                time.perf_counter() - t0, rss0 or None)
            raise
        dt = time.perf_counter() - t0
        if heavy or dt >= 2.0:
            monitor.log_request(request.method, path, response.status_code, dt, rss0 or None)
        return response

    # 引入路由
    from .routers import annotate, jobs, pipeline, projects, results, gpus, correct, tasks, discover
    app.include_router(tasks.router, prefix="/api/tasks", tags=["tasks"])
    app.include_router(projects.router, prefix="/api/projects", tags=["projects"])
    app.include_router(discover.router, prefix="/api/discover", tags=["discover"])
    app.include_router(annotate.router, prefix="/api/annotate", tags=["annotate"])
    app.include_router(jobs.router, prefix="/api/jobs", tags=["jobs"])
    app.include_router(pipeline.router, prefix="/api/pipeline", tags=["pipeline"])
    app.include_router(results.router, prefix="/api/results", tags=["results"])
    app.include_router(gpus.router, prefix="/api/gpus", tags=["gpus"])
    app.include_router(correct.router, prefix="/api/correct", tags=["correct"])

    # 健康检查
    @app.get("/api/health")
    def health():
        return {"status": "ok", "repo": str(_REPO_ROOT)}

    # 挂载前端静态文件（如果存在）
    _frontend_dist = Path(__file__).resolve().parent.parent / "frontend" / "dist"
    if (_frontend_dist / "index.html").is_file():
        if (_frontend_dist / "assets").is_dir():
            app.mount("/assets", StaticFiles(directory=_frontend_dist / "assets"), name="assets")

        @app.get("/{full_path:path}")
        async def serve_spa(full_path: str):
            """SPA fallback —— 非 API 路径返回前端页面。
            默认英文（index_en.html）；中文在 /index.html，页面内可切换并记住选择。
            HTML 返回加 no-cache，避免浏览器用旧版前端缓存。"""
            f = (_frontend_dist / full_path).resolve()
            # resolve 后必须仍在 dist 内，避免 ../ 绕过静态目录读到仓库其他文件
            if full_path and f.is_file() and f.is_relative_to(_frontend_dist.resolve()):
                r = FileResponse(f)
            else:
                r = FileResponse(_frontend_dist / "index_en.html")
            # HTML 强制不缓存，JS/CSS 可以缓存
            if full_path == "" or f.suffix.lower() in (".html", ".htm") or not full_path:
                r.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
            return r

    return app


def main() -> None:
    import uvicorn

    ap = argparse.ArgumentParser(description="trackanypoint Web GUI")
    ap.add_argument("--host", default=os.environ.get("TAP_WEB_HOST", "127.0.0.1"),
                    help="Bind address (default 127.0.0.1, SSH tunnel only; 0.0.0.0 exposes it on the LAN)")
    ap.add_argument("--port", type=int, default=int(os.environ.get("TAP_WEB_PORT", "8000")))
    ap.add_argument("--workspace", default=os.environ.get("TAP_WORKSPACE", None),
                    help="Workspace root directory (default <repo>/workspace)")
    args = ap.parse_args()

    # 把 workspace 路径注入到 config 模块
    from . import configs as _cfg
    if args.workspace:
        _cfg.DEFAULT_WORKSPACE = Path(args.workspace)

    print(f"[tap_web] repo={_REPO_ROOT}")
    print(f"[tap_web] workspace={_cfg.DEFAULT_WORKSPACE}")
    print(f"[tap_web] listening on http://{args.host}:{args.port}")
    uvicorn.run(create_app(), host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
