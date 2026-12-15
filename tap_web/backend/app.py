"""FastAPI application entry point.

Responsibilities:
- Instantiate FastAPI, mount routers, serve frontend static files
- Provide the CLI main() function (called by __main__.py)
- Expose create_app() so tests can obtain an app instance directly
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

# Make sure the mutracker repo root is on sys.path
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


@asynccontextmanager
async def _lifespan(app: FastAPI):
    """On startup, re-adopt still-running GPU jobs into memory and resume monitoring (after a service restart)."""
    from . import monitor
    from .jobs import get_job_manager

    get_job_manager().recover_running()
    log = monitor.start()
    if log:
        print(f"[tap_web] memory log -> {log}")
    yield


def create_app() -> FastAPI:
    app = FastAPI(
        title="Mutracker Web",
        description="Multi-object keypoint tracking — Web GUI",
        version="0.1.0",
        lifespan=_lifespan,
    )

    # CORS (convenient during development; can be tightened in production)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Memory log: one line each for re-render / import / long-running requests, so
    # memory peaks can be attributed to a specific endpoint.
    # Periodic snapshots are handled by monitor.start() (lifespan); both write to
    # the same file.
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

    # Register routers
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

    # Health check
    @app.get("/api/health")
    def health():
        return {"status": "ok", "repo": str(_REPO_ROOT)}

    # Mount frontend static files (if present)
    _frontend_dist = Path(__file__).resolve().parent.parent / "frontend" / "dist"
    if (_frontend_dist / "index.html").is_file():
        if (_frontend_dist / "assets").is_dir():
            app.mount("/assets", StaticFiles(directory=_frontend_dist / "assets"), name="assets")

        @app.get("/{full_path:path}")
        async def serve_spa(full_path: str):
            """SPA fallback — serve the frontend page for non-API paths.
            Defaults to English (index_en.html); Chinese lives at /index.html, and the
            page can switch and remember the choice.
            HTML responses are no-cache to avoid the browser using a stale frontend."""
            f = (_frontend_dist / full_path).resolve()
            # After resolve it must still be inside dist, preventing ../ from escaping
            # the static directory and reading other repo files
            if full_path and f.is_file() and f.is_relative_to(_frontend_dist.resolve()):
                r = FileResponse(f)
            else:
                r = FileResponse(_frontend_dist / "index_en.html")
            # Force no caching for HTML; JS/CSS may be cached
            if full_path == "" or f.suffix.lower() in (".html", ".htm") or not full_path:
                r.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
            return r

    return app


def main() -> None:
    import uvicorn

    ap = argparse.ArgumentParser(description="Mutracker Web GUI")
    ap.add_argument("--host", default=os.environ.get("TAP_WEB_HOST", "127.0.0.1"),
                    help="Bind address (default 127.0.0.1, SSH tunnel only; 0.0.0.0 exposes it on the LAN)")
    ap.add_argument("--port", type=int, default=int(os.environ.get("TAP_WEB_PORT", "8000")))
    ap.add_argument("--workspace", default=os.environ.get("TAP_WORKSPACE", None),
                    help="Workspace root directory (default <repo>/workspace)")
    args = ap.parse_args()

    # Inject the workspace path into the config module
    from . import configs as _cfg
    if args.workspace:
        _cfg.DEFAULT_WORKSPACE = Path(args.workspace)

    print(f"[tap_web] repo={_REPO_ROOT}")
    print(f"[tap_web] workspace={_cfg.DEFAULT_WORKSPACE}")
    print(f"[tap_web] listening on http://{args.host}:{args.port}")
    uvicorn.run(create_app(), host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
