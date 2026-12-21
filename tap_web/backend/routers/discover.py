"""Browse video files / frame directory candidates on the server.

The web service runs on the server while the browser is local to the user, so an HTML
<input type=file> cannot POST tens of GB of video or hundreds of thousands of images.
Instead the backend "scans a set of whitelisted root directories" and the frontend
turns the candidates into dropdown selectors.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException

from .. import configs as _cfg

router = APIRouter()

# Extension whitelist (matched lowercase)
_FRAME_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
_VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v", ".mpg", ".mpeg", ".ts"}

# Root directories the user is allowed to pass (absolute paths); the default set is
# used when no root is given.
# System roots such as / /etc /usr /proc /sys are always forbidden, to prevent an
# accidental scan of hundreds of thousands of files from stalling the service.
_FORBIDDEN_ROOTS = {"/", "/etc", "/usr", "/usr/local", "/var", "/proc", "/sys", "/run",
                    "/boot", "/dev", "/srv", "/mnt"}

# Allowed whitelist prefixes: root must be one of them or a path beneath it
_ALLOWED_PREFIXES = [
    str(_cfg.DEFAULT_WORKSPACE.parent),   # repo root (both workspace and outputs live here)
    "/mnt/vdc1",                           # the most common data location on the server
    str(Path.home()),                      # user home
]


def _is_root_allowed(root: Path) -> bool:
    root = Path(root).resolve()
    s = str(root)
    if s in _FORBIDDEN_ROOTS:
        return False
    # Must start with one of the whitelist prefixes
    for pref in _ALLOWED_PREFIXES:
        if s == pref or s.startswith(pref + "/"):
            return True
    return False


def _default_roots() -> List[str]:
    """Default list of root directories to scan (must really exist and be accessible).

    Candidate scanning only recurses one subdirectory level, so the directories that
    actually hold data are listed rather than a big root like `/mnt/vdc1` -- otherwise
    the first level only contains user homes, and the frames/videos deeper inside them
    would be missed.
    """
    roots: List[str] = []
    # 1. Each project's data/ under the repo workspace (project-imported data)
    roots.append(str(_cfg.DEFAULT_WORKSPACE))
    # 2. Each project's segmentation/ under the repo outputs (segmentation artifacts contain frames)
    roots.append(str(_cfg.DEFAULT_WORKSPACE.parent / "outputs"))
    # 3. User home + common data directories under it
    for extra in [str(Path.home()), str(Path.home() / "data"),
                  str(Path.home() / "datasets")]:
        roots.append(extra)
    # 4. One level under /mnt/vdc1 (the most common data location on the server)
    if Path("/mnt/vdc1").is_dir():
        try:
            for e in os.listdir("/mnt/vdc1"):
                full = f"/mnt/vdc1/{e}"
                p = Path(full)
                if (p.is_dir() and not e.startswith(".")
                        and e not in ("lost+found", "lost")):
                    roots.append(full)
        except OSError:
            pass
    return list(dict.fromkeys(r for r in roots if Path(r).is_dir()))


def _scan(root: Path, kind: str) -> List[Dict[str, Any]]:
    """Scan one root directory for candidates.

    Recurses one subdirectory level:
      - subdirectory containing image suffixes -> kind='frames'
      - root directory directly containing video files -> kind='video'
    """
    out: List[Dict[str, Any]] = []
    root = Path(root)
    want_frames = kind in ("all", "frames")
    want_video = kind in ("all", "video")

    try:
        with os.scandir(root) as it:
            entries = list(it)
    except OSError as e:
        raise HTTPException(403, f"Cannot scan {root}: {e}")

    for e in entries:
        try:
            if e.is_dir(follow_symlinks=False):
                if want_frames:
                    has_img, n = _dir_has_frames(e)
                    if has_img:
                        st = e.stat(follow_symlinks=False)
                        out.append({
                            "path": e.path,
                            "name": e.name,
                            "kind": "frames",
                            "n_items": n,
                            "mtime": int(st.st_mtime),
                        })
            elif e.is_file(follow_symlinks=False):
                if want_video and Path(e.name).suffix.lower() in _VIDEO_EXTS:
                    st = e.stat(follow_symlinks=False)
                    out.append({
                        "path": e.path,
                        "name": e.name,
                        "kind": "video",
                        "n_items": 1,
                        "mtime": int(st.st_mtime),
                    })
        except OSError:
            continue
    # Frame directories first, videos after; within each, descending mtime (most recently used first)
    out.sort(key=lambda x: (0 if x["kind"] == "frames" else 1, -x["mtime"], x["name"]))
    return out


def _dir_has_frames(d: Path, max_probe: int = 32) -> tuple[bool, int]:
    """Check whether a directory contains image files.

    To avoid being blocked by huge directories (hundreds of thousands of frames), only
    max_probe entries are scanned.
    Returns (has images, rough count -- the actual file count, or 'large' when the scan was incomplete).
    """
    try:
        it = os.scandir(d)
    except OSError:
        return False, 0
    n = 0
    found = False
    with it:
        for i, e in enumerate(it):
            if i >= max_probe:
                return found, -1      # too many, that is enough
            if e.is_file(follow_symlinks=False) and Path(e.name).suffix.lower() in _FRAME_EXTS:
                found = True
            try:
                if e.is_file(follow_symlinks=False):
                    n += 1
            except OSError:
                pass
    return found, n


@router.get("/browse")
def browse(root: Optional[str] = None, kind: str = "all", project: Optional[str] = None):
    """List video files / frame directory candidates under a root directory.

    Query params:
      root:    absolute path. Optional; when given only this root is scanned (must be under a whitelist prefix).
      project: project name. Optional; when root is not given, the repo-level videos/
               inbox and that project's data/ directory are scanned by default
               (both created automatically if missing).
      kind:    all | frames | video. Default all.

      When neither root nor project is given, it falls back to the default set (workspace + /mnt/vdc1, etc.).

    Returns: { roots: [str], candidates: [{path, name, kind, n_items, mtime}] }
    """
    if kind not in ("all", "frames", "video"):
        raise HTTPException(400, f"kind must be all | frames | video, got {kind!r}")

    if root:
        r = Path(root)
        if not r.is_dir():
            raise HTTPException(404, f"Directory not found: {r}")
        if not _is_root_allowed(r):
            raise HTTPException(
                403,
                f"Refusing to scan {r}: must be under workspace or /mnt/vdc1, "
                "or edit ALLOWED_PREFIXES in tap_web/backend/routers/discover.py",
            )
        roots = [r]
    elif project:
        # Scan the shared repo-level videos/ inbox plus the project's data/ directory:
        # videos/ is where external video files are dropped (relative to the repo root),
        # data/ holds the frame folders extracted from them. Create both first so the
        # user has a clear landing spot.
        proj = _cfg.Workspace().get_project(project)
        inbox = _cfg.DEFAULT_WORKSPACE.parent / "videos"
        inbox.mkdir(parents=True, exist_ok=True)
        if proj is not None:
            proj.data.mkdir(parents=True, exist_ok=True)
            roots = [inbox, proj.data]
        else:
            roots = [inbox]
    else:
        roots = [Path(r) for r in _default_roots()]

    all_cands: List[Dict[str, Any]] = []
    used_roots: List[str] = []
    skipped: List[str] = []
    for r in roots:
        used_roots.append(str(r))
        try:
            all_cands.extend(_scan(r, kind))
        except HTTPException as e:
            skipped.append(f"{r}: {e.detail}")
        except Exception as e:
            skipped.append(f"{r}: {e}")
    # Deduplicate (duplicate entries across roots are rare, but be safe)
    seen = set()
    cands = []
    for c in all_cands:
        if c["path"] in seen:
            continue
        seen.add(c["path"])
        cands.append(c)
    result = {"roots": used_roots, "candidates": cands, "kind": kind}
    if skipped:
        result["skipped"] = skipped
    return result
