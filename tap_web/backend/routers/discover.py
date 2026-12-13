"""浏览服务器上的视频文件 / 帧目录候选。

Web 服务跑在服务器上、浏览器在用户本地，没法用 HTML <input type=file> 把几十 GB 的视频
或几十万张图片 POST 过来。让后端"扫描一组白名单根目录"，前端把候选做成下拉选择器。
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException

from .. import configs as _cfg

router = APIRouter()

# 扩展名白名单（小写匹配）
_FRAME_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
_VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v", ".mpg", ".mpeg", ".ts"}

# 允许用户传的根目录（绝对路径）；没传 root 时用默认集合。
# 系统根 / /etc /usr /proc /sys 等一律禁止——防止意外扫几十万文件卡住服务。
_FORBIDDEN_ROOTS = {"/", "/etc", "/usr", "/usr/local", "/var", "/proc", "/sys", "/run",
                    "/boot", "/dev", "/srv", "/mnt"}

# 允许的白名单前缀：root 必须是其中之一或其子路径
_ALLOWED_PREFIXES = [
    str(_cfg.DEFAULT_WORKSPACE.parent),   # 仓库根（workspace 和 outputs 都在这）
    "/mnt/vdc1",                           # 服务器上最常放数据的位置
    str(Path.home()),                      # 用户 home
]


def _is_root_allowed(root: Path) -> bool:
    root = Path(root).resolve()
    s = str(root)
    if s in _FORBIDDEN_ROOTS:
        return False
    # 必须以某个白名单前缀开头
    for pref in _ALLOWED_PREFIXES:
        if s == pref or s.startswith(pref + "/"):
            return True
    return False


def _default_roots() -> List[str]:
    """默认扫描的根目录列表（必须是真实存在且可访问的）。

    候选扫描只递归一层子目录，所以把真正会放数据的目录列出来，
    而不是扫 `/mnt/vdc1` 这样的大根——否则第一层子目录里只有用户 home，
    里面再深层的帧/视频都被漏掉。
    """
    roots: List[str] = []
    # 1. 仓库 workspace 下各项目的 data/（项目自带的导入）
    roots.append(str(_cfg.DEFAULT_WORKSPACE))
    # 2. 仓库 outputs 下各项目的 segmentation/（分割产物里就有帧）
    roots.append(str(_cfg.DEFAULT_WORKSPACE.parent / "outputs"))
    # 3. 用户 home + 其下常见数据目录
    for extra in [str(Path.home()), str(Path.home() / "data"),
                  str(Path.home() / "datasets")]:
        roots.append(extra)
    # 4. /mnt/vdc1 下一级（服务器上最常放数据的位置）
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
    """扫一个根目录下的候选。

    递归一层子目录：
      - 子目录内含图片后缀 → kind='frames'
      - 根目录直接含视频文件 → kind='video'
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
    # 帧目录在前、视频在后；同名按 mtime 降序（最近用过的排前面）
    out.sort(key=lambda x: (0 if x["kind"] == "frames" else 1, -x["mtime"], x["name"]))
    return out


def _dir_has_frames(d: Path, max_probe: int = 32) -> tuple[bool, int]:
    """判断一个目录里是否有图片文件。

    为了不被超大目录（几十万帧）卡主：只扫 max_probe 个条目。
    返回 (有图片, 粗略计数——实际文件数，扫不全就返回 'large')。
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
                return found, -1      # 太多了，够了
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
    """列出某根目录下的视频文件 / 帧目录候选。

    Query params:
      root:    绝对路径。可选；传了就只扫这个根（需在白名单前缀下）。
      project: 项目名。可选；未传 root 时默认扫该项目的 data/ 目录
               （约定放视频 / 帧文件夹的位置，不存在会自动创建）。
      kind:    all | frames | video。默认 all。

      root 和 project 都没传时，回退到默认集合（工作区 + /mnt/vdc1 等）。

    返回：{ roots: [str], candidates: [{path, name, kind, n_items, mtime}] }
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
        # 默认扫当前项目的 data/ 目录（放视频 / 帧文件夹的约定位置），
        # 避免扫整个 workspace 或 /mnt 这种大根。不存在就先建好，给用户一个明确落点。
        proj = _cfg.Workspace().get_project(project)
        if proj is not None:
            proj.data.mkdir(parents=True, exist_ok=True)
            roots = [proj.data]
        else:
            roots = [Path(r) for r in _default_roots()]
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
    # 去重（不同根下重复条目罕见，但保险）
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
