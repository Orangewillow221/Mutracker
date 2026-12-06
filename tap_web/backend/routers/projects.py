"""项目管理路由：CRUD + 视频导入 + project.yaml 读写。"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import cv2
import yaml
from fastapi import APIRouter, HTTPException

from ..configs import Workspace, write_default_project_yaml
from ..jobs import get_job_manager
from ..tasks import finish as finish_task
from ..tasks import start as start_task
from ..tasks import update as update_task

router = APIRouter()

_REPO_ROOT = Path(__file__).resolve().parents[3]
_IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def _convert_frames_to_png(src: Path, dst: Path,
                           on_progress=None) -> tuple[int, int]:
    """把帧目录里的 jpg/jpeg 等统一转成 PNG，返回 (成功数, 源图片数)。

    GUI 的帧图片接口按文件名返回，PNG 能避免 jpg MIME/扩展名带来的兼容问题；
    转换后的帧落到项目自己的 data/<video>/frames，后续分割/渲染都按 PNG 处理。
    """
    files = sorted(f for f in src.iterdir()
                   if f.is_file() and f.suffix.lower() in _IMG_EXTS)
    dst.mkdir(parents=True, exist_ok=True)
    n_ok = 0
    used: set[str] = set()
    total = len(files)
    for idx, f in enumerate(files, 1):
        img = cv2.imread(str(f), cv2.IMREAD_UNCHANGED)
        if img is None:
            continue
        out = dst / f"{f.stem}.png"
        if out.name in used:
            k = 1
            while (dst / f"{f.stem}_{k}.png").name in used:
                k += 1
            out = dst / f"{f.stem}_{k}.png"
        used.add(out.name)
        if cv2.imwrite(str(out), img):
            n_ok += 1
        if on_progress is not None:
            on_progress(idx, total)
    return n_ok, total


def _probe_duration(src: Path) -> float:
    """视频时长（秒）；拿不到返回 0。"""
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "csv=p=0", str(src)],
            capture_output=True, text=True, timeout=60,
        )
        return float((out.stdout or "0").strip() or 0)
    except Exception:
        return 0.0


def _default_extract_workers() -> int:
    return max(1, min(8, (os.cpu_count() or 4) // 2))


def _probe_video_info(src: Path) -> dict:
    """分辨率 / 帧率 / 时长，用于估算抽帧产物大小；拿不到时返回空值。"""
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=width,height,avg_frame_rate",
             "-show_entries", "format=duration", "-of", "json", str(src)],
            capture_output=True, text=True, timeout=60,
        )
        data = json.loads(out.stdout or "{}")
        st = (data.get("streams") or [{}])[0]
        num, _, den = str(st.get("avg_frame_rate") or "0/1").partition("/")
        fps = float(num) / float(den) if float(den or 0) else 0.0
        return {
            "duration": float((data.get("format") or {}).get("duration") or 0),
            "width": int(st.get("width") or 0),
            "height": int(st.get("height") or 0),
            "fps": fps,
        }
    except Exception:
        return {"duration": 0.0, "width": 0, "height": 0, "fps": 0.0}


def _ensure_extract_space(frames_dir: Path, info: dict, fps_override) -> None:
    """抽帧前按 帧数 × 单帧 PNG 大小 估算所需空间，不足则直接报错。

    实测 2048×1536 的帧约 1.5 MB/张（≈0.5 字节/像素），再留 10% 余量。
    盘写满后 ffmpeg 和服务都会写失败，表现为整个 GUI 卡死，所以必须在开跑前拦截。
    """
    duration = float(info.get("duration") or 0)
    w, h = int(info.get("width") or 0), int(info.get("height") or 0)
    try:
        fps = float(fps_override) if fps_override else float(info.get("fps") or 0)
    except (TypeError, ValueError):
        fps = float(info.get("fps") or 0)
    if duration <= 0 or fps <= 0 or w <= 0 or h <= 0:
        return  # 探测失败时不阻断导入

    n_est = duration * fps
    bytes_per_frame = w * h * 0.5
    need = n_est * bytes_per_frame * 1.1
    reserve = 5 * 2**30  # 至少给系统和其他任务留 5 GiB，避免直接顶满
    try:
        free = shutil.disk_usage(frames_dir.parent).free
    except OSError:
        return
    if free < need + reserve:
        raise HTTPException(
            507,
            f"Not enough disk space for frame extraction: about {n_est:.0f} frames × "
            f"{bytes_per_frame / 1e6:.1f} MB ≈ {need / 2**30:.1f} GiB required, "
            f"plus {reserve / 2**30:.0f} GiB reserve, but only {free / 2**30:.1f} GiB free "
            f"under {frames_dir.parent}. Free some space, or import a shorter "
            f"video/segment (e.g. a split part).",
        )


def _extract_frames(src: Path, frames_dir: Path, fps, workers: int, timeout: int) -> None:
    """把视频抽帧成 frames_dir/%05d.png。

    PNG 编码是 CPU 瓶颈，长视频按时间切成 N 段并行编码（实测 2048x1536 上约 5x），
    各段写入临时目录后按段序重排成连续编号，保证帧序与视频一致。
    """
    vf = ["-vf", f"fps={fps}"] if fps else []
    n = int(workers or 0) or _default_extract_workers()
    dur = _probe_duration(src)

    if n <= 1 or dur <= 5:
        cmd = ["ffmpeg", "-y", "-threads", "0", "-i", str(src)] + vf + [str(frames_dir / "%05d.png")]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        if proc.returncode != 0:
            raise HTTPException(500, f"ffmpeg failed: {proc.stderr[-500:]}")
        return

    part_root = frames_dir.parent / f".parts_{frames_dir.name}"
    shutil.rmtree(part_root, ignore_errors=True)
    procs, dirs = [], []
    try:
        for i in range(n):
            d = part_root / f"{i:02d}"
            d.mkdir(parents=True, exist_ok=True)
            s = dur * i / n
            t = dur / n if i < n - 1 else dur - s
            cmd = ["ffmpeg", "-y", "-threads", "0",
                   "-ss", f"{s:.3f}", "-t", f"{t:.3f}", "-i", str(src)] + vf \
                  + [str(d / "%05d.png")]
            procs.append(subprocess.Popen(cmd, stdout=subprocess.DEVNULL,
                                          stderr=subprocess.PIPE, text=True))
            dirs.append(d)

        errs = []
        for p in procs:
            try:
                _, err = p.communicate(timeout=timeout)
            except subprocess.TimeoutExpired:
                p.kill()
                raise HTTPException(504, "ffmpeg frame extraction timed out (1h)")
            if p.returncode != 0:
                errs.append((err or "")[-300:])
        if errs:
            raise HTTPException(500, "ffmpeg failed: " + errs[0])

        counter = 1
        for d in dirs:
            for f in sorted(d.glob("*.png")):
                f.rename(frames_dir / f"{counter:05d}.png")
                counter += 1
    finally:
        shutil.rmtree(part_root, ignore_errors=True)


def _get_workspace() -> Workspace:
    # 从 app.configs 拿默认 workspace（app.main() 可能已注入自定义路径）
    from .. import configs as _cfg
    return Workspace(_cfg.DEFAULT_WORKSPACE)


# 已知的「匹配方式」名（inference.model_config 的合法取值）。
_KNOWN_MODEL_CONFIGS = ("eloftr_full_sparse", "eloftr_full")


def _detect_model_config(ckpt: Path) -> str | None:
    """从训练目录名推断 ckpt 用的匹配方式。

    ckpt 一般在 logs/tb_logs/<exp>/version_N/checkpoints/*.ckpt，
    其中 exp 为数据集名（原版）或 <数据集名>_<model_config>（加速版）。
    推断不出来时返回 None（保持项目现有配置）。
    """
    parts = ckpt.parts
    exp = ""
    if "tb_logs" in parts:
        i = parts.index("tb_logs")
        if i + 1 < len(parts):
            exp = parts[i + 1]
    for mc in _KNOWN_MODEL_CONFIGS:
        if exp == mc or exp.endswith("_" + mc):
            return mc
    return None


def _ckpt_candidates(project: str) -> list[dict]:
    """扫描工作仓库下已有的训练 ckpt，供前端「扫描…」选择。"""
    from ..project_paths import load_project

    ref = load_project(project)
    root = ref.repo / "logs" / "tb_logs"
    out: list[dict] = []
    if not root.is_dir():
        return out
    for p in root.glob("*/version_*/checkpoints/*.ckpt"):
        try:
            st = p.stat()
        except OSError:
            continue
        out.append({
            "path": str(p),
            "name": p.name,
            "exp": p.parents[2].name,
            "version": p.parent.parent.name,
            "size_mb": round(st.st_size / 1e6, 1),
            "mtime": int(st.st_mtime),
            # 当前项目配置对应的实验目录优先展示
            "_pref": 0 if p.parents[2].name == ref.log_dir.name else 1,
        })
    out.sort(key=lambda c: (c["_pref"], -c["mtime"]))
    for c in out:
        c.pop("_pref", None)
    return out[:300]


@router.get("")
def list_projects():
    ws = _get_workspace()
    names = ws.list_projects()
    out = []
    for n in names:
        paths = ws.get_project(n)
        assert paths is not None
        cfg = yaml.safe_load(paths.cfg.read_text()) or {}
        ds = cfg.get("dataset", {})
        # 统一视频列表：优先 videos；旧 yaml 只有 train+test 时合并
        videos = ds.get("videos") or ds.get("train_videos", []) + ds.get("test_videos", [])
        n_frames_total = 0
        for v in videos:
            f = v.get("frames", "")
            if Path(f).is_dir():
                n_frames_total += len(list(Path(f).iterdir()))
        out.append({
            "name": n,
            "root": str(paths.root),
            "videos": len(videos),
            "n_frames_total": n_frames_total,
            "ids": ds.get("ids", []),
        })
    return {"projects": out}


@router.post("")
def create_project(body: dict):
    name = body.get("name", "").strip()
    if not name:
        raise HTTPException(400, "name cannot be empty")
    # 创建时只建一个占位 ID；实际个体数在标注页增删（保存会写回 dataset.ids）
    ids = body.get("ids") or [1]
    ws = _get_workspace()
    try:
        paths = ws.create_project(name)
    except FileExistsError as e:
        raise HTTPException(409, str(e))
    write_default_project_yaml(paths, name=name, ids=ids)
    return {"ok": True, "root": str(paths.root)}


@router.get("/{name}")
def get_project(name: str):
    ws = _get_workspace()
    paths = ws.get_project(name)
    if paths is None:
        raise HTTPException(404, f"Project not found: {name}")
    cfg = yaml.safe_load(paths.cfg.read_text()) or {}
    # 把路径转成可序列化字符串
    return {
        "name": name,
        "root": str(paths.root),
        "cfg_path": str(paths.cfg),
        "raw": cfg,
    }


@router.put("/{name}/config")
def update_project_config(name: str, body: dict):
    """整块覆盖 project.yaml。"""
    ws = _get_workspace()
    paths = ws.get_project(name)
    if paths is None:
        raise HTTPException(404, f"Project not found: {name}")
    paths.cfg.write_text(yaml.safe_dump(body, allow_unicode=True, sort_keys=False))
    return {"ok": True}


def _tree_size(p: Path) -> int:
    if p.is_file():
        try:
            return p.stat().st_size
        except OSError:
            return 0
    total = 0
    for f in p.rglob("*"):
        if f.is_file():
            try:
                total += f.stat().st_size
            except OSError:
                pass
    return total


# 训练日志目录的后缀：variant = "" 或 "_" + model_config（含 backbone 变体）
_LOG_VARIANTS = ("", "_eloftr_full", "_eloftr_full_sparse",
                 "_eloftr_full_sparse_hrnet", "_eloftr_hrnet_pretrained")


@router.delete("/{name}")
def delete_project(name: str):
    """删除整个项目：workspace 项目目录 + 仓库侧产物。

    外部引用的原始帧目录与外部 ckpt 不在这些路径内，不会被删除。
    """
    ws = _get_workspace()
    paths = ws.get_project(name)
    if paths is None:
        raise HTTPException(404, f"Project not found: {name}")

    active = get_job_manager().active_for(name)
    if active is not None:
        raise HTTPException(
            409, f"A job is running ({active.id} / {active.stage}); cancel it or wait for it to finish")

    raw = yaml.safe_load(paths.cfg.read_text(encoding="utf-8")) or {}
    pname = str((raw.get("dataset") or {}).get("name") or name)
    if pname in (".", "..") or "/" in pname or "\\" in pname:
        raise HTTPException(400, f"Invalid project name: {pname}")

    web = raw.get("web") or {}
    repo = Path(str(web.get("repo_root") or _REPO_ROOT)).expanduser()
    repo = (paths.cfg.parent / repo).resolve() if not repo.is_absolute() else repo.resolve()

    targets = [paths.root,
               repo / "outputs" / pname,
               repo / "configs" / "data" / f"generated_{pname}.py"]
    targets += [repo / "logs" / "tb_logs" / f"{pname}{s}" for s in _LOG_VARIANTS]

    ws_root = ws.root.resolve()
    allowed = (ws_root, repo)
    deleted: list[str] = []
    freed = 0
    for p in targets:
        if not p.exists():
            continue
        rp = p.resolve()
        # 只允许删 workspace 根或工作仓库根之下的路径，且不能是根本身
        if rp in allowed or not any(root in rp.parents for root in allowed):
            raise HTTPException(500, f"Refusing to delete path outside project: {rp}")
        freed += _tree_size(rp)
        if rp.is_dir():
            shutil.rmtree(rp)
        else:
            rp.unlink()
        deleted.append(str(rp))

    return {"ok": True, "deleted": deleted, "freed_mb": round(freed / 1e6, 1)}


@router.post("/{name}/videos")
def import_video(name: str, body: dict):
    """把一段视频/帧目录加入项目。

    body:
      source_frames:  绝对路径，帧目录（必需）
      role:           train | test
      video_name:     视频短名（可选，默认用目录名）
      prompt_points:  绝对路径（train 必需）
      anchor_points:  绝对路径（test 必需）
      anchor_frame:   int（默认 0）
      gt:             测试视频 GT CSV（可选）
    """
    ws = _get_workspace()
    paths = ws.get_project(name)
    if paths is None:
        raise HTTPException(404, f"Project not found: {name}")

    src = Path(body.get("source_frames", ""))
    role = body.get("role", "test")
    video_name = body.get("video_name") or src.name

    if not src.is_dir():
        raise HTTPException(400, f"source_frames is not a directory: {src}")
    if role not in ("train", "test"):
        raise HTTPException(400, "role must be train or test")
    if not re.fullmatch(r"[\w\-.]+", video_name):
        raise HTTPException(400, f"video_name contains invalid characters: {video_name}")

    cfg = yaml.safe_load(paths.cfg.read_text()) or {}
    videos_key = f"{role}_videos"
    cfg.setdefault("dataset", {}).setdefault(videos_key, [])

    entry: dict = {
        "name": video_name,
        "frames": str(src),  # GUI 模式用绝对路径，避免相对解析歧义
    }
    # 标注文件路径：无论 train/test 都预填，文件由「标注」页保存时创建。
    # 不校验存在性，否则新加的视频无法先建条目再标注。
    pp = body.get("prompt_points") or str(
        paths.annotations / f"{role}_{video_name}_prompt_points.json")
    ap = body.get("anchor_points") or str(
        paths.annotations / f"{role}_{video_name}_anchor_points.json")
    entry["prompt_points"] = str(pp)
    entry["anchor_points"] = str(ap)
    if body.get("anchor_frame") is not None:
        entry["anchor_frame"] = int(body["anchor_frame"])
    if body.get("gt"):
        gt = Path(body["gt"])
        if not gt.exists():
            raise HTTPException(400, f"gt does not exist: {gt}")
        entry["gt"] = str(gt)

    # 检查重名
    existing_names = [v.get("name") for v in cfg["dataset"][videos_key]]
    if video_name in existing_names:
        raise HTTPException(409, f"{role} already has a video with this name: {video_name}")

    # JPG/JPEG 帧目录：自动转成项目内的 PNG 目录，避免浏览器/下游按扩展名处理时出问题
    dst_frames = paths.data / video_name / "frames"
    img_files = [f for f in src.iterdir()
                 if f.is_file() and f.suffix.lower() in _IMG_EXTS]
    progress_key = str(body.get("progress_key") or "").strip()[:200]
    if progress_key:
        start_task(progress_key, label="Preparing…", total=max(1, len(img_files)))
    try:
        if src.resolve() != dst_frames.resolve():
            if any(f.suffix.lower() != ".png" for f in img_files):
                dst_frames.mkdir(parents=True, exist_ok=True)
                n_png = sum(1 for _ in dst_frames.glob("*.png"))
                if n_png < len(img_files):
                    free = shutil.disk_usage(dst_frames).free
                    if free < len(img_files) * 800_000:
                        raise HTTPException(
                            500,
                            f"Not enough disk space to convert {len(img_files)} frames to PNG "
                            f"(free {free / 1e9:.1f} GB)")

                    def _on_png_progress(cur: int, total: int) -> None:
                        if progress_key:
                            update_task(progress_key, cur=cur, total=total,
                                        label=f"PNG {cur}/{total}")

                    n_ok, _ = _convert_frames_to_png(src, dst_frames, _on_png_progress)
                    if n_ok == 0:
                        raise HTTPException(500, f"failed to convert frames to PNG: {src}")
                src = dst_frames
                entry["frames"] = str(src)

        if progress_key:
            update_task(progress_key, label="Saving…")
        cfg["dataset"][videos_key].append(entry)
        paths.cfg.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False))
        if progress_key:
            finish_task(progress_key, ok=True, label="Done")
        return {"ok": True, "video": entry}
    except Exception as e:
        if progress_key:
            finish_task(progress_key, ok=False, error=str(e))
        raise


@router.delete("/{name}/videos/{role}/{video_name}")
def remove_video(name: str, role: str, video_name: str):
    ws = _get_workspace()
    paths = ws.get_project(name)
    if paths is None:
        raise HTTPException(404, f"Project not found: {name}")
    cfg = yaml.safe_load(paths.cfg.read_text()) or {}
    videos = cfg.get("dataset", {}).get(f"{role}_videos", [])
    before = len(videos)
    videos = [v for v in videos if v.get("name") != video_name]
    if len(videos) == before:
        raise HTTPException(404, f"Not found: {role}/{video_name}")
    cfg["dataset"][f"{role}_videos"] = videos
    paths.cfg.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False))
    return {"ok": True}


@router.post("/{name}/videos/import_file")
def import_video_file(name: str, body: dict):
    """从视频文件抽帧并加入项目。

    body:
      video_path:  绝对路径，视频文件（mp4/avi/...，必需）
      role:        train | test
      video_name:  视频短名（可选，默认用文件名去后缀）
      fps:         抽帧帧率（可选，默认原始帧率）

    帧落到 <workspace>/<project>/data/<video_name>/frames/%05d.png，
    已存在非空帧目录时跳过抽帧直接登记。
    """
    ws = _get_workspace()
    paths = ws.get_project(name)
    if paths is None:
        raise HTTPException(404, f"Project not found: {name}")

    src = Path(body.get("video_path", ""))
    role = body.get("role", "test")
    if not src.is_file():
        raise HTTPException(400, f"video_path is not a file: {src}")
    if role not in ("train", "test"):
        raise HTTPException(400, "role must be train or test")

    video_name = body.get("video_name") or src.stem
    if not re.fullmatch(r"[\w\-.]+", video_name):
        raise HTTPException(400, f"video_name contains invalid characters: {video_name}")

    frames_dir = paths.data / video_name / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    n_frames = sum(1 for _ in frames_dir.glob("*.png"))

    if n_frames == 0:
        # 先按分辨率/帧数估算产物大小，空间不足直接拒绝，避免写满盘导致服务不可用
        _ensure_extract_space(frames_dir, _probe_video_info(src), body.get("fps"))
        _extract_frames(src, frames_dir, body.get("fps"),
                        int(body.get("workers") or 0), timeout=3600)
        n_frames = sum(1 for _ in frames_dir.glob("*.png"))
        if n_frames == 0:
            raise HTTPException(500, "ffmpeg finished but produced no frames")

    # 复用 import_video 的登记逻辑
    return import_video(name, {
        "source_frames": str(frames_dir),
        "role": role,
        "video_name": video_name,
        "gt": body.get("gt"),
    }) | {"n_frames": n_frames}


@router.get("/{name}/ckpt/candidates")
def list_ckpt_candidates(name: str):
    """列出工作仓库里已有的训练 ckpt，并把项目当前推理 ckpt 一并回给前端。"""
    from ..project_paths import load_project

    ws = _get_workspace()
    paths = ws.get_project(name)
    if paths is None:
        raise HTTPException(404, f"Project not found: {name}")
    ref = load_project(name)
    cfg = yaml.safe_load(paths.cfg.read_text()) or {}
    ic = cfg.get("inference") or {}
    spec = str(ic.get("ckpt") or "best").strip()
    cur = None if spec == "best" else str(ref.resolve(spec))
    return {
        "ckpt": spec,
        "ckpt_path": cur,
        "exists": bool(cur and Path(cur).is_file()),
        "candidates": _ckpt_candidates(name),
    }


@router.post("/{name}/ckpt/import")
def import_ckpt(name: str, body: dict):
    """导入已有 ckpt：写入 inference.ckpt，推理时直接用它，无需先训练。

    body:
      ckpt_path:    绝对路径（必需；相对路径按工作仓库根解析）
      model_config: auto（按训练目录名推断，缺省）| eloftr_full | eloftr_full_sparse
                    | inherit（清空推理覆盖，跟随 training.model_config）

    只改 project.yaml 的两个字段，不复制、不移动 ckpt 文件。
    """
    from ..project_paths import load_project

    ws = _get_workspace()
    paths = ws.get_project(name)
    if paths is None:
        raise HTTPException(404, f"Project not found: {name}")

    raw_path = str(body.get("ckpt_path") or "").strip()
    if not raw_path:
        raise HTTPException(400, "ckpt_path cannot be empty")
    ref = load_project(name)
    p = Path(raw_path).expanduser()
    if not p.is_absolute():
        p = ref.resolve(raw_path)
    p = p.resolve()
    if not p.is_file():
        raise HTTPException(400, f"ckpt file not found: {p}")
    if p.suffix.lower() != ".ckpt":
        raise HTTPException(400, f"not a .ckpt file: {p}")
    try:
        size = p.stat().st_size
    except OSError as e:
        raise HTTPException(400, f"cannot stat ckpt: {e}")
    if size <= 0:
        raise HTTPException(400, f"ckpt file is empty: {p}")

    mode = str(body.get("model_config") or "auto").strip().lower()
    cfg = yaml.safe_load(paths.cfg.read_text()) or {}
    inf = cfg.setdefault("inference", {})
    inf["ckpt"] = str(p)

    if mode in ("", "auto"):
        detected = _detect_model_config(p)
        if detected:
            inf["model_config"] = detected
        # 推断不出来就保持原有配置（不影响已有可用的设置）
    elif mode == "inherit":
        inf["model_config"] = None
    elif mode in _KNOWN_MODEL_CONFIGS:
        inf["model_config"] = mode
    else:
        raise HTTPException(
            400, f"model_config must be auto | inherit | {' | '.join(_KNOWN_MODEL_CONFIGS)}, got {mode!r}")

    paths.cfg.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False),
                         encoding="utf-8")
    return {
        "ok": True,
        "ckpt": str(p),
        "size_mb": round(size / 1e6, 1),
        "model_config": inf.get("model_config"),
        "skip_train": True,
    }
