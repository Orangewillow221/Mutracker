"""Stage 3: EloFTR 训练（质心点增广默认关闭）。"""
from __future__ import annotations

import sys
from pathlib import Path

from ..config import ProjectConfig
from ..util import log, run_cmd, stage_done, mark_done, config_fingerprint

REPO = Path(__file__).resolve().parents[2]


def run(cfg: ProjectConfig, gpus: str = "0", finetune_epochs: int | None = None) -> None:
    markers = cfg.out_root() / ".markers"
    fp = config_fingerprint(cfg, "train")
    tcfg = cfg.sec("training")
    model_cfg = cfg.model_config()   # 匹配方式 × backbone，空值回退默认
    # 微调：从本项目 best ckpt 做 weights-only 初始化，跑固定轮数、关闭 warmup。
    # 与续训互斥（续训恢复 epoch/优化器，max_epochs 是绝对值，无法只跑 20 轮）。
    finetune_epochs = int(finetune_epochs) if finetune_epochs else None
    resume_path = None
    finetune_src = None
    if finetune_epochs:
        if finetune_epochs <= 0:
            raise ValueError(f"finetune_epochs must be > 0, got {finetune_epochs}")
        finetune_src = _resolve_finetune_ckpt(cfg, model_cfg)
        log("train", f"[finetune] init from {finetune_src}, epochs={finetune_epochs}, "
                     f"lr_scale=0.1, warmup off")
    else:
        # training.resume_from: off | auto | best | last | 具体 .ckpt 路径
        # auto = 优先最新的 last.ckpt（含优化器/epoch），没有再退 best
        resume_path = _resolve_resume(cfg, tcfg, model_cfg)
        if stage_done(markers, "train", fp) and resume_path is None:
            log("train", f"already done (fingerprint={fp}), skipping")
            return
    data_cfg = REPO / "configs" / "data" / f"generated_{cfg.name}.py"
    if not data_cfg.exists():
        raise FileNotFoundError(f"missing {data_cfg}; run the prepare stage first")

    n_gpu = len([g for g in gpus.split(",") if g.strip()])
    ic = cfg.sec("inference")
    env = {
        "CUDA_VISIBLE_DEVICES": gpus,
        "ELOFTR_DRAW_CENTROID_DOT": "0",   # 发布方法不含质心点增广
        # 训练时的目标描边宽度与推理共用同一参数（inference.edge_width）
        "ELOFTR_EDGE_WIDTH": str(ic["edge_width"]) if ic.get("draw_edge", True) else "0",
        "TMPDIR": "/tmp",
        "MASTER_PORT": str(10000 + (hash(cfg.name) % 50000)),
        "NCCL_IB_DISABLE": "1",
    }
    model_cfg_path = REPO / "configs" / "loftr" / f"{model_cfg}.py"
    if not model_cfg_path.exists():
        raise FileNotFoundError(f"model config not found: {model_cfg_path}")
    # backbone 变体使用独立 exp_name，避免与默认 RepVGG 的 ckpt 混在同一 logs 目录
    _exp = exp_name(cfg, model_cfg)
    cmd = [sys.executable, "-u", "train.py",
           str(data_cfg), str(model_cfg_path),
           f"--exp_name={_exp}",
           "--gpus", str(n_gpu), "--num_nodes", "1",
           "--batch_size", str(tcfg["batch_size"]),
           "--num_workers", "4", "--pin_memory", "true",
           "--check_val_every_n_epoch", "1",
           "--log_every_n_steps", "100",
           "--limit_val_batches", "1.",
           "--num_sanity_val_steps", "10",
           "--max_epochs", str(finetune_epochs or tcfg["epochs"]),
           "--thr", "0.1",
           "--deter", "--disable_mp"]
    # 权重保存策略：best_last（默认，best + last.ckpt）/ best（只存 best）/ topk（旧行为）
    policy = str(tcfg.get("ckpt_save") or "best_last").strip().lower()
    if policy == "best":
        cmd += ["--ckpt_save_top_k", "1", "--no_save_last"]
    elif policy in ("best_last", "best-last", ""):
        cmd += ["--ckpt_save_top_k", "1"]
    elif policy not in ("topk", "legacy"):
        log("train", f"[warn] unknown training.ckpt_save={policy!r}; falling back to best_last")
        cmd += ["--ckpt_save_top_k", "1"]
    if finetune_src is not None:
        # weights-only：只加载 matcher 权重，epoch/优化器/scheduler 全部重新开始
        cmd += ["--ckpt_path", str(finetune_src), "--no_warmup", "--lr_scale", "0.1"]
    elif resume_path is not None:
        # PL 1.3.x：通过 --resume_from_checkpoint 恢复权重 + 优化器 + 已跑 epoch
        cmd += ["--resume_from_checkpoint", str(resume_path)]
        log("train", f"resume from {resume_path} (ckpt_save={policy})")
    # 随机种子：yaml training.seed 优先，未设置则用模型配置的 TRAINER.SEED（train.py 默认）
    if tcfg.get("seed") is not None:
        cmd += ["--seed", str(tcfg["seed"])]
    run_cmd(cmd, log_path=cfg.out_root() / f"train{cfg.variant_tag()}.log", env_extra=env, cwd=REPO)
    mark_done(markers, "train", fp)
    log("train", f"done, checkpoints under logs/tb_logs/{_exp}/version_*/checkpoints/")


def exp_name(cfg: ProjectConfig, model_cfg: str | None = None) -> str:
    """训练实验名：默认 RepVGG 用数据集名；backbone 变体追加变体后缀。"""
    if model_cfg is None:
        model_cfg = cfg.model_config()
    return cfg.name if model_cfg == "eloftr_full" else f"{cfg.name}_{model_cfg}"


def _resolve_finetune_ckpt(cfg: ProjectConfig, model_cfg: str | None = None) -> Path:
    """微调初始化权重：本项目 best ckpt；没有则退到导入的 inference.ckpt。"""
    try:
        return resolve_ckpt(cfg, "best", model_cfg)
    except FileNotFoundError:
        pass
    imported = str(cfg.sec("inference").get("ckpt") or "").strip()
    if imported:
        p = Path(imported).expanduser()
        if not p.is_absolute():
            p = cfg.resolve(imported)
        if p.is_file():
            log("train", f"[finetune] no project best ckpt; using imported ckpt {p}")
            return p
    raise FileNotFoundError(
        "finetune needs a trained checkpoint: no epoch=*.ckpt under logs/tb_logs/"
        f"{exp_name(cfg, model_cfg)} and no imported inference.ckpt in project.yaml")


def _latest_ckpt(cfg: ProjectConfig, model_cfg: str | None = None) -> Path | None:
    """最新的可续训权重：优先 last.ckpt（保留优化器/epoch），否则最新的 epoch ckpt。"""
    root = REPO / "logs" / "tb_logs" / exp_name(cfg, model_cfg)
    lasts = [p for p in root.glob("version_*/checkpoints/last.ckpt") if p.is_file()]
    if lasts:
        return max(lasts, key=lambda p: p.stat().st_mtime)
    eps = [p for p in root.glob("version_*/checkpoints/epoch=*.ckpt") if p.is_file()]
    return max(eps, key=lambda p: p.stat().st_mtime) if eps else None


def _resolve_resume(cfg: ProjectConfig, tcfg: dict, model_cfg: str | None = None) -> Path | None:
    """解析 training.resume_from：off（默认）/ auto / best / last / 具体路径。"""
    spec = str(tcfg.get("resume_from") or "off").strip()
    low = spec.lower()
    if low in ("", "off", "none", "false", "0"):
        return None
    if low == "best":
        return resolve_ckpt(cfg, "best", model_cfg)
    if low == "last":
        p = _latest_ckpt(cfg, model_cfg)
        if p is None:
            raise FileNotFoundError(
                f"training.resume_from=last but no checkpoint under "
                f"{REPO / 'logs' / 'tb_logs' / exp_name(cfg, model_cfg)}")
        return p
    if low == "auto":
        p = _latest_ckpt(cfg, model_cfg)
        if p is None:
            raise FileNotFoundError(
                f"training.resume_from=auto but no checkpoint under "
                f"{REPO / 'logs' / 'tb_logs' / exp_name(cfg, model_cfg)}; run train once first")
        return p
    p = Path(spec)
    if not p.is_absolute():
        p = REPO / p
    if not p.is_file():
        raise FileNotFoundError(f"training.resume_from -> {p} does not exist")
    return p


def resolve_ckpt(cfg: ProjectConfig, spec: str = "best", model_cfg: str | None = None) -> Path:
    if spec != "best":
        p = Path(spec)
        if not p.is_absolute():
            p = REPO / p
        if not p.exists():
            raise FileNotFoundError(p)
        return p
    root = REPO / "logs" / "tb_logs" / exp_name(cfg, model_cfg)
    ckpts = list(root.glob("version_*/checkpoints/epoch=*.ckpt"))
    if not ckpts:
        raise FileNotFoundError(f"no epoch ckpt under {root}")
    # 文件名含 val_loss=x.xxx，取最小（非贪婪，避免吃进 .ckpt 的点）
    def loss(p: Path):
        import re
        m = re.search(r"val_loss=([0-9]+\.[0-9]+)", p.name)
        return float(m.group(1)) if m else float("inf")
    return min(ckpts, key=loss)
