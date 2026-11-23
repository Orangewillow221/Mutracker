"""Stage 3: EloFTR 训练（质心点增广默认关闭）。"""
from __future__ import annotations

import sys
from pathlib import Path

from ..config import ProjectConfig
from ..util import log, run_cmd, stage_done, mark_done, config_fingerprint

REPO = Path(__file__).resolve().parents[2]


def run(cfg: ProjectConfig, gpus: str = "0") -> None:
    markers = cfg.out_root() / ".markers"
    fp = config_fingerprint(cfg, "train")
    if stage_done(markers, "train", fp):
        log("train", f"already done (fingerprint={fp}), skipping")
        return
    tcfg = cfg.sec("training")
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
    model_cfg = cfg.model_config()   # 匹配方式 × backbone，空值回退默认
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
           "--max_epochs", str(tcfg["epochs"]),
           "--thr", "0.1",
           "--deter", "--disable_mp"]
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
