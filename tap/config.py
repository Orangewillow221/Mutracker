"""Project configuration loader for trackanypoint.

一个 project YAML 完整描述一个"任意视频"数据集实验：
  - dataset:       名称、ID 列表、训练/测试视频（帧目录 + 稀疏点文件）
  - segmentation:  SAM3 参数（checkpoint、近邻 IoU、双向传播）
  - preparation:   mask -> flat material -> 模拟 val 对
  - training:      EloFTR 训练超参
  - inference:     距离限制 / 他虫遮挡 / 描边 等全部推理参数
  - evaluation:    关键点定义与指标

所有路径可以写绝对路径；以 "./" 或 ".." 开头的相对路径相对 YAML 文件所在
目录解析，其余相对路径相对仓库根解析。
"""
from __future__ import annotations

import copy
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]

DEFAULTS: Dict[str, Any] = {
    "dataset": {
        "name": "unnamed",
        "ids": [1, 2, 3, 4, 5, 6],
        "train_videos": [],
        "test_videos": [],
    },
    "segmentation": {
        "sam3_ckpt": "checkpoints/sam3.pt",
        "bpe_vocab": "segmentation/sam3_kit/assets/bpe_simple_vocab_16e6.txt.gz",
        "near_iou": 0.35,        # 播种帧近邻负点修复阈值；null = 关闭
        "bidir": True,          # ann_frame>0 时双向传播；False 仅正向
        "mask_subdir": "sam3_masks",
        "max_prompt_points": 16,
    },
    "preparation": {
        "out_root": "outputs/material",
        "val_pairs": 200,
        "val_seed": 12345,
        "num_keypoints": 12,
        "min_keypoints": 8,
        "square_crop": True,
        "keep_masked_only": False,
        "pad": 30,
        "subsample_size": 500,
        "subsample_per_epoch": True,
        "extract_background": True,
        "bg_mask_dilate": 20,
        "bg_max_frames": 300,
        "bg_inpaint_radius": 8,
    },
    "training": {
        "epochs": 400,
        "batch_size": 28,
        "seed": 42,
        "ckpt_out": "outputs/training",
        "dataset_config": None,   # None = 由 prepare 阶段自动生成
        # 模型配置（configs/loftr/ 下文件名，不含 .py）：
        #   eloftr_full             = RepVGG backbone（默认，发布方法）
        #   eloftr_hrnet_pretrained = ImageNet 预训练 HRNet-W32 backbone
        "model_config": "eloftr_full",
    },
    "inference": {
        "search_radius_px": 16,   # 距离限制；0 或 null = 不限制
        "blackout_other_ids": True,
        "other_id_fill": "bg_mean",  # bg_mean | zero
        "draw_edge": True,           # 是否描边
        "edge_width": 1,             # 描边宽度 px
        "maskB_dilate": 6,
        "thr": 0.1,
        "step": 1,
        "always_return": True,
        "ckpt": "best",              # best 或具体 .ckpt 路径
        "match_out": "outputs/match",
        # 质心点分支：代码保留，默认关闭（发布方法不含此增广）
        "centroid_dot": {"enabled": False, "marker": "circle", "radius_px": 4},
    },
    "evaluation": {
        "keypoints_per_id": 3,       # 每只目标的关键点数（如线虫头/中/尾）
        "keypoint_names": [],        # 可空；默认 0..K-1
        "metrics": ["rmse_all", "rmse_endpoints", "hota3d"],
        "out": "outputs/metrics",
    },
}

REQUIRED_VIDEO_KEYS = {"frames"}


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def _resolve_path(p: str, cfg_dir: Path) -> Path:
    pp = Path(p)
    if pp.is_absolute():
        return pp
    if p.startswith(("./", "../")):
        return (cfg_dir / pp).resolve()
    return (REPO_ROOT / pp).resolve()


@dataclass
class VideoSpec:
    role: str                       # train | test
    name: str                       # 短名（输出子目录用）
    frames: Path
    prompt_points: Optional[Path] = None   # SAM3 分割播种点（JSON，含 ann_frame_idx）
    anchor_points: Optional[Path] = None   # EloFTR 预测起始点（标准 anchor JSON）
    anchor_frame: int = 0
    gt: Optional[Path] = None              # 测试视频 GT（标准稀疏关键点 CSV）

    @staticmethod
    def from_dict(role: str, idx: int, d: Dict[str, Any], cfg_dir: Path) -> "VideoSpec":
        missing = REQUIRED_VIDEO_KEYS - d.keys()
        if missing:
            raise ValueError(f"{role}_videos[{idx}] 缺少必填字段: {sorted(missing)}")
        if role == "train" and not d.get("prompt_points"):
            raise ValueError(f"{role}_videos[{idx}] 必须提供 prompt_points（SAM3 播种点）")
        if role == "test" and not d.get("anchor_points"):
            raise ValueError(f"{role}_videos[{idx}] 必须提供 anchor_points（预测起始点）")
        return VideoSpec(
            role=role,
            name=str(d.get("name", f"{role}{idx + 1}")),
            frames=_resolve_path(d["frames"], cfg_dir),
            prompt_points=_resolve_path(d["prompt_points"], cfg_dir) if d.get("prompt_points") else None,
            anchor_points=_resolve_path(d["anchor_points"], cfg_dir) if d.get("anchor_points") else None,
            anchor_frame=int(d.get("anchor_frame", 0)),
            gt=_resolve_path(d["gt"], cfg_dir) if d.get("gt") else None,
        )


@dataclass
class ProjectConfig:
    raw: Dict[str, Any]
    cfg_path: Path
    train_videos: List[VideoSpec] = field(default_factory=list)
    test_videos: List[VideoSpec] = field(default_factory=list)

    # --- 便捷访问 ---
    @property
    def name(self) -> str:
        return self.raw["dataset"]["name"]

    @property
    def ids(self) -> List[int]:
        return list(self.raw["dataset"]["ids"])

    def sec(self, section: str) -> Dict[str, Any]:
        return self.raw[section]

    def resolve(self, p: str) -> Path:
        return _resolve_path(p, self.cfg_path.parent)

    def out_root(self) -> Path:
        d = REPO_ROOT / "outputs" / self.name
        d.mkdir(parents=True, exist_ok=True)
        return d

    def model_config(self) -> str:
        """模型配置名（configs/loftr/<name>.py），默认 RepVGG 变体。"""
        return str(self.sec("training").get("model_config", "eloftr_full"))

    def variant_tag(self) -> str:
        """变体目录后缀：默认 RepVGG 为空串（match/），其他为 _<变体名>。"""
        mc = self.model_config()
        return "" if mc == "eloftr_full" else f"_{mc}"

    def match_dir(self) -> Path:
        """推理预测根目录（按 backbone 变体隔离，ckpt/预测互不覆盖）。"""
        return self.out_root() / f"match{self.variant_tag()}"

    def metrics_dir(self) -> Path:
        """评估结果根目录（按 backbone 变体隔离）。"""
        return self.out_root() / f"metrics{self.variant_tag()}"

    @staticmethod
    def load(path: str | Path) -> "ProjectConfig":
        cfg_path = Path(path).resolve()
        with open(cfg_path, "r", encoding="utf-8") as f:
            user = yaml.safe_load(f) or {}
        merged = _deep_merge(DEFAULTS, user)

        pc = ProjectConfig(raw=merged, cfg_path=cfg_path)
        for i, vd in enumerate(merged["dataset"]["train_videos"]):
            pc.train_videos.append(VideoSpec.from_dict("train", i, vd, cfg_path.parent))
        for i, vd in enumerate(merged["dataset"]["test_videos"]):
            pc.test_videos.append(VideoSpec.from_dict("test", i, vd, cfg_path.parent))
        if not pc.train_videos:
            raise ValueError("dataset.train_videos 不能为空")
        if not pc.test_videos:
            raise ValueError("dataset.test_videos 不能为空")
        return pc

    def validate_inputs(self) -> List[str]:
        """返回问题列表（空列表 = 全部就绪）。"""
        problems = []
        for v in self.train_videos + self.test_videos:
            if not v.frames.is_dir():
                problems.append(f"[{v.name}] frames 目录不存在: {v.frames}")
            for label, pp in (("prompt_points", v.prompt_points),
                              ("anchor_points", v.anchor_points),
                              ("gt", v.gt)):
                if pp is not None and not pp.exists():
                    problems.append(f"[{v.name}] {label} 不存在: {pp}")
        ck = self.resolve(self.raw["segmentation"]["sam3_ckpt"])
        if not ck.exists():
            problems.append(f"SAM3 checkpoint 不存在: {ck}（见 README 下载说明）")
        return problems
