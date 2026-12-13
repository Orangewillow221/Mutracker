"""Project configuration loader for trackanypoint.

一个 project YAML 完整描述一个"任意视频"数据集实验：
  - dataset:       名称、ID 列表、训练/测试视频（帧目录 + 稀疏点文件）
  - segmentation:  SAM3 参数（checkpoint、近邻 IoU、双向传播）
  - preparation:   mask -> flat material -> 模拟 val 对
  - training:      EloFTR 训练超参
  - inference:     距离限制 / 他虫遮挡 / 描边 等全部推理参数
  - postprocess:   推理后轨迹平滑（链式空间平滑默认关闭）
  - evaluation:    关键点定义与指标

所有路径可以写绝对路径；以 "./" 或 ".." 开头的相对路径相对 YAML 文件所在
目录解析，其余相对路径相对仓库根解析。
"""
from __future__ import annotations

import copy
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]

# 每个阶段真正依赖的标注输入；没列出的标注一律不检查。
# 分割只依赖 prompt_points，anchor_points 到推理阶段才需要。
_STAGE_INPUTS = {
    "segment": ("prompt_points",),
    "correct": (),
    "prepare": (),
    "train": (),
    "infer": ("anchor_points",),
    "cycle": ("anchor_points",),
    "eval": ("gt",),
}
_STAGE_NEEDS_FRAMES = {"segment", "correct", "prepare", "infer", "cycle"}
_STAGE_NEEDS_SAM3 = {"segment", "correct"}

DEFAULTS: Dict[str, Any] = {
    "dataset": {
        "name": "unnamed",
        "ids": [1, 2, 3, 4, 5, 6],
        # 统一视频列表（自监督训练 + 推理共用同一批）
        "videos": [],
        # 向后兼容：旧 yaml 只有 train_videos/test_videos 时，load() 自动合并到 videos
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
        "epochs": 600,
        "batch_size": 28,
        "seed": 42,
        # 权重保存策略：best_last（best + last.ckpt，默认）/ best（只存 best）/ topk（旧行为）
        "ckpt_save": "best_last",
        # 续训：off（默认）/ auto（last 优先，否则 best）/ best / last / 具体 .ckpt 路径
        "resume_from": "off",
        "ckpt_out": "outputs/training",
        "dataset_config": None,   # None = 由 prepare 阶段自动生成
        # 匹配方式（configs/loftr/ 下文件名，不含 .py）：
        #   eloftr_full        = 原版（稠密 coarse matching）
        #   eloftr_full_sparse = 加速版（稀疏 query，语义等价）
        # backbone 用 training.backbone 单独选（缺省 repvgg），两者正交组合。
        # 注意：backbone 不放进默认值，否则会给所有老项目补一个字段、
        # 让 train 阶段的配置指纹全体变化（已有训练标记被误判为失效）。
        "model_config": "eloftr_full",
    },
    "inference": {
        "search_radius_px": 0,   # 距离限制；默认关闭（0/null）；auto=相邻帧质心位移p99.9×2；数值=固定像素
        "blackout_other_ids": True,
        "other_id_fill": "bg_image",  # bg_image（纯净背景，推荐）| bg_mean | black
        "blackout_dilate_px": 2,      # 填充前膨胀被抹掉 mask 的像素数（消抗锯齿黑边）
        "draw_edge": True,           # 是否描边
        "edge_width": 2,             # 描边宽度 px（832 空间；训练/推理/遮挡共用）
        "maskB_dilate": 6,
        "thr": 0.1,
        "step": 1,
        "always_return": True,
        # 仅保留落在当前 ID mask（按 maskB_dilate 膨胀）内的点，mask 外的点写成 nan。
        # 关闭时保持 always_return 的行为：每个关键点都原样返回。
        "mask_filter": False,
        # 匹配矩阵级 mask 约束：coarse 阶段候选格点、fine 阶段候选像素都限制在当前 ID mask
        # （按 maskB_dilate 膨胀）内；不改输入图像。当前实现支持 sparse-query 匹配器。
        "match_mask": False,
        "ckpt": "best",              # best 或具体 .ckpt 路径
        "match_out": "outputs/match",
        # 循环一致性（cycle 阶段）：回投距离 > 该值（832 像素空间）判为遮挡，
        # 可视化时画空心点。推荐 12（配合 3 帧中值 + 连续 10 帧去抖）。
        "cycle_thr": 12,
        # 是否开启遮挡检测（cycle 一致性）：关闭后推理结束不再自动做反向匹配
        "cycle_check": True,
        # 单模板模式：形态相同的动物只标一只，用它跟每帧每个实例分别匹配。
        # 开启时推理改用 shared_template_points（只含 1 个 ID 的标注）。
        # 注意：这里不能注入默认 False——缺省语义是"自动"（有单模板标注就用），
        # 显式 False 才表示强制多模板；GUI 的开关会写入该键。
        # cycle 阶段用哪版 mask 做反向匹配；null = 跟推理一致（masks_for 的选择）。
        # 推理后重跑过分割时，旧 pred 可能对应旧 mask，可用它显式指定（如 masks）
        "cycle_masks_dir": None,
        # 质心点分支：代码保留，默认关闭（发布方法不含此增广）
        "centroid_dot": {"enabled": False, "marker": "circle", "radius_px": 4},
    },
    "postprocess": {
        # 链式空间（Laplacian）平滑：按标注点序连成链，只移动度为 2 的中间点。
        # 默认关闭：对身体弯曲的个体容易过度拉直；时间平滑（despike + 自适应高斯）始终执行。
        "spatial_smooth": False,
    },
    "evaluation": {
        "keypoints_per_id": 3,       # 每只目标的关键点数（如线虫头/中/尾）
        "keypoint_names": [],        # 可空；默认 0..K-1
        "metrics": ["rmse_all", "rmse_endpoints", "hota3d"],
        "out": "outputs/metrics",
    },
}

REQUIRED_VIDEO_KEYS = {"frames"}


def _as_bool(v, default: bool = False) -> bool:
    """YAML 里的开关可能是 true / "true" / 1 / "no" 等写法。"""
    if v is None:
        return default
    if isinstance(v, str):
        return v.strip().lower() not in ("0", "false", "no", "off", "")
    return bool(v)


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
    shared_template_points: Optional[Path] = None  # 单模板标注（只含 1 个 ID，形态相同的动物共用）
    anchor_frame: int = 0
    gt: Optional[Path] = None              # 测试视频 GT（标准稀疏关键点 CSV）
    ids: List[int] = field(default_factory=list)  # 该视频自己的实例 ID（不同视频可以不同）

    @staticmethod
    def from_dict(role: str, idx: int, d: Dict[str, Any], cfg_dir: Path) -> "VideoSpec":
        missing = REQUIRED_VIDEO_KEYS - d.keys()
        if missing:
            raise ValueError(f"{role}_videos[{idx}] missing required fields: {sorted(missing)}")
        # 标注是否齐备不在这里校验：train 视频才需要 prompt_points、推理才需要
        # anchor_points，由 ProjectConfig.validate_inputs(按阶段) 检查，
        # 否则新加的视频还没标注就加载不了配置。
        ids_raw = d.get("ids")
        if isinstance(ids_raw, (int, str)):
            ids_raw = [x.strip() for x in str(ids_raw).split(",") if x.strip()]
        ids = [int(x) for x in ids_raw] if isinstance(ids_raw, list) else []
        return VideoSpec(
            role=role,
            name=str(d.get("name", f"{role}{idx + 1}")),
            frames=_resolve_path(d["frames"], cfg_dir),
            prompt_points=_resolve_path(d["prompt_points"], cfg_dir) if d.get("prompt_points") else None,
            anchor_points=_resolve_path(d["anchor_points"], cfg_dir) if d.get("anchor_points") else None,
            shared_template_points=(_resolve_path(d["shared_template_points"], cfg_dir)
                                    if d.get("shared_template_points") else None),
            anchor_frame=int(d.get("anchor_frame", 0)),
            gt=_resolve_path(d["gt"], cfg_dir) if d.get("gt") else None,
            ids=ids,
        )


@dataclass
class ProjectConfig:
    raw: Dict[str, Any]
    cfg_path: Path
    videos: List[VideoSpec] = field(default_factory=list)

    # --- 便捷访问 ---
    @property
    def name(self) -> str:
        return self.raw["dataset"]["name"]

    @property
    def ids(self) -> List[int]:
        return list(self.raw["dataset"]["ids"])

    def ids_for_video(self, video_name: str) -> List[int]:
        """当前视频自己的实例 ID。

        优先用视频条目里的 ids；没有就扫描该视频的分割 mask 命名；
        最后才退回项目级 dataset.ids（老项目）。
        不同视频个体数不同时，项目级 ids 只能当兜底，不能当权威。
        """
        for v in self.videos:
            if v.name == video_name and v.ids:
                return sorted(int(x) for x in v.ids)
        seg = REPO_ROOT / "outputs" / self.name / "segmentation" / video_name
        for sub in ("masks_swapfix", "masks"):
            d = seg / sub
            if not d.is_dir():
                continue
            found = set()
            for p in d.glob("frame_*_id_*.png"):
                m = re.search(r"_id_(\d+)\.png$", p.name)
                if m:
                    found.add(int(m.group(1)))
            if found:
                return sorted(found)
        return self.ids

    @property
    def train_videos(self) -> List[VideoSpec]:
        """参与训练的视频（role=train）：只有这些视频进 prepare material 与训练集。

        role=test 的视频只做分割 + 推理，用训练好的权重去预测，不污染训练数据。
        没有任何 train 视频时退回全部视频，保证老项目（统一 videos 列表、
        未写 role）行为不变。
        """
        vids = [v for v in self.videos if v.role == "train"]
        return vids or list(self.videos)

    @property
    def infer_only_videos(self) -> List[VideoSpec]:
        """只推理、不参与训练的视频（role=test）。"""
        train_names = {v.name for v in self.train_videos}
        return [v for v in self.videos if v.name not in train_names]

    def sec(self, section: str) -> Dict[str, Any]:
        return self.raw[section]

    def resolve(self, p: str) -> Path:
        return _resolve_path(p, self.cfg_path.parent)

    def out_root(self) -> Path:
        d = REPO_ROOT / "outputs" / self.name
        d.mkdir(parents=True, exist_ok=True)
        return d

    def backbone(self) -> str:
        """backbone 变体：repvgg（默认）| hrnet。"""
        b = str(self.sec("training").get("backbone") or "repvgg").strip().lower()
        return "hrnet" if b.startswith("hrnet") else "repvgg"

    def resolve_model_config(self, name: str | None = None) -> str:
        """把匹配方式名（原版/加速版）解析成实际 config 文件名，叠加 backbone 变体。

        name 为空时取 training.model_config；老配置里直接写 backbone 变体名
        （如 eloftr_hrnet_pretrained）也照旧可用。
        """
        mc = str(name or self.sec("training").get("model_config") or "eloftr_full")
        if self.backbone() != "hrnet":
            return mc
        return "eloftr_full_sparse_hrnet" if mc == "eloftr_full_sparse" else "eloftr_hrnet_pretrained"

    def model_config(self) -> str:
        """训练实际使用的模型配置名（configs/loftr/<name>.py）= 匹配方式 × backbone。"""
        return self.resolve_model_config()

    def variant_tag(self) -> str:
        """变体目录后缀：默认（原版 + RepVGG）为空串（match/），其他为 _<配置名>。"""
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

        ds = merged["dataset"]
        # 统一视频列表：优先用 videos；旧 yaml 可能只有 train_videos/test_videos → 自动合并。
        # role 保留语义：train 视频进训练集，test 视频只分割 + 推理。
        raw_videos = ds.get("videos") or []
        role_of: List[str] = []
        if raw_videos:
            # 统一列表里没写 role 的老项目按 train 处理（保持「全部参与训练」的旧行为）
            role_of = [str(v.get("role") or "train").strip().lower() for v in raw_videos]
        else:
            train = ds.get("train_videos") or []
            test = ds.get("test_videos") or []
            raw_videos = train + test
            role_of = ["train"] * len(train) + ["test"] * len(test)

        pc = ProjectConfig(raw=merged, cfg_path=cfg_path)
        for i, vd in enumerate(raw_videos):
            pc.videos.append(VideoSpec.from_dict(role_of[i], i, vd, cfg_path.parent))
        if not pc.videos:
            raise ValueError("dataset.videos cannot be empty (add videos on the GUI settings page)")
        return pc

    def validate_inputs(self, stages: List[str] | None = None,
                        only: set[str] | None = None) -> List[str]:
        """返回问题列表（空列表 = 全部就绪）。

        stages 指定要跑的阶段时，只检查这些阶段真正需要的输入：
        分割只依赖 prompt_points，anchor_points 是推理阶段才用，
        因此可以先跑完分割、之后再标注 anchor。

        only 指定本次只跑哪些视频时，只校验这些视频，其他视频缺标注不阻塞。
        """
        stages = set(stages) if stages else set(_STAGE_INPUTS)
        need_frames = bool(stages & _STAGE_NEEDS_FRAMES)
        ic = self.raw.get("inference", {}) or {}
        shared_tmpl = _as_bool(ic.get("shared_template"))
        legacy_present = "shared_template" in ic
        # 推理模式：auto = 逐视频看标注文件；on/off = 本次运行强制单/多模板
        mode = str(ic.get("shared_template_mode") or "").strip().lower()
        need_labels = sorted({k for s in stages for k in _STAGE_INPUTS.get(s, ())})
        infer_like = bool(stages & {"infer", "cycle"})
        single = mode == "on" or (not mode and shared_tmpl)
        explicit_multi = mode == "off" or (not mode and legacy_present)
        if infer_like and single:
            # 单模板推理只需要「只含 1 个 ID」的那份标注，不再要求逐只 anchor
            need_labels = [l for l in need_labels if l != "anchor_points"]
            need_labels.append("shared_template_points")
        elif infer_like and not explicit_multi:
            # 自动模式（mode=auto，或未设置且没有 legacy 开关）：
            # 每个视频用哪种标注由下面逐视频判断
            need_labels = [l for l in need_labels if l not in ("anchor_points", "shared_template_points")]
        problems = []
        for v in self.videos:
            if only and v.name not in only:
                continue
            if need_frames and not v.frames.is_dir():
                problems.append(f"[{v.name}] frames directory not found: {v.frames}")
            for label in need_labels:
                pp = getattr(v, label)
                if pp is None:
                    if label == "shared_template_points" and single:
                        problems.append(f"[{v.name}] shared-template inference is enabled but no shared-template annotation found")
                    else:
                        problems.append(f"[{v.name}] missing {label} (required for this stage)")
                elif not pp.exists():
                    problems.append(f"[{v.name}] {label} not found: {pp}")
            if infer_like and not single and not explicit_multi:
                shared = v.shared_template_points
                label = "shared_template_points" if (shared is not None and shared.is_file()) else "anchor_points"
                pp = shared if label == "shared_template_points" else v.anchor_points
                if pp is None:
                    problems.append(f"[{v.name}] no annotation for inference (need anchor_points or shared_template_points)")
                elif not pp.exists():
                    problems.append(f"[{v.name}] {label} not found: {pp}")
        if stages & _STAGE_NEEDS_SAM3:
            ck = self.resolve(self.raw["segmentation"]["sam3_ckpt"])
            if not ck.exists():
                problems.append(f"SAM3 checkpoint not found: {ck} (see README for download instructions)")
        return problems
