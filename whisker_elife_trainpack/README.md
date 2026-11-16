# whisker_elife 训练数据包

来源视频：`elife-41535-video2.mp4`（小鼠胡须特写，2 条主须）

## 目录

| 路径 | 用途 |
|------|------|
| `material/` | 训练素材（方形裁剪图 + `*_mask.png` + `background/`） |
| `val_pairs/` | 模拟验证对（`000xxx/{img0,img1,keypoints.txt}`） |
| `frames/` | 原视频抽帧（601 帧） |
| `masks/` | SAM3 分割 mask（每帧每 ID） |
| `inputs/` | prompt / anchor / 稀疏 GT |
| `configs/` | 项目 YAML + 训练 dataset config |

## 直接开训（在 TrackAnypoint-main 仓库根目录）

```bash
# 使用本包内绝对路径的 dataset config
python train.py \
  configs/data/generated_whisker_elife_trainpack.py \
  configs/loftr/eloftr_hrnet_pretrained.py \
  --exp_name=whisker_elife_eloftr_hrnet_pretrained \
  --gpus 4 --batch_size 4 --max_epochs 400 --seed 42 \
  --deter --disable_mp --thr 0.1

# 或走 pipeline（需先把 project yaml 里 frames/prompt 指到本包）
python run_pipeline.py \
  --config data/whisker_elife_trainpack/configs/project_whisker_elife.yaml \
  --stage train --gpus 0,1,2,3
```

说明：
- 训练**最少**只需 `material/` + `val_pairs/` + dataset config（已含 `FIXED_BASE_AUG`）。
- `frames/`、`masks/`、`inputs/` 用于重跑 segment / prepare，不是 train 阶段硬依赖。
- 粘贴时须根对齐固定画布点的代码在仓库 `src/datasets/background.py`；**重启训练进程后**才会生效。
