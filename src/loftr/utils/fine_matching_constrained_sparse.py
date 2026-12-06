"""FineMatching + 832 空间距离约束（推理专用）。

与 CoarseMatchingWithConstraint 协同：
- coarse 阶段限制粗匹配格点在上一帧位置 ±R 方窗内
- fine 阶段限制精细匹配点（sub-pixel 精度）同样不得超出该范围

约束在 softmax 前施加（引导概率归一化），并辅以最终 hard clamp 兜底。
训练时自动退化为标准 FineMatching（无约束，与原行为一致）。

实现上只覆盖 FineMatching 的两个空钩子，不复制 forward，保证 kpt_f 的
向量化路径只有一份。
"""
import torch

from .fine_matching_sparse import FineMatching


class FineMatchingWithConstraint(FineMatching):
    """推理时：在一级 8×8 heatmap 和二级 3×3 regression 施加距离 mask。
    训练时：退化为父类标准行为。"""

    def _gather_centers(self, data, M):
        """每个 query point 的约束中心 [M,2]（832 空间），向量化 gather。

        constraint_keypoints0 缺省回退 keypoints0；索引越界时回退 mkpts1_c_all。
        """
        constraint_kpt0 = data.get('constraint_keypoints0', data['keypoints0'])
        b_ids = data['b_ids'][:M]
        k_ids = data['gt_kpt_ids'][:M]
        device = b_ids.device

        lengths = torch.tensor([len(k) for k in constraint_kpt0],
                               device=device, dtype=torch.long)
        all_kpt0 = torch.cat([k.reshape(-1, 2) for k in constraint_kpt0], dim=0)
        offsets = torch.cat([
            torch.zeros(1, device=device, dtype=torch.long),
            torch.cumsum(lengths, dim=0)[:-1],
        ])

        valid = (b_ids < lengths.numel()) & (k_ids < lengths[b_ids])
        flat = (offsets[b_ids] + k_ids).clamp(min=0, max=all_kpt0.shape[0] - 1)
        centers = all_kpt0[flat]
        fallback = data['mkpts1_c_all'][:M].to(centers.dtype)
        return torch.where(valid[:, None], centers, fallback)

    def _apply_constraint_pre_softmax(self, conf_matrix_f, conf_matrix_ff, kpt_f, data):
        """softmax 前的距离 / mask 约束（推理专用）。

        - 距离：候选点必须落在上一帧同关键点位置 ±search_radius_pixel
        - mask：候选点必须落在当前实例 mask 内（由外部按 maskB_dilate 膨胀后传入）
        两者同时开启时取交集；某行没有任何合法候选则回退为无约束（避免整行 -inf）。
        第二级 3×3 细化不额外约束：它只在 ±1 px 内微调，外层还有 mask 门控兜底。
        """
        if self.training:
            return
        sr = data.get('search_radius_pixel', None)
        has_sr = sr is not None and float(sr) > 0
        m1 = data.get('match_mask1', None)
        has_mask = m1 is not None
        if not (has_sr or has_mask):
            return
        M = conf_matrix_f.shape[0]
        if M == 0:
            return

        device = conf_matrix_f.device
        R = conf_matrix_f.shape[2]                 # (W+2)^2 个候选
        Rw = int(round(R ** 0.5))                  # 候选窗边长（通常 10）
        r_idx = torch.arange(R, device=device, dtype=torch.float32)
        offsets = torch.stack(
            [(r_idx % Rw) - (Rw - 1) / 2.0, (r_idx // Rw) - (Rw - 1) / 2.0], dim=1)  # [R,2] fine-cell

        # fine cell -> 832 像素；mkpts1_c_all 已在 832 空间
        scale = float(data['hw0_i'][0]) / float(data['hw0_f'][0])
        mkpts1_c_all = data['mkpts1_c_all'][:M].to(device)
        abs_coords = mkpts1_c_all[:, None, :] + offsets[None, :, :] * scale  # [M,R,2]

        bad = torch.zeros(M, R, dtype=torch.bool, device=device)
        if has_sr:
            centers = self._gather_centers(data, M).to(device)
            bad |= (abs_coords - centers[:, None, :]).abs().amax(dim=2) > float(sr)

        if has_mask:
            m1 = m1.to(device)
            if m1.dtype != torch.bool:
                m1 = m1 > 0
            h, w = int(m1.shape[0]), int(m1.shape[1])
            xi = abs_coords[..., 0].round().long().clamp_(0, w - 1)
            yi = abs_coords[..., 1].round().long().clamp_(0, h - 1)
            in_mask = m1[yi, xi]  # [M,R]
            # softmax 后外圈 1 个 fine cell 会被裁掉；这里把外圈也判为非法，
            # 避免概率质量落在随后会被裁掉的候选上。
            idx = torch.arange(R, device=device)
            inner = ((idx % Rw > 0) & (idx % Rw < Rw - 1) &
                     (idx // Rw > 0) & (idx // Rw < Rw - 1))
            in_mask = in_mask & inner[None, :]
            bad |= ~in_mask

        good = ~bad
        row_ok = good.any(dim=1)  # 整行无合法候选时保持原样（无约束）
        if row_ok.any():
            rows, bad_cols = torch.where(bad & row_ok[:, None])
            conf_matrix_f[rows, kpt_f[rows], bad_cols] = -float('inf')

    def _apply_constraint_post_local(self, data):
        sr = data.get('search_radius_pixel', None)
        if sr is None or float(sr) <= 0 or self.training:
            return
        radius = float(sr)

        M_out = data['mkpts1_f'].shape[0]
        if M_out == 0:
            return
        centers_out = self._gather_centers(data, M_out).to(data['mkpts1_f'].device)
        delta_out = data['mkpts1_f'] - centers_out
        clamped = torch.clamp(delta_out, -radius, radius)
        data['mkpts1_f'] = centers_out + clamped
