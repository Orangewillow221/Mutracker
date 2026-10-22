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
        sr = data.get('search_radius_pixel', None)
        if sr is None or float(sr) <= 0 or self.training:
            return
        radius = float(sr)
        M = conf_matrix_f.shape[0]
        if M == 0:
            return

        centers = self._gather_centers(data, M).to(conf_matrix_f.device)
        mkpts1_c_all = data['mkpts1_c_all'][:M].to(conf_matrix_f.device)

        # 10×10 候选窗的像素偏移（代码约定 t-4.5, t=0..9；与一级 grid ±3.5、二级 ±1 一致）
        r100 = torch.arange(100, device=conf_matrix_f.device, dtype=torch.float32)
        offsets = torch.stack([(r100 % 10) - 4.5, (r100 // 10) - 4.5], dim=1)  # [100,2]

        # 候选绝对坐标 [M,100,2] -> L∞ 距离（与 coarse 方窗、最终 clamp 语义一致）
        abs_coords = mkpts1_c_all[:, None, :] + offsets[None, :, :]
        out_of_bounds = (abs_coords - centers[:, None, :]).abs().amax(dim=2) > radius  # [M,100]

        # 全部出界时该行退化为无约束（整行 -inf 会使 softmax 产生 NaN），
        # 交由最终 hard clamp 兜底
        valid_row = out_of_bounds.any(dim=1) & ~out_of_bounds.all(dim=1)
        if valid_row.any():
            rows, offs = torch.where(out_of_bounds & valid_row[:, None])
            conf_matrix_f[rows, kpt_f[rows], offs] = -float('inf')
            conf_matrix_ff[rows, kpt_f[rows], offs] = -float('inf')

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
