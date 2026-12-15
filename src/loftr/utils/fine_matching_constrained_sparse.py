"""FineMatching + 832 spatial distance constraint (inference only).

Works together with CoarseMatchingWithConstraint:
- the coarse stage restricts coarse match grid points to a ±R square window around the previous frame position
- the fine stage restricts fine match points (sub-pixel precision) to the same range as well

The constraint is applied before softmax (guiding the probability normalization), backed by a final hard clamp fallback.
During training it automatically degrades to the standard FineMatching (no constraint, unchanged behavior).

The implementation only overrides the two empty hooks of FineMatching and does not copy forward, so the vectorized
kpt_f path exists in a single place.
"""
import torch

from .fine_matching_sparse import FineMatching


class FineMatchingWithConstraint(FineMatching):
    """At inference: apply a distance mask on the first-level 8×8 heatmap and the second-level 3×3 regression.
    During training: degrade to the parent class standard behavior."""

    def _gather_centers(self, data, M):
        """Constraint center of each query point [M,2] (832 space), vectorized gather.

        constraint_keypoints0 falls back to keypoints0 if absent; out-of-range indices fall back to mkpts1_c_all.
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
        """Distance / mask constraint before softmax (inference only).

        - distance: candidate points must lie within ±search_radius_pixel of the same keypoint's position in the previous frame
        - mask: candidate points must lie inside the current instance mask (passed in by the caller after dilating with maskB_dilate)
        When both are enabled their intersection is used; if a row has no valid candidate at all it falls back to unconstrained (avoiding an all -inf row).
        The second-level 3×3 refinement is not additionally constrained: it only fine-tunes within ±1 px, and the outer mask gating already guards it.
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
        R = conf_matrix_f.shape[2]                 # (W+2)^2 candidates
        Rw = int(round(R ** 0.5))                  # candidate window side length (usually 10)
        r_idx = torch.arange(R, device=device, dtype=torch.float32)
        offsets = torch.stack(
            [(r_idx % Rw) - (Rw - 1) / 2.0, (r_idx // Rw) - (Rw - 1) / 2.0], dim=1)  # [R,2] fine-cell

        # fine cell -> 832 pixels; mkpts1_c_all is already in 832 space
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
            # After softmax the outer ring of 1 fine cell is cropped away; mark the outer ring as invalid here too,
            # so that probability mass does not land on candidates that will be cropped afterwards.
            idx = torch.arange(R, device=device)
            inner = ((idx % Rw > 0) & (idx % Rw < Rw - 1) &
                     (idx // Rw > 0) & (idx // Rw < Rw - 1))
            in_mask = in_mask & inner[None, :]
            bad |= ~in_mask

        good = ~bad
        row_ok = good.any(dim=1)  # keep a row unchanged when it has no valid candidate (unconstrained)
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
