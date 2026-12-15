"""FineMatching + 832 spatial distance constraint (inference only).

Works together with CoarseMatchingWithConstraint:
- the coarse stage restricts coarse match grid points to a ±R square window around the previous frame position
- the fine stage restricts fine match points (sub-pixel precision) to the same range as well

The constraint is applied before softmax (guiding the probability normalization), backed by a final hard clamp fallback.
During training it automatically degrades to the standard FineMatching (no constraint, unchanged behavior).
"""
import math
import torch
import torch.nn.functional as F

from kornia.geometry.subpix import dsnt
from kornia.utils.grid import create_meshgrid
from loguru import logger

from .fine_matching import FineMatching, traditional_round


class FineMatchingWithConstraint(FineMatching):
    """At inference: apply a distance mask on the first-level 8×8 heatmap and the second-level 3×3 regression.
    During training: degrade to the parent class standard behavior."""

    def _get_centers(self, data, M):
        """Constraint center of each query point [M,2] (832 space)."""
        constraint_kpt0 = data.get('constraint_keypoints0', data['keypoints0'])
        b_ids = data['b_ids'][:M]
        gt_kpt_ids = data['gt_kpt_ids'][:M]
        centers = []
        for m in range(M):
            b = int(b_ids[m].item())
            k = int(gt_kpt_ids[m].item())
            if b < len(constraint_kpt0) and k < constraint_kpt0[b].shape[0]:
                centers.append(constraint_kpt0[b][k])
            else:
                centers.append(data['mkpts1_c_all'][m])
        return torch.stack(centers)

    def forward(self, feat_0, feat_1, data):
        # ===== 1. Standard front part: shape + similarity matrix =====
        M, WW, C = feat_0.shape
        W = int(math.sqrt(WW))
        scale = data['hw0_i'][0] / data['hw0_f'][0]
        self.M, self.W, self.WW, self.C, self.scale = M, W, WW, C, scale

        if M == 0:
            data.update({
                'conf_matrix_f': torch.empty(0, WW, WW, device=feat_0.device),
                'mkpts0_f': data['mkpts0_c'],
                'mkpts1_f': data['mkpts1_c'],
            })
            return

        with torch.autocast(enabled=True if not (self.training or self.validate) else False,
                            device_type='cuda'):
            sd = self.local_regress_slicedim
            feat_f0, feat_f1 = feat_0[..., :-sd], feat_1[..., :-sd]
            feat_ff0, feat_ff1 = feat_0[..., -sd:], feat_1[..., -sd:]
            feat_f0, feat_f1 = feat_f0 / C**.5, feat_f1 / C**.5
            conf_matrix_f = torch.einsum('mlc,mrc->mlr', feat_f0, feat_f1)
            conf_matrix_ff = torch.einsum('mlc,mrc->mlr',
                                          feat_ff0, feat_ff1 / sd**.5)

        # ===== 2. kpt_f computation (exactly the same as the parent class, moved up here) =====
        kpt0 = data['keypoints0']
        kpt_ids = data['gt_kpt_ids']
        b_ids = data['b_ids']
        anchor0_px = data['mkpts0_c_all']

        kpts = [kpt0[b_id.item()][k_id.item()] for b_id, k_id in zip(b_ids, kpt_ids)]
        kpt_f = []
        for idx, kpt in enumerate(kpts):
            rel_pt0_px = kpt - anchor0_px[idx]
            rel_pt0_f = rel_pt0_px + W // 2 - 0.5
            rel_pt0_f_round = traditional_round(rel_pt0_f).long()
            if (rel_pt0_f_round[0] < 0 or rel_pt0_f_round[0] >= W or
                    rel_pt0_f_round[1] < 0 or rel_pt0_f_round[1] >= W):
                logger.warning(
                    "[FineMatchingWithConstraint] Out of bounds! "
                    f"idx={idx}, kpt={kpt.tolist()}, anchor={anchor0_px[idx].tolist()}, W={W}"
                )
                rel_pt0_f_round = torch.clamp(rel_pt0_f_round, 0, W - 1)
            kpt_f.append((rel_pt0_f_round[0] + rel_pt0_f_round[1] * W).item())
        kpt_f = torch.tensor(kpt_f, dtype=torch.long, device=conf_matrix_f.device)

        # ===== 3. Distance constraint (inference only, before softmax) =====
        sr = data.get('search_radius_pixel', None)
        constrained = (sr is not None and float(sr) > 0 and not self.training)
        if constrained:
            radius = float(sr)
            centers = self._get_centers(data, M).to(conf_matrix_f.device)
            mkpts1_c_all = data['mkpts1_c_all'][:M].to(conf_matrix_f.device)

            # Pixel offsets of the 10×10 candidate window (code convention t-4.5, t=0..9; consistent with first-level grid ±3.5 and second-level ±1)
            r100 = torch.arange(100, device=conf_matrix_f.device, dtype=torch.float32)
            offsets = torch.stack([(r100 % 10) - 4.5, (r100 // 10) - 4.5], dim=1)  # [100,2]

            # Candidate absolute coordinates [M,100,2] -> L∞ distance (semantics consistent with the coarse square window and the final clamp)
            abs_coords = mkpts1_c_all[:, None, :] + offsets[None, :, :]
            diff = (abs_coords - centers[:, None, :]).abs()
            out_of_bounds = diff.max(dim=2).values > radius  # [M,100]

            for m in range(M):
                bad = out_of_bounds[m]
                # If all entries are out of bounds, this row degrades to unconstrained (an all -inf row makes softmax produce NaN),
                # and is left to the final hard clamp fallback
                if bad.any() and not bad.all():
                    conf_matrix_f[m, kpt_f[m], bad] = -float('inf')
                    conf_matrix_ff[m, kpt_f[m], bad] = -float('inf')

        # ===== 4. mask + softmax + crop border (standard pipeline) =====
        match_indices = torch.arange(len(kpt_f), device=kpt_f.device)
        mask = torch.zeros_like(conf_matrix_f, dtype=torch.bool)
        mask[match_indices, kpt_f, :] = True

        softmax_matrix_f = F.softmax(conf_matrix_f, 2)
        softmax_matrix_f = torch.where(mask == 1, softmax_matrix_f,
                                       torch.tensor(0.0, device=softmax_matrix_f.device))
        softmax_matrix_f = softmax_matrix_f.reshape(M, self.WW, W + 2, W + 2)
        softmax_matrix_f = softmax_matrix_f[..., 1:-1, 1:-1].reshape(M, self.WW, self.WW)

        if self.training or self.validate:
            data.update({'sim_matrix_ff': conf_matrix_ff, 'conf_matrix_f': softmax_matrix_f})

        # ===== 5. argmax + subpixel (standard get_fine_ds_match) =====
        self.get_fine_ds_match(softmax_matrix_f, data)

        # ===== 6. Second-level 3×3 grid =====
        idx_l, idx_r = data['idx_l'], data['idx_r']
        m_ids = torch.arange(M, device=idx_l.device, dtype=torch.long).unsqueeze(-1)
        m_ids = m_ids[:len(data['mconf'])]
        idx_r_iids, idx_r_jids = idx_r // W, idx_r % W

        m_ids, idx_l, idx_r_iids, idx_r_jids = (
            m_ids.reshape(-1), idx_l.reshape(-1),
            idx_r_iids.reshape(-1), idx_r_jids.reshape(-1)
        )
        delta = create_meshgrid(3, 3, True, conf_matrix_ff.device).to(torch.long)

        m_ids = m_ids[..., None, None].expand(-1, 3, 3)
        idx_l = idx_l[..., None, None].expand(-1, 3, 3)
        idx_r_iids = idx_r_iids[..., None, None].expand(-1, 3, 3) + delta[None, ..., 1]
        idx_r_jids = idx_r_jids[..., None, None].expand(-1, 3, 3) + delta[None, ..., 0]

        if idx_l.numel() == 0:
            data.update({'mkpts0_f': data['mkpts0_c'], 'mkpts1_f': data['mkpts1_c']})
            return

        conf_matrix_ff = conf_matrix_ff.reshape(M, self.WW, W + 2, W + 2)
        conf_matrix_ff = conf_matrix_ff[m_ids, idx_l, idx_r_iids, idx_r_jids]
        conf_matrix_ff = conf_matrix_ff.reshape(-1, 9)
        conf_matrix_ff = F.softmax(conf_matrix_ff / self.local_regress_temperature, -1)
        heatmap = conf_matrix_ff.reshape(-1, 3, 3)

        coords_normalized = dsnt.spatial_expectation2d(heatmap[None], True)[0]

        if data.get('bs') == 1:
            scale1 = scale * data['scale1'] if 'scale0' in data else scale
        else:
            scale1 = (scale * data['scale1'][data['b_ids']][:len(data['mconf']), ...]
                      [:, None, :].expand(-1, -1, 2).reshape(-1, 2)
                      if 'scale0' in data else scale)

        self.get_fine_match_local(coords_normalized, data, scale1)

        # ===== 7. Final hard clamp (inference-only fallback) =====
        if constrained:
            M_out = data['mkpts1_f'].shape[0]
            if M_out > 0:
                centers_out = self._get_centers(data, M_out).to(data['mkpts1_f'].device)
                delta_out = data['mkpts1_f'] - centers_out
                clamped = torch.clamp(delta_out, -radius, radius)
                data['mkpts1_f'] = centers_out + clamped
