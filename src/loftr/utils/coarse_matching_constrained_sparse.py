"""CoarseMatching with spatial constraint (ported from zzzfine).

Restrict the search range in image1: the match of each query keypoint must lie inside
a square window of search_radius_pixel (pixels, 832 space) around
constraint_keypoints0 (the previous frame's result with the same ID, falling back to keypoints0 if absent).

Usage (inference only, no learnable params):
    batch['search_radius_pixel'] = 50.0          # None/<=0 -> no constraint, behavior identical to CoarseMatching
    batch['constraint_keypoints0'] = [Tensor(K,2)]  # optional, defaults to keypoints0
"""

import warnings

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops.einops import rearrange
from loguru import logger

from .coarse_matching_sparse import (mask_border, mask_border_with_padding,
                                     traditional_round, _ChunkedColLogSumExp)

warnings.filterwarnings("ignore", message=".*__floordiv__ is deprecated.*")
INF = 1e9


class CoarseMatchingWithConstraint(nn.Module):
    """Keypoint-query CoarseMatching + spatial constraint from the previous frame position.

    Compared with CoarseMatching.get_coarse_match_our:
    - candidate grid points of each keypoint row in image1 are restricted to a (2r+1)^2 window around the constraint center
    - if the original full-image argmax already lies inside the window, the original result is kept (no accuracy loss); otherwise the max is re-selected inside the window
    - if the window is completely cropped away by the image1 boundary/border_rm, fall back to unconstrained (keep the original argmax)
    """

    def __init__(self, config):
        super().__init__()
        self.config = config
        # general config
        self.thr = config['thr']
        self.border_rm = config['border_rm']
        self.temperature = config['dsmax_temperature']
        self.skip_softmax = config['skip_softmax']
        self.fp16matmul = config['fp16matmul']
        # -- for training fine-level LoFTR
        self.train_coarse_percent = config['train_coarse_percent']
        self.train_pad_num_gt_min = config['train_pad_num_gt_min']

    def _compute_queries(self, data):
        """Compute query indices from keypoints0 (inference path).

        Iteration order MUST match compute_supervision_coarse_ours exactly.
        """
        _device = data['image0'].device
        _, _, H0, W0 = data['image0'].shape
        scale = data['hw0_i'][0] / data['hw0_c'][0]
        h0, w0 = int(H0 // scale), int(W0 // scale)

        gt_b_ids, gt_i_ids, gt_kpt_ids = [], [], []
        kpt0 = data['keypoints0']
        for i in range(len(kpt0)):
            pt0 = kpt0[i]
            for j in range(len(pt0)):
                p0 = pt0[j]
                p0_scaled = p0 / scale
                p0_rounded = traditional_round(p0_scaled).long()
                if (p0_rounded[0] < 0 or p0_rounded[0] >= w0 or
                        p0_rounded[1] < 0 or p0_rounded[1] >= h0):
                    continue
                gt_i_ids.append(int(p0_rounded[0] + p0_rounded[1] * w0))
                gt_b_ids.append(i)
                gt_kpt_ids.append(j)

        gt_b_ids = torch.tensor(gt_b_ids, dtype=torch.long, device=_device)
        gt_i_ids = torch.tensor(gt_i_ids, dtype=torch.long, device=_device)
        gt_kpt_ids = torch.tensor(gt_kpt_ids, dtype=torch.long, device=_device)
        return gt_b_ids, gt_i_ids, gt_kpt_ids

    def forward(self, feat_c0, feat_c1, data, mask_c0=None, mask_c1=None):
        """Query-sparse coarse matching with optional spatial constraint."""
        N, L, S, C = feat_c0.size(0), feat_c0.size(1), feat_c1.size(1), feat_c0.size(2)

        # normalize
        feat_c0, feat_c1 = map(lambda feat: feat / feat.shape[-1] ** .5, [feat_c0, feat_c1])

        # 1. Get query indices
        if 'query_b_ids' in data:
            query_b_ids = data['query_b_ids']
            query_i_ids = data['query_i_ids']
            query_kpt_ids = data['query_kpt_ids']
        else:
            query_b_ids, query_i_ids, query_kpt_ids = self._compute_queries(data)

        K = query_b_ids.numel()

        # 2. Compute sim_matrix only for K query rows
        if K == 0:
            conf_matrix = torch.empty(0, S, device=feat_c0.device)
            data.update({'conf_matrix': conf_matrix})
            data.update(**self.get_coarse_match_our(
                conf_matrix, data, query_b_ids, query_i_ids, query_kpt_ids))
            return

        feat_c0_gt = feat_c0[query_b_ids, query_i_ids]  # [K, C]
        # Avoid building [K, S, C] (multi-GB); loop over the few batch elements.
        compute_dtype = feat_c0.dtype if self.fp16matmul else torch.float32
        sim_matrix = torch.empty(K, S, device=feat_c0.device, dtype=compute_dtype)
        with torch.autocast(enabled=self.fp16matmul, device_type='cuda'):
            for b in range(N):
                b_mask = (query_b_ids == b)
                if not b_mask.any():
                    continue
                sim_matrix[b_mask] = (feat_c1[b] @ feat_c0_gt[b_mask].T).T / self.temperature
        del feat_c0_gt

        # Handle masks
        if mask_c0 is not None:
            mask_c0_gt = mask_c0[query_b_ids, query_i_ids]  # [K]
            mask_c1_gt = mask_c1[query_b_ids]                # [K, S]
            fill_val = -1e4 if self.fp16matmul else -INF
            sim_matrix = sim_matrix.masked_fill(
                ~(mask_c0_gt[:, None] * mask_c1_gt).bool(), fill_val)

        # 3. Dual-softmax with EXACT full-L column normalization (same as
        #    CoarseMatching): row softmax over S x exp(sim - logsumexp_L)
        if self.skip_softmax:
            conf_matrix = sim_matrix
        else:
            logZ = _ChunkedColLogSumExp.apply(
                feat_c0, feat_c1, self.temperature, mask_c0)  # [N, S] fp32
            conf_matrix = F.softmax(sim_matrix, dim=1) * \
                torch.exp(sim_matrix - logZ[query_b_ids])     # [K, S]
            conf_matrix = torch.nan_to_num(conf_matrix, nan=0.0)

        data.update({'conf_matrix': conf_matrix})
        data.update(**self.get_coarse_match_our(
            conf_matrix, data, query_b_ids, query_i_ids, query_kpt_ids))

    @torch.no_grad()
    def get_coarse_match_our(self, conf_matrix, data, query_b_ids, query_i_ids, query_kpt_ids):
        """Query-sparse constrained coarse matching on [K, S] conf_matrix.

        Spatial constraint limits each query's match to a search window around
        the previous frame's keypoint position (constraint_keypoints0).
        """
        K, S = conf_matrix.shape
        _device = conf_matrix.device
        h1c, w1c = int(data['hw1_c'][0]), int(data['hw1_c'][1])
        scale = data['hw0_i'][0] / data['hw0_c'][0]
        scale1 = data['hw1_i'][0] / data['hw1_c'][0]

        # 1. Border mask (image1 side only)
        if self.border_rm > 0:
            border_mask = torch.ones(h1c, w1c, dtype=torch.bool, device=_device)
            border_mask[:self.border_rm, :] = False
            border_mask[-self.border_rm:, :] = False
            border_mask[:, :self.border_rm] = False
            border_mask[:, -self.border_rm:] = False
            border_mask = border_mask.reshape(-1)  # [S]
        else:
            border_mask = torch.ones(S, dtype=torch.bool, device=_device)

        # 2. Candidate set: border + optional distance window + optional mask
        search_radius_pixel = data.get('search_radius_pixel', None)
        constrained = search_radius_pixel is not None and float(search_radius_pixel) > 0
        kpt0 = data['keypoints0']

        # Current instance mask (832 input space) -> whether each coarse grid point center lies inside the mask [S].
        # Only image1-side candidates are restricted; the mask shape is sampled at grid-point centers on the coarse grid resolution.
        mask1_cells = None
        m1 = data.get('match_mask1', None)
        if m1 is not None:
            m1 = m1.to(_device)
            if m1.dtype != torch.bool:
                m1 = m1 > 0
            h1i, w1i = int(data['hw1_i'][0]), int(data['hw1_i'][1])
            ys = torch.clamp(
                ((torch.arange(h1c, device=_device, dtype=torch.float32) + 0.5) * scale1).long(),
                0, h1i - 1)
            xs = torch.clamp(
                ((torch.arange(w1c, device=_device, dtype=torch.float32) + 0.5) * scale1).long(),
                0, w1i - 1)
            mask1_cells = m1[ys][:, xs].reshape(-1)  # [S]

        constraint_mask = None
        if K > 0 and constrained:
            search_radius_grid = int(np.ceil(float(search_radius_pixel) / float(scale1)))
            constraint_kpt0 = data.get('constraint_keypoints0', kpt0)

            # Build per-query constraint mask [K, S]
            constraint_mask = torch.zeros(K, S, dtype=torch.bool, device=_device)
            for k in range(K):
                b_id = query_b_ids[k].item()
                kpt_idx = query_kpt_ids[k].item()
                ckpt = constraint_kpt0[b_id][kpt_idx]
                ckpt_scaled = ckpt / scale1
                ckpt_rounded = traditional_round(ckpt_scaled).long()
                cx = int(ckpt_rounded[0].item())
                cy = int(ckpt_rounded[1].item())
                y_min = max(0, cy - search_radius_grid)
                y_max = min(h1c - 1, cy + search_radius_grid)
                x_min = max(0, cx - search_radius_grid)
                x_max = min(w1c - 1, cx + search_radius_grid)
                if y_min <= y_max and x_min <= x_max:
                    for y in range(y_min, y_max + 1):
                        constraint_mask[k, y * w1c + x_min: y * w1c + x_max + 1] = True
                else:
                    constraint_mask[k, :] = True  # window out of bounds: no constraint

        if K == 0:
            j_ids = torch.zeros(0, dtype=torch.long, device=_device)
            mconf = conf_matrix.new_zeros(0)
        elif mask1_cells is None:
            if constrained:
                # Combined mask: border & constraint
                combined_mask = border_mask[None, :] & constraint_mask  # [K, S]

                # Matching: if global argmax is in window, keep it; else find best in window
                orig_j = conf_matrix.argmax(dim=1)  # [K] — global argmax
                orig_in_window = combined_mask.gather(1, orig_j[:, None]).squeeze(1)  # [K]
                masked_conf = torch.where(combined_mask, conf_matrix,
                                          torch.full_like(conf_matrix, -INF))
                new_vals, new_j = masked_conf.max(dim=1)  # [K]
                empty = new_vals <= -INF + 1.0  # window fully masked
                j_ids = torch.where(orig_in_window | empty, orig_j, new_j)
                mconf = conf_matrix[torch.arange(K, device=_device), j_ids]
            else:
                # No constraint: per-query argmax with border mask
                match_conf = conf_matrix.masked_fill(~border_mask[None, :], -1e9)
                j_ids = match_conf.argmax(dim=1)  # [K]
                mconf = conf_matrix[torch.arange(K, device=_device), j_ids]
        else:
            # mask constraint: candidates = border ∩ (distance window) ∩ mask; if the row has no candidate at all, fall back to border-only,
            # guaranteeing that no row becomes all -inf.
            valid = border_mask[None, :].expand(K, S) & mask1_cells[None, :]
            if constrained:
                valid = valid & constraint_mask
            masked_conf = torch.where(valid, conf_matrix,
                                      torch.full_like(conf_matrix, -INF))
            new_vals, new_j = masked_conf.max(dim=1)  # [K]
            empty = new_vals <= -INF + 1.0
            if empty.any():
                fb_conf = conf_matrix.masked_fill(~border_mask[None, :], -1e9)
                fb_j = fb_conf.argmax(dim=1)
                new_j = torch.where(empty, fb_j, new_j)
            j_ids = new_j
            mconf = conf_matrix[torch.arange(K, device=_device), j_ids]

        b_ids = query_b_ids
        i_ids = query_i_ids
        gt_kpt_ids = query_kpt_ids

        # 3. Training padding with GT matches
        if self.training:
            num_gt_to_add = 20
            num_gt_available = len(data['spv_b_ids'])
            if num_gt_available > 0:
                num_gt_sample = min(num_gt_to_add, num_gt_available)
                gt_pad_indices = torch.randperm(num_gt_available, device=_device)[:num_gt_sample]
                mconf_gt = torch.zeros(num_gt_sample, device=_device)
                b_ids = torch.cat([b_ids, data['spv_b_ids'][gt_pad_indices]], dim=0)
                i_ids = torch.cat([i_ids, data['spv_i_ids'][gt_pad_indices]], dim=0)
                j_ids = torch.cat([j_ids, data['spv_j_ids'][gt_pad_indices]], dim=0)
                mconf = torch.cat([mconf, mconf_gt], dim=0)
                gt_kpt_ids = torch.cat([gt_kpt_ids, data['spv_kpt_indices'][gt_pad_indices]], dim=0)

        coarse_matches = {'b_ids': b_ids, 'i_ids': i_ids, 'j_ids': j_ids, 'gt_kpt_ids': gt_kpt_ids}

        # 4. Convert to original image resolution
        scale0 = scale * data['scale0'][b_ids] if 'scale0' in data else scale
        scale1_out = scale * data['scale1'][b_ids] if 'scale1' in data else scale
        mkpts0_c = torch.stack(
            [i_ids % data['hw0_c'][1], i_ids // data['hw0_c'][1]], dim=1) * scale0
        mkpts1_c = torch.stack(
            [j_ids % data['hw1_c'][1], j_ids // data['hw1_c'][1]], dim=1) * scale1_out

        m_bids = b_ids[mconf != 0] if mconf.numel() > 0 else b_ids
        if not self.training and gt_kpt_ids.numel() == len(b_ids):
            m_bids = b_ids
            _keep_all = slice(None)
        else:
            _keep_all = (mconf != 0) if mconf.numel() > 0 else slice(None)
        coarse_matches.update({
            'm_bids': m_bids,
            'mkpts0_c': mkpts0_c[_keep_all] if not isinstance(_keep_all, slice) or _keep_all == slice(None) else mkpts0_c,
            'mkpts1_c': mkpts1_c[_keep_all] if not isinstance(_keep_all, slice) or _keep_all == slice(None) else mkpts1_c,
            'mkpts0_c_all': mkpts0_c,
            'mkpts1_c_all': mkpts1_c,
            'mconf': mconf[_keep_all] if not isinstance(_keep_all, slice) or _keep_all == slice(None) else mconf,
        })

        return coarse_matches
