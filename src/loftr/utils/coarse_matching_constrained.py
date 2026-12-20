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

from .coarse_matching import mask_border, mask_border_with_padding, traditional_round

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

    def forward(self, feat_c0, feat_c1, data, mask_c0=None, mask_c1=None):
        N, L, S, C = feat_c0.size(0), feat_c0.size(1), feat_c1.size(1), feat_c0.size(2)

        # normalize
        feat_c0, feat_c1 = map(lambda feat: feat / feat.shape[-1] ** .5, [feat_c0, feat_c1])

        if self.fp16matmul:
            sim_matrix = torch.einsum("nlc,nsc->nls", feat_c0, feat_c1) / self.temperature
            del feat_c0, feat_c1
            if mask_c0 is not None:
                sim_matrix = sim_matrix.masked_fill(
                    ~(mask_c0[..., None] * mask_c1[:, None]).bool(), -1e4)
        else:
            with torch.autocast(enabled=False, device_type='cuda'):
                sim_matrix = torch.einsum("nlc,nsc->nls", feat_c0, feat_c1) / self.temperature
                del feat_c0, feat_c1
                if mask_c0 is not None:
                    sim_matrix = sim_matrix.float().masked_fill(
                        ~(mask_c0[..., None] * mask_c1[:, None]).bool(), -INF)

        if self.skip_softmax:
            sim_matrix = sim_matrix
        else:
            sim_matrix = F.softmax(sim_matrix, 1) * F.softmax(sim_matrix, 2)

        data.update({'conf_matrix': sim_matrix})
        data.update(**self.get_coarse_match_our(sim_matrix, data))

    @torch.no_grad()
    def get_coarse_match_our(self, conf_matrix, data):
        """
        Output keys are exactly the same as CoarseMatching.get_coarse_match_our.
        batch must contain: 'keypoints0'; optional 'search_radius_pixel', 'constraint_keypoints0'.
        """
        axes_lengths = {
            'h0c': data['hw0_c'][0],
            'w0c': data['hw0_c'][1],
            'h1c': data['hw1_c'][0],
            'w1c': data['hw1_c'][1]
        }
        _device = conf_matrix.device
        h0c, w0c = int(axes_lengths['h0c']), int(axes_lengths['w0c'])
        h1c, w1c = int(axes_lengths['h1c']), int(axes_lengths['w1c'])

        scale = data['hw0_i'][0] / data['hw0_c'][0]
        scale1 = data['hw1_i'][0] / data['hw1_c'][0]

        # 1. keypoints0 -> coarse grid rows (row-by-row identical to the original)
        gt_b_ids, gt_i_ids, gt_kpt_ids = [], [], []
        kpt0 = data['keypoints0']
        for i in range(len(kpt0)):
            pt0 = kpt0[i]
            for j in range(len(pt0)):
                p0 = pt0[j]
                p0_scaled = p0 / scale
                p0_rounded = traditional_round(p0_scaled).long()
                if (p0_rounded[0] < 0 or p0_rounded[0] >= w0c or
                        p0_rounded[1] < 0 or p0_rounded[1] >= h0c):
                    continue
                gt_i_ids.append(int(p0_rounded[0] + p0_rounded[1] * w0c))
                gt_b_ids.append(i)
                gt_kpt_ids.append(j)

        gt_i_ids = torch.tensor(gt_i_ids, dtype=torch.long, device=_device)
        gt_b_ids = torch.tensor(gt_b_ids, dtype=torch.long, device=_device)
        gt_kpt_ids = torch.tensor(gt_kpt_ids, dtype=torch.long, device=_device)

        # 2. Candidate window mask (on image1)
        mask = torch.zeros_like(conf_matrix, device=_device, dtype=torch.bool)
        search_radius_pixel = data.get('search_radius_pixel', None)
        constrained = search_radius_pixel is not None and float(search_radius_pixel) > 0

        if constrained and len(gt_b_ids) > 0:
            search_radius_grid = int(np.ceil(float(search_radius_pixel) / float(scale1)))
            # Constraint center: previous frame result; fall back to the current keypoint if absent
            constraint_kpt0 = data.get('constraint_keypoints0', kpt0)

            for b_id, i_id, kpt_idx in zip(gt_b_ids.tolist(), gt_i_ids.tolist(), gt_kpt_ids.tolist()):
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
                        # j_id = x + y * w1c, x is contiguous -> slice assignment can be used
                        mask[b_id, i_id, y * w1c + x_min: y * w1c + x_max + 1] = True
                else:
                    # Window entirely out of bounds: this row degrades to unconstrained
                    mask[b_id, i_id, :] = True
        else:
            mask[gt_b_ids, gt_i_ids, :] = True

        # 3. border removal (identical to the original)
        mask = rearrange(mask, 'b (h0c w0c) (h1c w1c) -> b h0c w0c h1c w1c', **axes_lengths)
        if 'mask0' not in data:
            mask_border(mask, self.border_rm, False)
        else:
            mask_border_with_padding(mask, self.border_rm, False,
                                     data['mask0'], data['mask1'])
        mask = rearrange(mask, 'b h0c w0c h1c w1c -> b (h0c w0c) (h1c w1c)', **axes_lengths)

        # 4. Per-row selection:
        #   constrained mode: original argmax inside the window -> keep; otherwise take max inside the window; empty window -> take row argmax
        #   unconstrained mode: identical to the original behavior, but every row has at least 1 candidate (take row argmax if the mask row is all False)
        # Keypoint query: never drop rows via thr / border in any case, so output rows == input keypoints
        orig_vals, orig_idx = conf_matrix.max(dim=2)  # [N, L]
        b_ids, i_ids = gt_b_ids, gt_i_ids
        if len(gt_b_ids) == 0:
            j_ids = orig_idx.new_zeros(0)
        elif constrained:
            row_mask = mask[b_ids, i_ids]                      # [M, S]
            row_conf = conf_matrix[b_ids, i_ids]               # [M, S]
            orig_j = orig_idx[b_ids, i_ids]                    # [M]
            use_orig = row_mask.gather(1, orig_j[:, None]).squeeze(1)
            masked_conf = torch.where(row_mask, row_conf, torch.full_like(row_conf, -INF))
            new_vals, new_j = masked_conf.max(dim=1)
            # Window completely cropped away by border (all -inf): fall back to the original row argmax
            empty = new_vals <= -INF + 1.0
            j_ids = torch.where(use_orig | empty, orig_j, new_j)
        else:
            row_conf = conf_matrix[b_ids, i_ids]               # [M, S]
            row_max = row_conf.max(dim=1, keepdim=True)[0]
            sel = (row_conf == row_max) & mask[b_ids, i_ids]   # [M, S]
            # If this mask row has no True, fall back to the row argmax to avoid mismatches caused by the default j=0
            orig_j_here = orig_idx[b_ids, i_ids]
            any_sel = sel.any(dim=1)
            j_ids = torch.where(any_sel, sel.max(dim=1)[1], orig_j_here)

        mconf = conf_matrix[b_ids, i_ids, j_ids] if len(b_ids) > 0 else conf_matrix.new_zeros(0)

        # 5. training: mix in GT matches (identical to the original; used by the training path only)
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

        # 6. Map back to the original image resolution (identical to the original)
        scale0 = scale * data['scale0'][b_ids] if 'scale0' in data else scale
        scale1_out = scale * data['scale1'][b_ids] if 'scale1' in data else scale
        mkpts0_c = torch.stack(
            [i_ids % data['hw0_c'][1], i_ids // data['hw0_c'][1]], dim=1) * scale0
        mkpts1_c = torch.stack(
            [j_ids % data['hw1_c'][1], j_ids // data['hw1_c'][1]], dim=1) * scale1_out

        m_bids = b_ids[mconf != 0] if len(mconf) > 0 else b_ids
        # Keypoint-query inference path: do not drop mconf==0 rows, so fine output length == number of keypoints
        if not self.training and gt_kpt_ids.numel() == len(b_ids):
            m_bids = b_ids
            _keep_all = slice(None)
        else:
            _keep_all = (mconf != 0) if len(mconf) > 0 else slice(None)
        coarse_matches.update({
            'm_bids': m_bids,
            'mkpts0_c': mkpts0_c[_keep_all] if not isinstance(_keep_all, slice) or _keep_all == slice(None) else mkpts0_c,
            'mkpts1_c': mkpts1_c[_keep_all] if not isinstance(_keep_all, slice) or _keep_all == slice(None) else mkpts1_c,
            'mkpts0_c_all': mkpts0_c,
            'mkpts1_c_all': mkpts1_c,
            'mconf': mconf[_keep_all] if not isinstance(_keep_all, slice) or _keep_all == slice(None) else mconf,
        })

        return coarse_matches
