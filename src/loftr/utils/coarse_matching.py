import torch
import torch.nn as nn
import torch.nn.functional as F
from einops.einops import rearrange, repeat

from loguru import logger
import numpy as np
import warnings

warnings.filterwarnings("ignore", message=".*__floordiv__ is deprecated.*")
INF = 1e9

def traditional_round(x):
    return torch.floor(x+0.5)

def mask_border(m, b: int, v):
    """ Mask borders with value
    Args:
        m (torch.Tensor): [N, H0, W0, H1, W1]
        b (int)
        v (m.dtype)
    """
    if b <= 0:
        return

    m[:, :b] = v
    m[:, :, :b] = v
    m[:, :, :, :b] = v
    m[:, :, :, :, :b] = v
    m[:, -b:] = v
    m[:, :, -b:] = v
    m[:, :, :, -b:] = v
    m[:, :, :, :, -b:] = v


def mask_border_with_padding(m, bd, v, p_m0, p_m1):
    if bd <= 0:
        return

    m[:, :bd] = v
    m[:, :, :bd] = v
    m[:, :, :, :bd] = v
    m[:, :, :, :, :bd] = v

    h0s, w0s = p_m0.sum(1).max(-1)[0].int(), p_m0.sum(-1).max(-1)[0].int()
    h1s, w1s = p_m1.sum(1).max(-1)[0].int(), p_m1.sum(-1).max(-1)[0].int()
    for b_idx, (h0, w0, h1, w1) in enumerate(zip(h0s, w0s, h1s, w1s)):
        m[b_idx, h0 - bd:] = v
        m[b_idx, :, w0 - bd:] = v
        m[b_idx, :, :, h1 - bd:] = v
        m[b_idx, :, :, :, w1 - bd:] = v


def compute_max_candidates(p_m0, p_m1):
    """Compute the max candidates of all pairs within a batch
    
    Args:
        p_m0, p_m1 (torch.Tensor): padded masks
    """
    h0s, w0s = p_m0.sum(1).max(-1)[0], p_m0.sum(-1).max(-1)[0]
    h1s, w1s = p_m1.sum(1).max(-1)[0], p_m1.sum(-1).max(-1)[0]
    max_cand = torch.sum(
        torch.min(torch.stack([h0s * w0s, h1s * w1s], -1), -1)[0])
    return max_cand

class CoarseMatching(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        # general config
        self.thr = config['thr']
        self.border_rm = config['border_rm']
        self.temperature = config['dsmax_temperature']
        self.skip_softmax = config['skip_softmax']
        self.fp16matmul = config['fp16matmul']
        # -- # for trainig fine-level LoFTR
        self.train_coarse_percent = config['train_coarse_percent']
        self.train_pad_num_gt_min = config['train_pad_num_gt_min']

    def forward(self, feat_c0, feat_c1, data, mask_c0=None, mask_c1=None):
        """
        Args:
            feat0 (torch.Tensor): [N, L, C]
            feat1 (torch.Tensor): [N, S, C]
            data (dict)
            mask_c0 (torch.Tensor): [N, L] (optional)
            mask_c1 (torch.Tensor): [N, S] (optional)
        Update:
            data (dict): {
                'b_ids' (torch.Tensor): [M'],
                'i_ids' (torch.Tensor): [M'],
                'j_ids' (torch.Tensor): [M'],
                'm_bids' (torch.Tensor): [M],
                'mkpts0_c' (torch.Tensor): [M, 2],
                'mkpts1_c' (torch.Tensor): [M, 2],
                'mconf' (torch.Tensor): [M]}
            NOTE: M' != M during training.
        """
        N, L, S, C = feat_c0.size(0), feat_c0.size(1), feat_c1.size(1), feat_c0.size(2)

        # normalize
        # logger.info(f"[CoarseMatching] feat_c0 (before norm) - max: {feat_c0.max():.4f}, min: {feat_c0.min():.4f}, mean: {feat_c0.mean():.4f}, std: {feat_c0.std():.4f}")
        feat_c0, feat_c1 = map(lambda feat: feat / feat.shape[-1]**.5,
                               [feat_c0, feat_c1])
        # logger.info(f"[CoarseMatching] feat_c0 (after norm) - max: {feat_c0.max():.4f}, min: {feat_c0.min():.4f}, mean: {feat_c0.mean():.4f}, std: {feat_c0.std():.4f}")

        if self.fp16matmul:
            sim_matrix = torch.einsum("nlc,nsc->nls", feat_c0,
                                    feat_c1) / self.temperature
            del feat_c0, feat_c1
            if mask_c0 is not None:
                sim_matrix = sim_matrix.masked_fill(
                    ~(mask_c0[..., None] * mask_c1[:, None]).bool(),
                    -1e4
                    )
        else:
            with torch.autocast(enabled=False, device_type='cuda'):
                sim_matrix = torch.einsum("nlc,nsc->nls", feat_c0,
                                        feat_c1) / self.temperature
                del feat_c0, feat_c1
                if mask_c0 is not None:
                    sim_matrix = sim_matrix.float().masked_fill(
                        ~(mask_c0[..., None] * mask_c1[:, None]).bool(),
                        -INF
                        )
        # Debug: check values before/after softmax
        # logger.info(f"[CoarseMatching] sim_matrix (before softmax) - max: {sim_matrix.max():.4f}, min: {sim_matrix.min():.4f}, mean: {sim_matrix.mean():.4f}")

        if self.skip_softmax:
            sim_matrix = sim_matrix
        else:
            sim_matrix = F.softmax(sim_matrix, 1) * F.softmax(sim_matrix, 2)

        # logger.info(f"[CoarseMatching] conf_matrix (after softmax) - max: {sim_matrix.max():.4f}, min: {sim_matrix.min():.4f}, mean: {sim_matrix.mean():.4f}")
        # logger.info(f"[CoarseMatching] number of elements in conf_matrix greater than 0.01: {(sim_matrix > 0.01).sum().item()} / {sim_matrix.numel()}")

        data.update({'conf_matrix': sim_matrix})

        # predict coarse matches from conf_matrix
        data.update(**self.get_coarse_match_our(sim_matrix, data))

    @torch.no_grad()
    def get_coarse_match(self, conf_matrix, data):
        """
        Args:
            conf_matrix (torch.Tensor): [N, L, S]
            data (dict): with keys ['hw0_i', 'hw1_i', 'hw0_c', 'hw1_c']
        Returns:
            coarse_matches (dict): {
                'b_ids' (torch.Tensor): [M'],
                'i_ids' (torch.Tensor): [M'],
                'j_ids' (torch.Tensor): [M'],
                'm_bids' (torch.Tensor): [M],
                'mkpts0_c' (torch.Tensor): [M, 2],
                'mkpts1_c' (torch.Tensor): [M, 2],
                'mconf' (torch.Tensor): [M]}
        """
        axes_lengths = {
            'h0c': data['hw0_c'][0],
            'w0c': data['hw0_c'][1],
            'h1c': data['hw1_c'][0],
            'w1c': data['hw1_c'][1]
        }
        _device = conf_matrix.device
        # 1. confidence thresholding
        mask = conf_matrix > self.thr
        mask = rearrange(mask, 'b (h0c w0c) (h1c w1c) -> b h0c w0c h1c w1c',
                         **axes_lengths)

        if 'mask0' not in data:
            mask_border(mask, self.border_rm, False)
        else:
            mask_border_with_padding(mask, self.border_rm, False,
                                     data['mask0'], data['mask1'])
        mask = rearrange(mask, 'b h0c w0c h1c w1c -> b (h0c w0c) (h1c w1c)',
                         **axes_lengths)
            
        # 2. mutual nearest
        mask = mask \
            * (conf_matrix == conf_matrix.max(dim=2, keepdim=True)[0]) \
            * (conf_matrix == conf_matrix.max(dim=1, keepdim=True)[0])

        # 3. find all valid coarse matches
        # this only works when at most one `True` in each row
        mask_v, all_j_ids = mask.max(dim=2)
        b_ids, i_ids = torch.where(mask_v)
        j_ids = all_j_ids[b_ids, i_ids]
        mconf = conf_matrix[b_ids, i_ids, j_ids]

        # 4. Random sampling of training samples for fine-level LoFTR
        # (optional) pad samples with gt coarse-level matches
        if self.training:
            # NOTE:
            # The sampling is performed across all pairs in a batch without manually balancing
            # #samples for fine-level increases w.r.t. batch_size
            if 'mask0' not in data:
                num_candidates_max = mask.size(0) * max(
                    mask.size(1), mask.size(2))
            else:
                num_candidates_max = compute_max_candidates(
                    data['mask0'], data['mask1'])
            num_matches_train = int(num_candidates_max *
                                    self.train_coarse_percent)
            num_matches_pred = len(b_ids)
            assert self.train_pad_num_gt_min < num_matches_train, "min-num-gt-pad should be less than num-train-matches"

            # pred_indices is to select from prediction
            if num_matches_pred <= num_matches_train - self.train_pad_num_gt_min:
                pred_indices = torch.arange(num_matches_pred, device=_device)
            else:
                pred_indices = torch.randint(
                    num_matches_pred,
                    (num_matches_train - self.train_pad_num_gt_min, ),
                    device=_device)

            # gt_pad_indices is to select from gt padding. e.g. max(3787-4800, 200)
            gt_pad_indices = torch.randint(
                    len(data['spv_b_ids']),
                    (max(num_matches_train - num_matches_pred,
                        self.train_pad_num_gt_min), ),
                    device=_device)
            mconf_gt = torch.zeros(len(data['spv_b_ids']), device=_device)  # set conf of gt paddings to all zero

            b_ids, i_ids, j_ids, mconf = map(
                lambda x, y: torch.cat([x[pred_indices], y[gt_pad_indices]],
                                       dim=0),
                *zip([b_ids, data['spv_b_ids']], [i_ids, data['spv_i_ids']],
                     [j_ids, data['spv_j_ids']], [mconf, mconf_gt]))

        # These matches select patches that feed into fine-level network
        coarse_matches = {'b_ids': b_ids, 'i_ids': i_ids, 'j_ids': j_ids}

        # 4. Update with matches in original image resolution
        scale = data['hw0_i'][0] / data['hw0_c'][0]

        scale0 = scale * data['scale0'][b_ids] if 'scale0' in data else scale
        scale1 = scale * data['scale1'][b_ids] if 'scale1' in data else scale
        mkpts0_c = torch.stack(
            [i_ids % data['hw0_c'][1], i_ids // data['hw0_c'][1]],
            dim=1) * scale0
        mkpts1_c = torch.stack(
            [j_ids % data['hw1_c'][1], j_ids // data['hw1_c'][1]],
            dim=1) * scale1

        m_bids = b_ids[mconf != 0]        
        # These matches is the current prediction (for visualization)
        coarse_matches.update({
            'm_bids': m_bids,  # mconf == 0 => gt matches
            'mkpts0_c': mkpts0_c[mconf != 0],
            'mkpts1_c': mkpts1_c[mconf != 0],
            'mconf': mconf[mconf != 0]
        })

        return coarse_matches
    
    def get_coarse_match_our(self, conf_matrix, data):
        """
        Args:
            conf_matrix (torch.Tensor): [N, L, S]
            data (dict): with keys ['hw0_i', 'hw1_i', 'hw0_c', 'hw1_c']
        Returns:
            coarse_matches (dict): {
                'b_ids' (torch.Tensor): [M'],
                'i_ids' (torch.Tensor): [M'],
                'j_ids' (torch.Tensor): [M'],
                'm_bids' (torch.Tensor): [M],
                'mkpts0_c' (torch.Tensor): [M, 2],
                'mkpts1_c' (torch.Tensor): [M, 2],
                'mconf' (torch.Tensor): [M]}
            NOTE: M' != M during training.
        """
        axes_lengths = {
            'h0c': data['hw0_c'][0],
            'w0c': data['hw0_c'][1],
            'h1c': data['hw1_c'][0],
            'w1c': data['hw1_c'][1]
        }
        _device = conf_matrix.device
        # 1. confidence thresholding
        N, _, H0, W0 = data['image0'].shape
        _, _, H1, W1 = data['image1'].shape
        scale = data['hw0_i'][0] / data['hw0_c'][0]
        h0, w0, h1, w1 = map(lambda x: x // scale, [H0, W0, H1, W1])
        gt_b_ids=[]
        gt_i_ids=[]
        gt_kpt_ids=[]  # Added: records the keypoint index within the batch
        kpt0=data['keypoints0']
        for i in range(len(kpt0)):
            pt0=kpt0[i]
            for j in range(len(pt0)):
                p0=pt0[j]
                p0_scaled = p0 / scale  # [x, y]
                p0_rounded = traditional_round(p0_scaled).long()

                # Add coarse grid boundary check
                if (p0_rounded[0] < 0 or p0_rounded[0] >= w0 or
                    p0_rounded[1] < 0 or p0_rounded[1] >= h0):
                    continue  # Skip out-of-bounds keypoints

                gt_i_ids.append(int(p0_rounded[0] + p0_rounded[1] * w0))
                gt_b_ids.append(i)
                gt_kpt_ids.append(j)  # Record keypoint index
        gt_i_ids = torch.tensor(gt_i_ids, dtype=torch.long, device=_device)
        gt_b_ids = torch.tensor(gt_b_ids, dtype=torch.long, device=_device)
        gt_kpt_ids = torch.tensor(gt_kpt_ids, dtype=torch.long, device=_device)
        # We need to build the mask from the input keypoints

        mask=torch.zeros_like(conf_matrix,device=_device,dtype=torch.bool)
        mask[gt_b_ids,gt_i_ids,:]=1
        mask = rearrange(mask, 'b (h0c w0c) (h1c w1c) -> b h0c w0c h1c w1c',
                         **axes_lengths)
        # Border mask is commented out because we use GT keypoints and do not need to filter border points
        if 'mask0' not in data:#mask out border points
            mask_border(mask, self.border_rm, False)
        else:
            mask_border_with_padding(mask, self.border_rm, False,
                                     data['mask0'], data['mask1'])
        mask = rearrange(mask, 'b h0c w0c h1c w1c -> b (h0c w0c) (h1c w1c)',
                         **axes_lengths)

        mask = mask \
            * (conf_matrix == conf_matrix.max(dim=2, keepdim=True)[0])

        # Keypoint-query safety net: ensure each gt row has at least one True match
        # (ignores confidence thr / border mask) by forcing the row argmax column.
        # This guarantees the number of coarse matches equals the number of input keypoints.
        if gt_b_ids.numel() > 0 and conf_matrix.numel() > 0:
            _row_argmax = conf_matrix[gt_b_ids, gt_i_ids].argmax(dim=1)  # [M]
            _row_has_true = mask[gt_b_ids, gt_i_ids].any(dim=1)
            _fb = gt_b_ids[~_row_has_true]
            _fi = gt_i_ids[~_row_has_true]
            _fj = _row_argmax[~_row_has_true]
            if _fb.numel() > 0:
                mask[_fb, _fi, _fj] = True

        # 3. find all valid coarse matches
        # this only works when at most one `True` in each row
        mask_v, all_j_ids = mask.max(dim=2)
        b_ids, i_ids = gt_b_ids,gt_i_ids
        j_ids = all_j_ids[b_ids, i_ids]
        mconf = conf_matrix[b_ids, i_ids, j_ids]
        # logger.info(f"before length is \'{len(b_ids)}\' ")#250

        # 4. Random sampling of training samples for fine-level LoFTR
        # (optional) pad samples with gt coarse-level matches
        if self.training:
            # Always mix in 5 GT matches
            num_gt_to_add = 20
            num_gt_available = len(data['spv_b_ids'])

            if num_gt_available > 0:
                # Randomly pick 5 from the GT (if fewer than 5 GT exist, use all of them)
                num_gt_sample = min(num_gt_to_add, num_gt_available)
                gt_pad_indices = torch.randperm(num_gt_available, device=_device)[:num_gt_sample]

                # GT confidence is set to 0 (used to distinguish them)
                mconf_gt = torch.zeros(num_gt_sample, device=_device)

                # Concatenate predicted matches with GT matches
                b_ids = torch.cat([b_ids, data['spv_b_ids'][gt_pad_indices]], dim=0)
                i_ids = torch.cat([i_ids, data['spv_i_ids'][gt_pad_indices]], dim=0)
                j_ids = torch.cat([j_ids, data['spv_j_ids'][gt_pad_indices]], dim=0)
                mconf = torch.cat([mconf, mconf_gt], dim=0)
                # Mix in kpt_ids in the same way
                gt_kpt_ids = torch.cat([gt_kpt_ids, data['spv_kpt_indices'][gt_pad_indices]], dim=0)

        # These matches select patches that feed into fine-level network
        # logger.info(f"after length is \'{len(b_ids)}\' ")#255
        coarse_matches = {'b_ids': b_ids, 'i_ids': i_ids, 'j_ids': j_ids, 'gt_kpt_ids': gt_kpt_ids}

        # 4. Update with matches in original image resolution
        scale = data['hw0_i'][0] / data['hw0_c'][0]

        scale0 = scale * data['scale0'][b_ids] if 'scale0' in data else scale
        scale1 = scale * data['scale1'][b_ids] if 'scale1' in data else scale
        mkpts0_c = torch.stack(
            [i_ids % data['hw0_c'][1], i_ids // data['hw0_c'][1]],
            dim=1) * scale0
        mkpts1_c = torch.stack(
            [j_ids % data['hw1_c'][1], j_ids // data['hw1_c'][1]],
            dim=1) * scale1

        m_bids = b_ids[mconf != 0]
        # Keypoint-query (get_coarse_match_our) inference path: do NOT drop rows by
        # mconf==0 on the filtered tensors. Otherwise fine-level output length would be
        # smaller than the number of keypoint queries and we'd lose the 1:1 alignment
        # with gt_kpt_ids. Only apply the filter during training (where 0-mconf GT padding
        # is intentional).
        if not self.training and gt_kpt_ids.numel() == len(b_ids):
            m_bids = b_ids
            _keep_all = slice(None)
        else:
            _keep_all = (mconf != 0)
        # These matches is the current prediction (for visualization)
        coarse_matches.update({
            'm_bids': m_bids,  # mconf == 0 => gt matches (training only)
            'mkpts0_c': mkpts0_c[_keep_all],  # filtered version, used by fine matching, length == gt_kpt_ids
            'mkpts1_c': mkpts1_c[_keep_all],
            'mkpts0_c_all': mkpts0_c,  # unfiltered version, length matches b_ids, gt_kpt_ids
            'mkpts1_c_all': mkpts1_c,
            'mconf': mconf[_keep_all]
        })

        return coarse_matches