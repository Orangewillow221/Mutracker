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

class _tf32_matmul:
    """Temporarily enable TF32 for fp32 matmuls (A100 tensor cores).

    TF32 keeps fp32 storage and fp32 accumulation; only the multiply inputs
    are rounded to 10-bit mantissa.  No overflow risk (same 8-bit exponent as
    fp32), unlike fp16.  Typical error ~1e-4 relative, harmless for softmax
    denominators.  enable=False -> keep the current global flag (for exact
    fp32 equivalence tests).
    """
    def __init__(self, enable=True):
        self.enable = enable

    def __enter__(self):
        self.prev = torch.backends.cuda.matmul.allow_tf32
        if self.enable:
            torch.backends.cuda.matmul.allow_tf32 = True
        return self

    def __exit__(self, *exc):
        torch.backends.cuda.matmul.allow_tf32 = self.prev
        return False


class _ChunkedColLogSumExp(torch.autograd.Function):
    """logZ[b, j] = logsumexp_i( (feat_c0[b, i] . feat_c1[b, j]) / T )

    Streaming over row chunks of image0 (L dim) so the full [N, L, S]
    similarity matrix is never materialized (peak extra memory ~T_chunk*S).
    Backward recomputes P_col = exp(s - logZ) chunk-by-chunk; the query-row
    (numerator) gradients flow separately through the sparse sim_q autograd
    path in CoarseMatching.forward, and autograd sums both contributions,
    reproducing the exact dual-softmax gradient of the original dense impl.
    """

    CHUNK = 2048   # rows per chunk; 2048*10816*4B ~= 88 MB peak
    USE_TF32 = True  # set False in exactness tests

    @staticmethod
    def forward(ctx, feat_c0, feat_c1, temperature, mask_c0):
        N, L, C = feat_c0.shape
        S = feat_c1.shape[1]
        device = feat_c0.device
        with torch.no_grad(), _tf32_matmul(_ChunkedColLogSumExp.USE_TF32):
            m = torch.full((N, S), float('-inf'), device=device, dtype=torch.float32)
            acc = torch.zeros(N, S, device=device, dtype=torch.float32)
            for b in range(N):
                f1t = feat_c1[b].float().T.contiguous()          # [C, S]
                for i0 in range(0, L, _ChunkedColLogSumExp.CHUNK):
                    i1 = min(i0 + _ChunkedColLogSumExp.CHUNK, L)
                    s = (feat_c0[b, i0:i1].float() @ f1t) / temperature  # [t, S]
                    if mask_c0 is not None:
                        s = s.masked_fill(~mask_c0[b, i0:i1, None].bool(), float('-inf'))
                    new_m = torch.maximum(m[b], s.max(dim=0).values)
                    acc_b = acc[b] * torch.exp(m[b] - new_m) + \
                        torch.exp(s - new_m[None, :]).sum(dim=0)
                    acc[b] = torch.where(torch.isfinite(new_m), acc_b,
                                         torch.zeros_like(new_m))
                    m[b] = new_m
            # columns fully masked (m == -inf) keep logZ = -inf
            logZ = torch.where(torch.isfinite(m), m + torch.log(acc), m)
        ctx.save_for_backward(feat_c0, feat_c1, logZ, mask_c0)
        ctx.temperature = temperature
        return logZ

    @staticmethod
    def backward(ctx, grad_logZ):
        feat_c0, feat_c1, logZ, mask_c0 = ctx.saved_tensors
        T = ctx.temperature
        N, L, C = feat_c0.shape
        S = feat_c1.shape[1]
        grad_c0 = torch.zeros_like(feat_c0)
        grad_c1 = torch.zeros_like(feat_c1)
        with _tf32_matmul(_ChunkedColLogSumExp.USE_TF32):
            for b in range(N):
                g = torch.nan_to_num(grad_logZ[b].float(),
                                     nan=0.0, posinf=0.0, neginf=0.0)  # [S]
                lz = logZ[b]                                             # [S]
                f1 = feat_c1[b].float()                                  # [S, C]
                f1t = f1.T.contiguous()                                  # [C, S]
                g1_acc = torch.zeros(S, C, device=feat_c0.device, dtype=torch.float32)
                for i0 in range(0, L, _ChunkedColLogSumExp.CHUNK):
                    i1 = min(i0 + _ChunkedColLogSumExp.CHUNK, L)
                    s = (feat_c0[b, i0:i1].float() @ f1t) / T            # [t, S]
                    if mask_c0 is not None:
                        s = s.masked_fill(~mask_c0[b, i0:i1, None].bool(), float('-inf'))
                    # fully-masked column: exp(-inf - -inf) = nan -> 0
                    P = torch.nan_to_num(torch.exp(s - lz[None, :]), nan=0.0)
                    W = P * g[None, :]                                   # [t, S]
                    grad_c0[b, i0:i1] = (W @ f1 / T).to(feat_c0.dtype)
                    g1_acc += W.T @ feat_c0[b, i0:i1].float()
                grad_c1[b] = (g1_acc / T).to(feat_c1.dtype)
        return grad_c0, grad_c1, None, None


def grouped_col_softmax(sim_matrix, batch_ids, n_batch):
    """Column-wise softmax of [K, S] grouped by batch id (sparse dual-softmax).

    Reproduces F.softmax(full_[N,L,S], dim=1) restricted to the K query rows:
    for each batch b and image1 column s, normalize across only the K_b query
    rows of that batch.  Non-query image0 rows carry no keypoint supervision
    and are excluded from the sparse formulation.

    Columns where every query in a batch is masked (all -inf) would produce NaN
    from softmax; those are replaced by 0 since in the dual-softmax product the
    row factor is 0 there anyway.
    """
    col = torch.empty_like(sim_matrix)
    for b in range(n_batch):
        b_mask = (batch_ids == b)
        if not b_mask.any():
            continue
        col[b_mask] = F.softmax(sim_matrix[b_mask], dim=0)
    return torch.nan_to_num(col, nan=0.0)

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

    def _compute_queries(self, data):
        """Compute query indices from keypoints0 (inference path, no supervision).

        Iteration order MUST match compute_supervision_coarse_ours exactly:
        batch-by-batch, keypoint-by-keypoint, skipping out-of-bounds (image0).
        """
        _device = data['image0'].device
        _, _, H0, W0 = data['image0'].shape
        scale = data['hw0_i'][0] / data['hw0_c'][0]
        h0, w0 = int(H0 // scale), int(W0 // scale)

        kpt0 = data['keypoints0']
        N_batch = len(kpt0)
        lengths = torch.tensor([len(k) for k in kpt0], device=_device, dtype=torch.long)
        if lengths.sum() == 0:
            return (torch.empty(0, dtype=torch.long, device=_device),
                    torch.empty(0, dtype=torch.long, device=_device),
                    torch.empty(0, dtype=torch.long, device=_device))

        all_kpt0 = torch.cat(kpt0, dim=0)                       # [total_M, 2]
        b_offsets = torch.repeat_interleave(
            torch.arange(N_batch, device=_device), lengths)     # [total_M]
        kpt_offsets = torch.cat([torch.arange(l, device=_device) for l in lengths])

        p0_scaled = all_kpt0 / scale
        p0_rounded = traditional_round(p0_scaled).long()        # [total_M, 2]
        in_bounds = ((p0_rounded[:, 0] >= 0) & (p0_rounded[:, 0] < w0) &
                     (p0_rounded[:, 1] >= 0) & (p0_rounded[:, 1] < h0))
        p0_in = p0_rounded[in_bounds]
        gt_b_ids = b_offsets[in_bounds]
        gt_kpt_ids = kpt_offsets[in_bounds]
        gt_i_ids = p0_in[:, 0] + p0_in[:, 1] * w0              # [K]
        return gt_b_ids, gt_i_ids, gt_kpt_ids

    def forward(self, feat_c0, feat_c1, data, mask_c0=None, mask_c1=None):
        """Query-sparse coarse matching.

        Instead of computing the full [N, L, S] similarity matrix, only the K
        rows corresponding to GT/query keypoints are computed.  This reduces
        einsum FLOPs from O(N*L*S*C) to O(K*S*C) where K ≪ L (e.g. K≈21 vs
        L=10816 for 832² input at 1/8 resolution).

        The dual-softmax column normalization (softmax over L) is kept EXACT
        via _ChunkedColLogSumExp: the logsumexp denominator over all L image0
        rows is computed by streaming row chunks (TF32 GEMMs), so the conf
        scale and training dynamics match the original dense implementation
        while peak memory stays O(K*S + chunk*S).

        Args:
            feat_c0: [N, L, C]  feat_c1: [N, S, C]
            data: dict with 'hw0_c', 'hw1_c', 'hw0_i', 'hw1_i', 'keypoints0'
                  (optional 'query_b_ids'/'query_i_ids'/'query_kpt_ids' from supervision)
            mask_c0/mask_c1: [N, L/S] (optional)
        """
        N, L, S, C = feat_c0.size(0), feat_c0.size(1), feat_c1.size(1), feat_c0.size(2)

        # normalize
        feat_c0, feat_c1 = map(lambda feat: feat / feat.shape[-1]**.5,
                               [feat_c0, feat_c1])

        # 1. Get query indices (GT keypoint rows in image0)
        if 'query_b_ids' in data:
            query_b_ids = data['query_b_ids']
            query_i_ids = data['query_i_ids']
            query_kpt_ids = data['query_kpt_ids']
        else:
            query_b_ids, query_i_ids, query_kpt_ids = self._compute_queries(data)

        K = query_b_ids.numel()

        # 2. Compute sim_matrix only for K query rows (vs full [N, L, S])
        if K == 0:
            conf_matrix = torch.empty(0, S, device=feat_c0.device)
            data.update({'conf_matrix': conf_matrix})
            data.update(**self.get_coarse_match_our(
                conf_matrix, data, query_b_ids, query_i_ids, query_kpt_ids))
            return

        # 2. Compute sim_matrix only for K query rows (vs full [N, L, S]).
        #    CRITICAL: do NOT build feat_c1[query_b_ids] -> [K, S, C] (can be
        #    multiple GB when K is large).  Instead, loop over the (few) batch
        #    elements and compute feat_c1[b] @ feat_c0_queries_b.T -> [S, K_b],
        #    which only materializes small [S, K_b] intermediates.
        feat_c0_gt = feat_c0[query_b_ids, query_i_ids]  # [K, C]
        # sim_matrix must be fp32 (softmax needs fp32 precision).  The original
        # code used autocast(False) to force fp32 for the non-fp16matmul path.
        compute_dtype = feat_c0.dtype if self.fp16matmul else torch.float32
        sim_matrix = torch.empty(K, S, device=feat_c0.device, dtype=compute_dtype)
        with torch.autocast(enabled=self.fp16matmul, device_type='cuda'):
            for b in range(N):
                b_mask = (query_b_ids == b)
                if not b_mask.any():
                    continue
                # feat_c1[b]: [S, C], feat_c0_gt[b_mask]: [K_b, C] -> [S, K_b] -> [K_b, S]
                sim_matrix[b_mask] = (feat_c1[b] @ feat_c0_gt[b_mask].T).T / self.temperature
        del feat_c0_gt

        # Handle masks (per-query)
        if mask_c0 is not None:
            mask_c0_gt = mask_c0[query_b_ids, query_i_ids]  # [K]
            mask_c1_gt = mask_c1[query_b_ids]                # [K, S]
            fill_val = -1e4 if self.fp16matmul else -INF
            sim_matrix = sim_matrix.masked_fill(
                ~(mask_c0_gt[:, None] * mask_c1_gt).bool(), fill_val)

        # 3. Dual-softmax with EXACT full-L column normalization:
        #    row factor: softmax over S for each query (same as original dim=2)
        #    col factor: exp(sim_q - logZ), where logZ[b,j] = logsumexp over
        #                ALL L image0 rows (identical to the original dense
        #                dim=1 softmax), computed chunk-wise without
        #                materializing [N, L, S].
        if self.skip_softmax:
            conf_matrix = sim_matrix
        else:
            logZ = _ChunkedColLogSumExp.apply(
                feat_c0, feat_c1, self.temperature, mask_c0)  # [N, S] fp32
            conf_matrix = F.softmax(sim_matrix, dim=1) * \
                torch.exp(sim_matrix - logZ[query_b_ids])     # [K, S]
            # fully-masked columns (logZ=-inf, sim=-inf) -> nan -> 0
            conf_matrix = torch.nan_to_num(conf_matrix, nan=0.0)

        data.update({'conf_matrix': conf_matrix})
        data.update(**self.get_coarse_match_our(
            conf_matrix, data, query_b_ids, query_i_ids, query_kpt_ids))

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
    
    def get_coarse_match_our(self, conf_matrix, data, query_b_ids, query_i_ids, query_kpt_ids):
        """Query-sparse coarse matching on [K, S] conf_matrix.

        Args:
            conf_matrix: [K, S] per-query softmax over image1 coarse grid
            query_b_ids: [K] batch index per query
            query_i_ids: [K] coarse grid row index per query (original L space)
            query_kpt_ids: [K] original keypoint index per query
        """
        K, S = conf_matrix.shape
        _device = conf_matrix.device

        # 1. Per-query argmax over S (with optional border mask on image1 side)
        if K > 0:
            match_conf = conf_matrix
            if self.border_rm > 0:
                h1c, w1c = int(data['hw1_c'][0]), int(data['hw1_c'][1])
                border_mask = torch.ones(h1c, w1c, dtype=torch.bool, device=_device)
                border_mask[:self.border_rm, :] = False
                border_mask[-self.border_rm:, :] = False
                border_mask[:, :self.border_rm] = False
                border_mask[:, -self.border_rm:] = False
                border_mask = border_mask.reshape(-1)  # [S]
                match_conf = conf_matrix.masked_fill(~border_mask[None, :], -1e9)
            j_ids = match_conf.argmax(dim=1)  # [K]
            mconf = conf_matrix[torch.arange(K, device=_device), j_ids]  # [K]
        else:
            j_ids = torch.zeros(0, dtype=torch.long, device=_device)
            mconf = conf_matrix.new_zeros(0)

        b_ids = query_b_ids
        i_ids = query_i_ids
        gt_kpt_ids = query_kpt_ids

        # 2. Training padding with GT matches (same as before)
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

        # 3. Convert to original image resolution
        scale = data['hw0_i'][0] / data['hw0_c'][0]
        scale0 = scale * data['scale0'][b_ids] if 'scale0' in data else scale
        scale1 = scale * data['scale1'][b_ids] if 'scale1' in data else scale
        mkpts0_c = torch.stack(
            [i_ids % data['hw0_c'][1], i_ids // data['hw0_c'][1]], dim=1) * scale0
        mkpts1_c = torch.stack(
            [j_ids % data['hw1_c'][1], j_ids // data['hw1_c'][1]], dim=1) * scale1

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