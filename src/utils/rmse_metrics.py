"""NN-endpoint RMSE helpers for LoFTR validation / offline eval."""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import torch


def _to_numpy(x: Any) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy().astype(np.float32)
    return np.asarray(x, dtype=np.float32)


def _sample_errs(batch: Dict, b: int, *, prefer_native: bool) -> np.ndarray:
    H, W = batch["image0"].shape[-2:]

    use_native = (
        prefer_native
        and "keypoints0_native" in batch
        and "keypoints1_native" in batch
        and "original_size0" in batch
        and "original_size1" in batch
    )

    if use_native:
        kpts0_np = _to_numpy(batch["keypoints0_native"][b])
        kpts1_np = _to_numpy(batch["keypoints1_native"][b])
        ow0, oh0 = batch["original_size0"][b]
        ow1, oh1 = batch["original_size1"][b]
        sx0, sy0 = float(ow0) / float(W), float(oh0) / float(H)
        sx1, sy1 = float(ow1) / float(W), float(oh1) / float(H)
        diag = float(np.sqrt(float(ow1) ** 2 + float(oh1) ** 2))
    else:
        kpts0_np = _to_numpy(batch["keypoints0"][b])
        kpts1_np = _to_numpy(batch["keypoints1"][b])
        sx0 = sy0 = sx1 = sy1 = 1.0
        diag = float(np.sqrt(H * H + W * W))

    if kpts0_np.shape[0] == 0:
        return np.zeros((0,), dtype=np.float32)

    m_bids = batch["m_bids"]
    sample_mask = m_bids == b
    mkpts0 = batch["mkpts0_f"][sample_mask].detach().cpu().numpy()
    mkpts1 = batch["mkpts1_f"][sample_mask].detach().cpu().numpy()

    n_kpt = min(kpts0_np.shape[0], kpts1_np.shape[0])
    kpts0_np = kpts0_np[:n_kpt]
    kpts1_np = kpts1_np[:n_kpt]

    if mkpts0.shape[0] == 0:
        return np.full((n_kpt,), diag, dtype=np.float32)

    if use_native:
        mkpts0 = mkpts0.copy()
        mkpts0[:, 0] *= sx0
        mkpts0[:, 1] *= sy0
        mkpts1 = mkpts1.copy()
        mkpts1[:, 0] *= sx1
        mkpts1[:, 1] *= sy1

    d2 = ((kpts0_np[:, None, :] - mkpts0[None, :, :]) ** 2).sum(axis=-1)
    nn_idx = np.argmin(d2, axis=1)
    pred1 = mkpts1[nn_idx]
    return np.linalg.norm(pred1 - kpts1_np, axis=1).astype(np.float32)


def nn_endpoint_errors_per_sample(batch: Dict, *, prefer_native: bool = True) -> List[np.ndarray]:
    """Return a list of per-keypoint error arrays, one per batch item."""
    bs = batch["image0"].size(0)
    return [_sample_errs(batch, b, prefer_native=prefer_native) for b in range(bs)]


def nn_endpoint_errors(batch: Dict, *, prefer_native: bool = True) -> np.ndarray:
    """Per-keypoint L2 errors between predicted image1 endpoints and GT.

    When the batch carries ``keypoints*_native`` and ``original_size*`` (from
    ``TestDataset``), errors are computed in **original crop pixel space**.
    Otherwise (e.g. synthetic ``PairAugValDataset`` at 832×832) errors stay in
    model input resolution.
    """
    errs_list = nn_endpoint_errors_per_sample(batch, prefer_native=prefer_native)
    errs_list = [e for e in errs_list if e.size > 0]
    if not errs_list:
        return np.zeros((0,), dtype=np.float32)
    return np.concatenate(errs_list, axis=0)
