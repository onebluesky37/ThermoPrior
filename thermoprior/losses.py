"""Composite field loss functions and reproducibility helpers for ThermoPrior."""

import random

import numpy as np
import torch
import torch.nn.functional as F


def set_seed(seed: int) -> None:
    """Set random seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def censoring_aware_mse_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    is_censored_high: torch.Tensor,
) -> torch.Tensor:
    """Censoring-aware mean squared error accounting for experimental dynamic-range bounds."""
    err = pred - target
    eff_err = torch.where(is_censored_high, torch.clamp(err, max=0.0), err)
    return (eff_err ** 2).mean()


def within_protein_corr_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """One minus within-protein Pearson correlation."""
    if len(pred) < 4:
        return torch.tensor(0.0, device=pred.device)
    pc = pred - pred.mean()
    yc = target - target.mean()
    denom = (pc.norm() * yc.norm()).clamp(min=1e-6)
    return 1.0 - (pc * yc).sum() / denom


def sampled_pairwise_contrast_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    uncensored_mask: torch.Tensor,
    n_pairs: int = 2048,
    delta: float = 2.0,
) -> torch.Tensor:
    """Huber loss on pairwise difference errors over randomly sampled mutation pairs."""
    valid_idx = uncensored_mask.nonzero(as_tuple=True)[0]
    n = len(valid_idx)
    if n < 4:
        return torch.tensor(0.0, device=pred.device)
    i1 = valid_idx[torch.randint(0, n, (n_pairs,), device=pred.device)]
    i2 = valid_idx[torch.randint(0, n, (n_pairs,), device=pred.device)]
    return F.huber_loss(pred[i1] - pred[i2], target[i1] - target[i2], delta=delta)


def within_site_contrast_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    pos: torch.Tensor,
    uncensored_mask: torch.Tensor,
    seq_len: int,
    delta: float = 1.5,
) -> torch.Tensor:
    """Huber loss aligning site-centered mutation profiles at sites with >= 3 mutations."""
    p = pred[uncensored_mask]
    y = target[uncensored_mask]
    idx = pos[uncensored_mask]
    if len(p) < 8:
        return torch.tensor(0.0, device=pred.device)
    counts = torch.zeros(seq_len, device=pred.device, dtype=pred.dtype)
    counts.index_add_(0, idx, torch.ones_like(p))
    valid_pos = counts >= 3
    if not valid_pos.any():
        return torch.tensor(0.0, device=pred.device)
    p_sum = torch.zeros(seq_len, device=pred.device, dtype=pred.dtype)
    y_sum = torch.zeros(seq_len, device=pred.device, dtype=pred.dtype)
    p_sum.index_add_(0, idx, p)
    y_sum.index_add_(0, idx, y)
    p_mean = p_sum / counts.clamp(min=1.0)
    y_mean = y_sum / counts.clamp(min=1.0)
    m = valid_pos[idx]
    return F.huber_loss(p[m] - p_mean[idx[m]], y[m] - y_mean[idx[m]], delta=delta)


def compute_field_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    pos: torch.Tensor,
    is_censored: torch.Tensor,
    seq_len: int,
    lambda_corr: float = 0.30,
    lambda_pair: float = 0.15,
    lambda_site: float = 0.20,
) -> torch.Tensor:
    """Composite field loss L_field = L_reg + lambda_corr * L_corr + lambda_pair * L_pair + lambda_site * L_site."""
    loss_reg = censoring_aware_mse_loss(pred, target, is_censored)
    loss_pair = sampled_pairwise_contrast_loss(pred, target, ~is_censored, n_pairs=2048, delta=2.0)
    loss_corr = within_protein_corr_loss(pred, target) if lambda_corr > 0 else torch.tensor(0.0, device=pred.device)
    loss_site = (
        within_site_contrast_loss(pred, target, pos, ~is_censored, seq_len, delta=1.5)
        if lambda_site > 0
        else torch.tensor(0.0, device=pred.device)
    )
    return loss_reg + lambda_corr * loss_corr + lambda_pair * loss_pair + lambda_site * loss_site
