"""GRPO objective: group-relative advantages and the clipped policy loss with a KL penalty."""

from __future__ import annotations

from typing import Dict, Tuple

import torch


def group_advantages(R: torch.Tensor, group_ids: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
    """(R - group mean) / (group std + eps) within each group. NaN rewards get advantage 0 and
    are left out of their group's statistics; a constant group gives all zeros."""
    A = torch.zeros_like(R)
    ok = torch.isfinite(R)
    for g in group_ids.unique():
        m = (group_ids == g) & ok
        if m.sum() < 2:
            continue
        r = R[m]
        A[m] = (r - r.mean()) / (r.std(unbiased=False) + eps)
    return A


def grpo_step_loss(
    logp_new: torch.Tensor,
    logp_old: torch.Tensor,
    A: torch.Tensor,
    kl: torch.Tensor,
    clip: float = 0.2,
    beta: float = 0.04,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Clipped surrogate for one sampling step: mean(-min(r A, clip(r) A)) + beta * mean(kl)."""
    ratio = torch.exp(logp_new - logp_old)
    unclipped = ratio * A
    clipped = ratio.clamp(1 - clip, 1 + clip) * A
    pg = -torch.minimum(unclipped, clipped)
    loss = pg.mean() + beta * kl.mean()
    with torch.no_grad():
        clip_active = (clipped < unclipped) & ((ratio - 1).abs() > clip)
        stats = {
            "clip_frac": float(clip_active.float().mean()),
            "ratio_mean": float(ratio.mean()),
            "approx_kl": float((logp_old - logp_new).mean()),
            "kl_ref": float(kl.mean()),
        }
    return loss, stats
