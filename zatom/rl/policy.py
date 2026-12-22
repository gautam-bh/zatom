"""GRPO policy: stochastic rollouts with per-step log-probabilities, and re-scoring.

Rollouts use the eval sampler's setup (`TFT._prepare_sampling`: guidance copies, noise,
conditioning) but a sampler whose every step has an exact log-probability:

- atom types: the eval sampler's discrete jump (`DiscreteInterpolant.step`), log-prob of the
  drawn state;
- frac_coords / lengths_scaled / angles_radians: a marginal-preserving Gaussian SDE
      x <- x + [v + 1/2 s^2 score] dt + s sqrt(dt) eps,   s_t = a sqrt((1 - t) / t),
  with v = (x1_hat - x)/(1 - t) and score = (t v - x)/(1 - t). Steps with t >= cutoff are
  deterministic (Euler) and contribute no continuous log-prob. States are not wrapped (as in
  the eval sampler), so the Gaussian density is exact;
- pos: deterministic Euler step, excluded from the log-prob (inert for crystals).

The state is tracked once per structure (guidance copy 0); each model call tiles it over the
copies, as `forward_with_cfg` uses copy 0's state for every copy anyway.
"""

from __future__ import annotations

import math
import dataclasses
from dataclasses import dataclass
from typing import Dict, List

import torch
import torch.nn.functional as F
from tensordict import TensorDict

from zatom.utils.sampling_utils import get_sample_schedule

CONTINUOUS = ("frac_coords", "lengths_scaled", "angles_radians")
SINGLE_TOKEN = ("lengths_scaled", "angles_radians")  # stored as (B, 1, 3)
SAMPLED_KEYS = ("atom_types", "pos") + CONTINUOUS
T_MIN_SIGMA = 0.05  # clamp t in the noise scale so the first step stays finite


@dataclass
class Rollout:
    x_ts: List[TensorDict]  # state before step k (B structures)
    x_next: List[TensorDict]  # sampled state after step k (SAMPLED_KEYS)
    ts: List[TensorDict]
    dts: List[TensorDict]
    logp_old: torch.Tensor  # (steps, B)
    stochastic_cont: torch.Tensor  # (steps,) bool: continuous part is stochastic
    x_1: TensorDict  # conditioning features, tiled over guidance copies
    num_copies: int
    cfg_weights: List[float] | None
    step_scale: float
    use_cfg: bool
    token_mask: torch.Tensor  # (B, N) real atoms
    lengths: torch.Tensor  # (B,)
    final: TensorDict  # state after the last step
    a: float
    cutoff: float


def _schedule(tft, B, steps, device) -> TensorDict:
    return TensorDict(
        {
            m: get_sample_schedule(
                schedule=getattr(tft, f"{m}_interpolant").sample_schedule, num_steps=steps
            )
            .unsqueeze(0)
            .repeat(B, 1)
            for m in tft.modals
        },
        batch_size=[B],
        device=device,
    )


def _guided_pred(tft, x_t: TensorDict, x_1: TensorDict, t: TensorDict, ro_like) -> TensorDict:
    """Model prediction (x1_hat per modality) for B structures, guided over the copies."""
    B = x_t.batch_size[0]
    K = ro_like["num_copies"]
    if ro_like["use_cfg"]:
        xt = torch.cat([x_t] * K, dim=0)
        tt = torch.cat([t] * K, dim=0)
    else:
        xt, tt = x_t, t
    pred = tft._call_model(
        xt, x_1, tt, cfg_scale=ro_like["step_scale"], use_cfg=ro_like["use_cfg"],
        cfg_weights=ro_like["cfg_weights"],
    )
    return pred[:B]


def _dists(tft, pred, x_t, t, dt, a, cutoff) -> Dict:
    """Per-modality transition distributions for one step."""
    d = {}
    # Atom types: the eval sampler's discrete jump (temperature 1, no top-k/p)
    probs = F.softmax(pred["atom_types"].float(), dim=-1)
    curr = x_t["atom_types"].argmax(dim=-1)
    tt = t["atom_types"][:, None, None]
    rate = dt["atom_types"][:, None, None] / (1 - tt + 1e-8)
    step = (rate * probs).clamp(max=1.0)
    step = step.scatter(-1, curr[..., None], 0.0)
    stay = 1.0 - step.sum(-1, keepdim=True)
    step = step.scatter(-1, curr[..., None], stay)
    step = step.clamp(min=0.0)
    d["atom_types"] = step / step.sum(-1, keepdim=True)

    for key in CONTINUOUS + ("pos",):
        x = x_t[key]
        x1 = pred[key][:, 0:1, :] if key in SINGLE_TOKEN else pred[key]
        tk = t[key][:, None, None]
        dtk = dt[key][:, None, None]
        v = (x1 - x) / (1 - tk)
        if key == "pos":
            d[key] = (x + v * dtk, torch.zeros_like(tk))
            continue
        score = (tk * v - x) / (1 - tk + 1e-6)
        sigma = a * torch.sqrt((1 - tk) / tk.clamp(min=T_MIN_SIGMA)) * (tk < cutoff)
        mean = x + (v + 0.5 * sigma**2 * score) * dtk
        d[key] = (mean, sigma * torch.sqrt(dtk))
    return d


def _logp(d, x_next, token_mask) -> torch.Tensor:
    """log p(x_next | x_t) per structure: discrete atom types + stochastic continuous dims."""
    real = token_mask.float()
    idx = x_next["atom_types"].argmax(dim=-1)
    lp_types = torch.log(d["atom_types"].gather(-1, idx[..., None]).squeeze(-1).clamp(min=1e-30))
    logp = (lp_types * real).sum(-1)
    for key in CONTINUOUS:
        mean, std = d[key]
        if not bool((std > 0).any()):
            continue
        std = std.expand_as(mean)
        z = (x_next[key] - mean) / std.clamp(min=1e-12)
        lp = -0.5 * z**2 - torch.log(std.clamp(min=1e-12)) - 0.5 * math.log(2 * math.pi)
        lp = torch.where(std > 0, lp, torch.zeros_like(lp))
        if key in SINGLE_TOKEN:
            logp = logp + lp.sum(dim=(1, 2))
        else:
            logp = logp + (lp.sum(-1) * real).sum(-1)
    return logp


def _meta(ro) -> Dict:
    return {"num_copies": ro.num_copies, "use_cfg": ro.use_cfg, "step_scale": ro.step_scale,
            "cfg_weights": ro.cfg_weights}


@torch.no_grad()
def rollout(
    tft,
    batch: TensorDict,
    conditions: Dict[str, torch.Tensor] | None,
    cfg_scale: float | Dict[str, float],
    steps: int = 100,
    a: float = 0.7,
    cutoff: float = 0.9,
) -> Rollout:
    """Sample B structures, storing every step's state, transition and log-prob."""
    use_cfg = isinstance(cfg_scale, dict) or cfg_scale != 0.0
    B = batch.batch_size[0]
    token_mask = ~batch["padding_mask"]
    lengths = token_mask.sum(-1)
    tiled, x_t, x_1, K, cfg_weights, step_scale = tft._prepare_sampling(
        batch, cfg_scale, use_cfg, conditions, None
    )
    x_t = x_t[:B]
    meta = {"num_copies": K, "use_cfg": use_cfg, "step_scale": step_scale, "cfg_weights": cfg_weights}
    T = _schedule(tft, B, steps, batch.device)
    x_ts, x_nexts, ts, dts, logps, stoch = [], [], [], [], [], []
    for i in range(1, steps + 1):
        t = TensorDict({m: T[m][:, i - 1] for m in tft.modals}, batch_size=[B], device=batch.device)
        dt = TensorDict({m: T[m][:, i] - T[m][:, i - 1] for m in tft.modals}, batch_size=[B],
                        device=batch.device)
        pred = _guided_pred(tft, x_t, x_1, t, meta)
        d = _dists(tft, pred, x_t, t, dt, a, cutoff)
        nxt = {}
        nxt["atom_types"] = F.one_hot(
            torch.distributions.Categorical(probs=d["atom_types"]).sample(),
            num_classes=x_t["atom_types"].shape[-1],
        ).to(x_t["atom_types"].dtype)
        for key in CONTINUOUS + ("pos",):
            mean, std = d[key]
            val = mean + std * torch.randn_like(mean)
            if key not in SINGLE_TOKEN:
                val = val * token_mask[..., None]
            nxt[key] = val
        nxt = TensorDict(nxt, batch_size=[B], device=batch.device)
        logps.append(_logp(d, nxt, token_mask))
        stoch.append(bool((d["frac_coords"][1] > 0).any()))
        x_ts.append(x_t.clone())
        x_nexts.append(nxt.clone())
        ts.append(t)
        dts.append(dt)
        x_t = x_t.clone()
        for key in SAMPLED_KEYS:
            x_t[key] = nxt[key]
    return Rollout(
        x_ts=x_ts, x_next=x_nexts, ts=ts, dts=dts, logp_old=torch.stack(logps),
        stochastic_cont=torch.tensor(stoch), x_1=x_1, num_copies=K, cfg_weights=cfg_weights,
        step_scale=step_scale, use_cfg=use_cfg, token_mask=token_mask, lengths=lengths, final=x_t,
        a=a, cutoff=cutoff,
    )


def step_logprob(tft, ro: Rollout, k: int):
    """Log-prob of the stored transition k under `tft`'s current weights (with gradients).

    Returns (logp (B,), dists) — dists feed `kl_step`."""
    pred = _guided_pred(tft, ro.x_ts[k], ro.x_1, ro.ts[k], _meta(ro))
    d = _dists(tft, pred, ro.x_ts[k], ro.ts[k], ro.dts[k], ro.a, ro.cutoff)
    return _logp(d, ro.x_next[k], ro.token_mask), d


def subset_rollout(ro: Rollout, idx: torch.Tensor) -> Rollout:
    """The rollout restricted to structures `idx` (for micro-batched updates). Conditioning
    features are tiled copy-major over the K guidance copies, so structure i of copy c sits at
    row c * B + i."""
    B = ro.token_mask.shape[0]
    idx = idx.to(ro.token_mask.device)
    tiled = torch.cat([idx + c * B for c in range(ro.num_copies)])
    return dataclasses.replace(
        ro,
        x_ts=[x[idx] for x in ro.x_ts], x_next=[x[idx] for x in ro.x_next],
        ts=[t[idx] for t in ro.ts], dts=[d[idx] for d in ro.dts],
        logp_old=ro.logp_old[:, idx], x_1=ro.x_1[tiled], token_mask=ro.token_mask[idx],
        lengths=ro.lengths[idx], final=ro.final[idx],
    )


def kl_step(d_new: Dict, d_ref: Dict, token_mask: torch.Tensor) -> torch.Tensor:
    """KL(new || ref) per structure for one step: categorical (atom types) + Gaussian (same std)."""
    real = token_mask.float()
    p, q = d_new["atom_types"], d_ref["atom_types"]
    kl_types = (p * (torch.log(p.clamp(min=1e-30)) - torch.log(q.clamp(min=1e-30)))).sum(-1)
    kl = (kl_types * real).sum(-1)
    for key in CONTINUOUS:
        (m1, std), (m2, _) = d_new[key], d_ref[key]
        if not bool((std > 0).any()):
            continue
        std = std.expand_as(m1)
        term = torch.where(std > 0, (m1 - m2) ** 2 / (2 * std.clamp(min=1e-12) ** 2), torch.zeros_like(m1))
        kl = kl + (term.sum(dim=(1, 2)) if key in SINGLE_TOKEN else (term.sum(-1) * real).sum(-1))
    return kl
