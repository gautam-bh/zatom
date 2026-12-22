"""GRPO policy (zatom/rl/policy.py): rollouts with per-step log-probs, and re-scoring.

The core property: re-scoring a stored rollout under unchanged weights reproduces the stored
log-probs (importance ratio 1), with guidance on, padded atoms ignored, and deterministic late
continuous steps contributing nothing.
"""

import pytest
import torch

from tests.predeploy.test_t1_guidance import _elements, model  # noqa: F401
from zatom.rl.policy import kl_step, rollout, step_logprob

BINCOUNT = torch.tensor([0, 0, 1, 1, 1])
STEPS = 6


def _batch(model, lengths=(2, 4, 3)):
    dense, token_mask, _ = model.build_sampling_batch(
        BINCOUNT, None, 3, dataset_index=model.dataset_to_index["matbench"],
        dataset_idx=model.dataset_to_idx["matbench"], sample_lengths=torch.tensor(lengths),
    )
    return dense, token_mask


CASES = {
    "uncond": (0.0, None),
    "shared": (2.0, lambda: {"band_gap": torch.full((3,), 1.5)}),
    "per_property": ({"band_gap": 3.0, "chemical_system": 2.0},
                     lambda: {"band_gap": torch.full((3,), 1.5), "chemical_system": _elements(3, 8)}),
}


def _rollout(model, case, seed=0, cutoff=0.9, a=0.7):
    cfg, cond = CASES[case]
    dense, token_mask = _batch(model)
    torch.manual_seed(seed)
    return rollout(model.model, dense, cond() if cond else None, cfg, steps=STEPS, a=a, cutoff=cutoff), token_mask


@pytest.mark.parametrize("case", list(CASES))
def test_rescoring_reproduces_stored_logprobs(model, case):
    ro, _ = _rollout(model, case)
    assert ro.logp_old.shape == (STEPS, 3)
    assert torch.isfinite(ro.logp_old).all()
    for k in range(STEPS):
        logp, _ = step_logprob(model.model, ro, k)
        torch.testing.assert_close(logp.detach(), ro.logp_old[k], atol=1e-4, rtol=1e-5)


def test_logprob_carries_gradient(model):
    ro, _ = _rollout(model, "shared")
    model.model.zero_grad()
    logp, _ = step_logprob(model.model, ro, 1)
    logp.sum().backward()
    grads = [p.grad.abs().sum() for p in model.model.parameters() if p.grad is not None]
    assert grads and sum(grads) > 0
    model.model.zero_grad()


def test_padded_atoms_do_not_count(model):
    ro, token_mask = _rollout(model, "shared")
    k = 1
    base, _ = step_logprob(model.model, ro, k)
    pad = ~token_mask
    ro.x_next[k]["frac_coords"][pad] += 3.0
    types = ro.x_next[k]["atom_types"]
    types[pad] = torch.roll(types[pad], 1, dims=-1)
    after, _ = step_logprob(model.model, ro, k)
    torch.testing.assert_close(after.detach(), base.detach())


def test_late_continuous_steps_are_deterministic(model):
    ro, _ = _rollout(model, "shared", cutoff=0.5)
    flags = ro.stochastic_cont.tolist()
    ts = [float(t["frac_coords"][0]) for t in ro.ts]
    assert flags == [t < 0.5 for t in ts]
    k = flags.index(False)
    base, _ = step_logprob(model.model, ro, k)
    ro.x_next[k]["frac_coords"] += 0.3  # continuous part of a deterministic step is ignored
    after, _ = step_logprob(model.model, ro, k)
    torch.testing.assert_close(after.detach(), base.detach())


def test_kl_zero_for_same_weights_and_positive_after_change(model):
    import copy

    ro, _ = _rollout(model, "shared")
    ref = copy.deepcopy(model.model)
    _, d_new = step_logprob(model.model, ro, 1)
    _, d_ref = step_logprob(ref, ro, 1)
    kl = kl_step(d_new, d_ref, ro.token_mask)
    assert kl.shape == (3,) and torch.allclose(kl, torch.zeros(3), atol=1e-6)
    with torch.no_grad():
        p = next(p for p in ref.parameters() if p.dim() == 2)
        p.add_(0.05 * torch.randn_like(p))
    _, d_ref2 = step_logprob(ref, ro, 1)
    assert (kl_step(d_new, d_ref2, ro.token_mask) > 0).all()


def test_rollout_final_state_decodes(model):
    ro, token_mask = _rollout(model, "per_property")
    out, batch = model.decode_samples(ro.final, ro.token_mask, ro.lengths)
    assert batch["num_atoms"].tolist() == [2, 4, 3]
    assert out["atom_types"].shape == (9,)
    assert out["frac_coords"].shape == (9, 3) and out["lengths_scaled"].shape == (3, 3)


@pytest.mark.parametrize("case", ["shared", "per_property"])
def test_subset_rollout_rescores_like_the_full_batch(model, case):
    """Micro-batching the update: a structure subset (with its guidance copies) re-scores to
    the same log-probs as those rows of the full batch."""
    from zatom.rl.policy import subset_rollout

    ro, _ = _rollout(model, case)
    idx = torch.tensor([2, 0])
    sub = subset_rollout(ro, idx)
    assert sub.logp_old.shape == (ro.logp_old.shape[0], 2) and sub.token_mask.shape[0] == 2
    for k in range(len(ro.ts)):
        full, _ = step_logprob(model.model, ro, k)
        part, _ = step_logprob(model.model, sub, k)
        torch.testing.assert_close(part, full[idx], rtol=1e-4, atol=1e-3)
