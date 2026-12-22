"""GRPO loss (zatom/rl/grpo.py): group advantages and the clipped objective."""

import torch

from zatom.rl.grpo import group_advantages, grpo_step_loss


def test_advantages_normalised_per_group():
    R = torch.tensor([1.0, 2.0, 3.0, 10.0, 10.0, 10.0, 0.0, 4.0])
    g = torch.tensor([0, 0, 0, 1, 1, 1, 2, 2])
    A = group_advantages(R, g)
    for k in (0, 2):
        a = A[g == k]
        assert abs(a.mean()) < 1e-6 and abs(a.std(unbiased=False) - 1) < 1e-3
    assert torch.equal(A[g == 1], torch.zeros(3))  # constant group: no signal


def test_nan_rewards_get_zero_advantage_and_do_not_poison_the_group():
    R = torch.tensor([1.0, float("nan"), 3.0])
    A = group_advantages(R, torch.zeros(3, dtype=torch.long))
    assert A[1] == 0 and torch.isfinite(A).all()
    torch.testing.assert_close(A[[0, 2]], torch.tensor([-1.0, 1.0]), atol=1e-3, rtol=0)


def test_loss_at_ratio_one():
    lp = torch.tensor([-1.0, -2.0, -3.0], requires_grad=True)
    A = torch.tensor([1.0, -1.0, 0.5])
    kl = torch.tensor([0.1, 0.2, 0.3])
    loss, stats = grpo_step_loss(lp, lp.detach(), A, kl, clip=0.2, beta=0.04)
    torch.testing.assert_close(loss, -A.mean() + 0.04 * kl.mean())
    assert stats["clip_frac"] == 0.0 and abs(stats["ratio_mean"] - 1.0) < 1e-6


def test_clip_stops_gradient_beyond_the_trust_region():
    old = torch.zeros(2)
    new = torch.tensor([0.5, 0.5], requires_grad=True)  # ratio e^0.5 = 1.65 > 1.2
    A = torch.tensor([1.0, -1.0])
    loss, stats = grpo_step_loss(new, old, A, torch.zeros(2), clip=0.2, beta=0.0)
    loss.backward()
    # A > 0 and ratio > 1 + clip: clipped, no gradient. A < 0: unclipped branch is the min.
    assert new.grad[0] == 0
    assert new.grad[1] != 0
    assert stats["clip_frac"] == 0.5
    torch.testing.assert_close(loss, (-(1.2 * 1.0) - (-1.0 * torch.exp(torch.tensor(0.5)))) / 2)
