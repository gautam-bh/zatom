"""GRPO trainer (zatom/rl/trainer.py) on the tiny multi-property model with a stub scorer.

The stub rewards carbon (atom types are something the policy controls), so a few iterations
at a high learning rate must raise the mean reward. Also: reward assembly, checkpoint/resume.
"""

import copy
import json

import numpy as np
import pytest
import torch
from pymatgen.core import Structure

from tests.predeploy.test_t1_guidance import model  # noqa: F401
from zatom.rl.conditions import ConditionSet
from zatom.rl.trainer import GRPOConfig, GRPOTrainer, compute_rewards


class StubScorer:
    """Structure backend: ehull falls with the carbon fraction; predictors return constants."""

    def __init__(self):
        self.calls = {"structure": 0, "alignn": 0, "megnet": 0}

    def request(self, backend, items):
        self.calls[backend] += 1
        out = []
        for it in items:
            if backend == "structure":
                try:  # like the real worker: unreadable structures are invalid, not errors
                    s = Structure.from_file(it["cif"])
                except Exception as e:  # noqa: BLE001
                    out.append({"id": it["id"], "valid": False, "error": str(e)})
                    continue
                frac_c = sum(1 for site in s if site.specie.symbol == "C") / len(s)
                out.append({"id": it["id"], "valid": True, "known": False, "ehull": 0.3 * (1 - frac_c),
                            "rms_dist": 0.0, "relaxed_cif": it["cif"], "chemsys_exact": False,
                            "chemsys_jaccard": 0.0, "required_frac": 0.0, "error": None})
            elif backend == "alignn":
                out.append({"id": it["id"], "bg": 1.0, "eform": -1.0, "error": None})
            else:
                out.append({"id": it["id"], "bg": 1.0, "error": None})
        return out


def _cfg(tmp_path, **kw):
    base = dict(P=4, G=4, steps=4, epochs=1, n_train_steps=2, lr=1e-3, beta=0.0, max_iters=2,
                out_dir=str(tmp_path / "run"), probe_every=0, seed=0, num_nodes=(0, 0, 1, 1, 1))
    base.update(kw)
    return GRPOConfig(**base)


def test_compute_rewards_assembles_the_spec_formula():
    sets = [ConditionSet(values={"band_gap": 2.0}, guidance=2, row=0),
            ConditionSet(values={}, guidance=1, row=1)]
    G = 2
    struct = [
        {"valid": True, "known": False, "ehull": 0.0, "rms_dist": 0.0, "chemsys_exact": False,
         "chemsys_jaccard": None, "required_frac": None},
        {"valid": True, "known": True, "ehull": 0.0, "rms_dist": 0.0, "chemsys_exact": False,
         "chemsys_jaccard": None, "required_frac": None},
        {"valid": False, "known": False, "ehull": None, "rms_dist": None, "chemsys_exact": False,
         "chemsys_jaccard": None, "required_frac": None},
        {"valid": True, "known": False, "ehull": 0.3, "rms_dist": 0.0, "chemsys_exact": False,
         "chemsys_jaccard": None, "required_frac": None},
    ]
    bg_a = [2.0, 3.0, None, None]
    bg_m = [2.0, 2.0, None, None]
    eform = [None] * 4
    dup = np.array([False, False, False, False])
    R, m = compute_rewards(sets, G, struct, bg_a, bg_m, eform, dup)
    expected = [1.0, 0.65 * (0.25 + 0.75 * np.exp(-0.5 * 4)), 0.0, 0.02]
    np.testing.assert_allclose(R, expected, atol=0.01)
    assert m["valid_rate"] == 0.75 and m["metastable_rate"] == pytest.approx(2 / 3)
    assert m["ok_band_gap"] == 0.5


def test_one_iteration_updates_weights_and_logs(model, tmp_path):
    m = copy.deepcopy(model)
    before = [p.detach().clone() for p in m.model.parameters()]
    tr = GRPOTrainer(m, StubScorer(), _cfg(tmp_path, max_iters=1))
    tr.run()
    changed = any(not torch.equal(a, b) for a, b in zip(before, m.model.parameters()))
    assert changed
    rows = [json.loads(l) for l in open(tmp_path / "run" / "metrics.jsonl")]
    assert len(rows) == 1 and {"iteration", "reward_mean", "metastable_rate", "kl_ref", "clip_frac"} <= set(rows[0])


def test_update_moves_logprobs_in_the_advantage_direction(model, tmp_path):
    """One GRPO update: transitions with A > 0 become more likely, with A < 0 less likely."""
    from zatom.rl.policy import rollout, step_logprob

    m = copy.deepcopy(model)
    tr = GRPOTrainer(m, StubScorer(), _cfg(tmp_path, lr=1e-5, epochs=1, n_train_steps=4, steps=4))
    dense, _, _ = m.build_sampling_batch(torch.tensor([0, 0, 1, 1, 1]), None, 4,
                                         dataset_index=m.dataset_to_index["matbench"],
                                         dataset_idx=m.dataset_to_idx["matbench"])
    torch.manual_seed(3)
    ro = rollout(m.model, dense, {"band_gap": torch.full((4,), 1.5)}, 2.0, steps=4)
    A = torch.tensor([1.0, 1.0, -1.0, -1.0])
    before = torch.stack([step_logprob(m.model, ro, k)[0].detach() for k in range(4)]).sum(0)
    tr._update([(ro, A)])
    after = torch.stack([step_logprob(m.model, ro, k)[0].detach() for k in range(4)]).sum(0)
    delta = after - before
    assert delta[:2].mean() > 0 > delta[2:].mean(), delta


def test_resume_continues_from_saved_state(model, tmp_path):
    m = copy.deepcopy(model)
    tr = GRPOTrainer(m, StubScorer(), _cfg(tmp_path, max_iters=2))
    tr.run()
    saved = torch.load(tmp_path / "run" / "rl_state.pt", weights_only=False)
    assert saved["iteration"] == 2 and saved["train_seconds"] > 0

    m2 = copy.deepcopy(model)  # fresh weights: resume must restore the trained ones
    tr2 = GRPOTrainer(m2, StubScorer(), _cfg(tmp_path, max_iters=3))
    assert tr2.iteration == 2
    for (k, a), b in zip(saved["model"].items(), m2.state_dict().values()):
        torch.testing.assert_close(b, a)
    assert tr2.optimizer.state_dict()["state"].keys() == saved["optimizer"]["state"].keys()
    tr2.run()
    rows = [json.loads(l) for l in open(tmp_path / "run" / "metrics.jsonl")]
    assert [r["iteration"] for r in rows] == [1, 2, 3]


def _stop_worker(rank, port, out):
    import torch.distributed as dist

    from zatom.rl.trainer import should_continue

    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=2)
    cfg = GRPOConfig(max_iters=100, max_train_hours=1.0)
    # rank 1 is past the time budget, rank 0 is not: both must stop
    secs = 3500.0 if rank == 0 else 3700.0
    out[rank] = should_continue(10, secs, cfg, world=2)
    dist.destroy_process_group()


def test_ranks_agree_on_stopping():
    import random as _r

    import torch.multiprocessing as mp

    out = mp.Manager().dict()
    mp.spawn(_stop_worker, args=(29600 + _r.randint(0, 300), out), nprocs=2, join=True)
    assert dict(out) == {0: False, 1: False}


def test_should_continue_single_rank():
    from zatom.rl.trainer import should_continue

    cfg = GRPOConfig(max_iters=3, max_train_hours=1.0)
    assert should_continue(2, 100.0, cfg) and not should_continue(3, 100.0, cfg)
    assert not should_continue(0, 3601.0, cfg)


def test_micro_batched_update_gives_the_same_gradient(model, tmp_path):
    import random as _random

    from zatom.rl.policy import rollout

    m = copy.deepcopy(model)
    dense, _, _ = m.build_sampling_batch(torch.tensor([0, 0, 1, 1, 1]), None, 5,
                                         dataset_index=m.dataset_to_index["matbench"],
                                         dataset_idx=m.dataset_to_idx["matbench"])
    torch.manual_seed(4)
    ro = rollout(m.model, dense, {"band_gap": torch.full((5,), 1.5)}, 2.0, steps=4)
    A = torch.tensor([1.0, -0.5, 0.3, -1.0, 0.2])
    grads = []
    for mb in (64, 2):
        tr = GRPOTrainer(m, StubScorer(), _cfg(tmp_path / f"mb{mb}", n_train_steps=3, steps=4, beta=0.04,
                                               micro_batch=mb))
        tr.optimizer.step = lambda: None  # keep weights; inspect the accumulated gradient
        _random.seed(0)
        tr._update([(ro, A)])
        grads.append(torch.cat([p.grad.flatten() for p in m.model.parameters() if p.grad is not None]).clone())
    torch.testing.assert_close(grads[1], grads[0], rtol=1e-3, atol=1e-6)


def test_init_state_starts_from_earlier_weights_with_fresh_counters(model, tmp_path):
    """Follow-up run: policy initialised from an earlier run's rl_state.pt, reference model
    still the base checkpoint, iteration/time/optimizer fresh; own state wins on requeue."""
    m = copy.deepcopy(model)
    GRPOTrainer(m, StubScorer(), _cfg(tmp_path / "r1", max_iters=1)).run()
    prev = torch.load(tmp_path / "r1" / "run" / "rl_state.pt", weights_only=False)

    base = copy.deepcopy(model)
    tr = GRPOTrainer(base, StubScorer(), _cfg(tmp_path / "r2", max_iters=2,
                                              init_state=str(tmp_path / "r1" / "run" / "rl_state.pt")))
    assert tr.iteration == 0 and tr.train_seconds == 0.0 and not tr.optimizer.state_dict()["state"]
    for k, v in prev["model"].items():
        torch.testing.assert_close(base.state_dict()[k], v)
    ref_sd = tr.ref.state_dict()
    for k, v in model.model.state_dict().items():  # reference = untouched base weights
        torch.testing.assert_close(ref_sd[k], v)
    assert any(not torch.equal(ref_sd[k], tr.policy.state_dict()[k]) for k in ref_sd)

    tr.run()  # own state now exists: a requeued start resumes it, not the init state
    tr2 = GRPOTrainer(copy.deepcopy(model), StubScorer(), _cfg(tmp_path / "r2", max_iters=3,
                                                               init_state=str(tmp_path / "r1" / "run" / "rl_state.pt")))
    assert tr2.iteration == 2
