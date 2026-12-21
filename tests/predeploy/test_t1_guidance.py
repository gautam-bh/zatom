"""Guidance over several independent properties, and excluded elements, at sampling.

Shared strength: copies [S, ∅], v = v_∅ + s (v_S - v_∅), with ∅ nulling every property, the
dataset token and spacegroup (the original band gap guidance). Per-property strengths: copies
[S, S∖i...], v = v_S + Σ (s_i - 1)(v_S - v_{S∖i}); with one property it equals the shared form.
"""

import pytest
import torch

from tests.predeploy.conftest import attach_stub_trainer, build_model, compose_cfg
from tests.predeploy.test_t1_multiprop import NUM_ELEMENTS, PROPERTY_OVERRIDES
from zatom.models.architectures.guidance import make_plan

B = 3
STEPS = 3


@pytest.fixture(scope="module")
def model(datamodule):
    torch.manual_seed(0)
    m = attach_stub_trainer(build_model(compose_cfg(PROPERTY_OVERRIDES)), datamodule)
    m.eval()
    m.max_num_nodes = 8  # normally set from the data on the first forward
    torch.manual_seed(1)
    for name in m.model.model.property_names:  # as if trained, so conditions matter
        for proj in [*getattr(m.model.model, f"{name}_block_proj"), getattr(m.model.model, f"{name}_output_proj")]:
            torch.nn.init.normal_(proj.weight, std=0.5)
    return m


def _elements(*zs):
    x = torch.zeros(B, NUM_ELEMENTS)
    x[:, list(zs)] = 1.0
    return x


def _sample(model, cfg_scale, conditions=None, excluded=None, seed=0):
    torch.manual_seed(seed)
    with torch.no_grad():
        out, _ = model.sample_and_decode(
            num_nodes_bincount=torch.tensor([0, 0, 1, 1, 1]),
            spacegroups_bincount=None,
            batch_size=B,
            cfg_scale=cfg_scale,
            dataset_index=model.dataset_to_index["matbench"],
            dataset_idx=model.dataset_to_idx["matbench"],
            steps=STEPS,
            conditions=conditions,
            excluded_elements=excluded,
        )
    return out


def _record_forward(model):
    """Record the batch size and feats of every trunk forward call during sampling."""
    trunk = model.model.model
    calls = []
    original = trunk.forward

    def forward(x, t, feats, *a, **kw):
        calls.append({"bs": x[0].shape[0], "feats": {k: v.clone() for k, v in feats.items() if torch.is_tensor(v)}})
        return original(x, t, feats, *a, **kw)

    trunk.forward = forward
    return calls, lambda: setattr(trunk, "forward", original)


@pytest.mark.parametrize("n", [1, 2, 3, 5])
@pytest.mark.parametrize("per_property", [False, True])
def test_plan_weights_sum_to_one(n, per_property):
    names = [f"p{i}" for i in range(n)]
    plan = make_plan(names, {k: 2.0 + i for i, k in enumerate(names)} if per_property else 4.0)
    assert abs(sum(plan.weights) - 1.0) < 1e-9
    assert len(plan.copies) == len(plan.weights) == len(plan.null_dataset)
    assert len(plan.copies) == (1 + n if per_property else 2)


def test_plan_shared_and_per_property_shapes():
    shared = make_plan(["band_gap"], 3.0)
    assert shared.copies == [{"band_gap": True}, {"band_gap": False}]
    assert shared.null_dataset == [False, True] and shared.weights == [3.0, -2.0]
    per = make_plan(["band_gap", "chemical_system"], {"band_gap": 3.0, "chemical_system": 2.0})
    assert per.copies[1] == {"band_gap": False, "chemical_system": True}
    assert per.null_dataset == [False, False, False]  # |S| >= 2 keeps the dataset token
    assert per.weights == [4.0, -2.0, -1.0]


def test_guidance_dict_with_unset_property_raises():
    with pytest.raises(ValueError, match="not set"):
        make_plan(["band_gap"], {"band_gap": 3.0, "e_above_hull": 2.0})
    with pytest.raises(ValueError, match="No guidance"):
        make_plan(["band_gap", "e_above_hull"], {"band_gap": 3.0})


def test_shared_band_gap_only_matches_old_cfg_math(model):
    """forward_with_cfg combines [cond | uncond] halves as uncond + s (cond - uncond)."""
    calls, restore = _record_forward(model)
    try:
        _sample(model, 3.0, {"band_gap": torch.full((B,), 2.0)})
    finally:
        restore()
    feats = calls[0]["feats"]
    assert calls[0]["bs"] == 2 * B
    cond, uncond = slice(0, B), slice(B, 2 * B)
    assert (feats["band_gap"][cond] == 2.0).all() and torch.isnan(feats["band_gap"][uncond]).all()
    assert (feats["dataset_idx"][uncond] == 0).all() and (feats["dataset_idx"][cond] > 0).all()
    assert (feats["spacegroup"][uncond] == 0).all()


def test_forward_with_cfg_two_copies_is_the_original_formula(model):
    trunk = model.model.model
    torch.manual_seed(0)
    calls, restore = _record_forward(model)
    try:
        _sample(model, 3.0, {"band_gap": torch.full((B,), 2.0)})
    finally:
        restore()
    # Re-run one recorded step by hand: two separate forwards, combined the original way
    seen = {}
    original = trunk.forward

    def capture(x, t, feats, *a, **kw):
        out = original(x, t, feats, *a, **kw)
        seen.setdefault("io", (x, t, feats, a, kw, out))
        return out

    trunk.forward = capture
    try:
        _sample(model, 3.0, {"band_gap": torch.full((B,), 2.0)})
    finally:
        trunk.forward = original
    x, t, feats, a, kw, (out, _) = seen["io"]
    half = lambda v: v[:B] if torch.is_tensor(v) and v.shape[:1] == (2 * B,) else v  # noqa: E731
    second = lambda v: v[B:] if torch.is_tensor(v) and v.shape[:1] == (2 * B,) else v  # noqa: E731
    with torch.no_grad():
        cond, _ = original(tuple(half(v) for v in x), tuple(half(v) for v in t), {k: half(v) for k, v in feats.items()}, *[half(v) for v in a], **{k: half(v) for k, v in kw.items()})
        unc, _ = original(tuple(second(v) for v in x), tuple(second(v) for v in t), {k: second(v) for k, v in feats.items()}, *[second(v) for v in a], **{k: second(v) for k, v in kw.items()})
        guided, _ = trunk.forward_with_cfg(x, t, feats, kw.get("padding_mask", a[0] if a else None), cfg_scale=3.0)
    for g, c, u in zip(guided, cond, unc):
        torch.testing.assert_close(g[:B], u + 3.0 * (c - u), rtol=1e-4, atol=1e-5)


def test_per_property_single_equals_shared(model):
    cond = {"band_gap": torch.full((B,), 2.0)}
    shared = _sample(model, 3.0, cond)
    per = _sample(model, {"band_gap": 3.0}, cond)
    for k in shared:
        torch.testing.assert_close(shared[k], per[k], rtol=1e-5, atol=1e-5)


def test_pass_counts(model):
    cond = {
        "band_gap": torch.full((B,), 2.0),
        "e_above_hull": torch.zeros(B),
        "chemical_system": _elements(3, 8),
    }
    for scale, copies in ((3.0, 2), ({"band_gap": 3.0, "e_above_hull": 2.0, "chemical_system": 2.0}, 4)):
        calls, restore = _record_forward(model)
        try:
            _sample(model, scale, cond)
        finally:
            restore()
        assert len(calls) == STEPS and all(c["bs"] == copies * B for c in calls), (scale, [c["bs"] for c in calls])


def test_per_property_copies_null_one_property_each(model):
    cond = {"band_gap": torch.full((B,), 2.0), "chemical_system": _elements(3, 8)}
    calls, restore = _record_forward(model)
    try:
        _sample(model, {"band_gap": 3.0, "chemical_system": 2.0}, cond)
    finally:
        restore()
    f = calls[0]["feats"]
    bg, cs, ds = f["band_gap"], f["chemical_system"], f["dataset_idx"]
    assert (bg[:B] == 2.0).all() and torch.isnan(bg[B : 2 * B]).all() and (bg[2 * B :] == 2.0).all()
    assert (cs[:B].sum(-1) == 2).all() and (cs[B : 2 * B].sum(-1) == 2).all() and (cs[2 * B :] == 0).all()
    assert (ds > 0).all()  # |S| = 2: the dataset token is kept in every copy


def test_excluded_elements_never_sampled(model):
    for seed in range(3):
        out = _sample(model, 2.0, excluded=[8, 26], seed=seed)
        assert not torch.isin(out["atom_types"], torch.tensor([8, 26])).any()


def test_excluded_in_chemical_system_raises(model):
    with pytest.raises(ValueError, match="excluded"):
        _sample(model, 2.0, {"chemical_system": _elements(3, 8)}, excluded=[8])


def test_condition_the_model_does_not_have_raises(model):
    with pytest.raises(ValueError, match="density"):
        _sample(model, 2.0, {"density": torch.ones(B)})


def test_band_gap_only_model_rejects_other_conditions(datamodule):
    """A fullft_bandgap model given a chemical system must refuse, not sample unconditioned."""
    m = attach_stub_trainer(build_model(compose_cfg(["experiment=fullft_bandgap"])), datamodule)
    m.eval()
    m.max_num_nodes = 8
    with pytest.raises(ValueError, match="chemical_system"):
        _sample(m, 2.0, {"chemical_system": _elements(3, 8)})
