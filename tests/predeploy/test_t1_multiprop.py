"""Multi-property conditioning in the trunk.

Every property is wired like band gap in `fullft_bandgap`: its embedding is added to the input
conditioning, to every trunk block through a zero-initialised projection, and to the trunk output
through one more. Checks: zero-init is an exact no-op; a null property adds nothing; each property
alone moves the output; properties combine additively and independently; the joint CFG drop nulls
every property and the dataset token; the band-gap-only config keeps its parameter names.
"""

import pytest
import torch

from tests.predeploy.conftest import attach_stub_trainer, build_model, compose_cfg, prepare_batch

SCALARS = ("band_gap", "e_above_hull", "formation_energy_per_atom")
SETS = ("chemical_system", "required_elements")
NAMES = SCALARS + SETS
NUM_ELEMENTS = 100
PE = "zatom.models.architectures.transformer.property_embedders"

# Until `experiment=multiprop` exists (Task 6), build the five properties from overrides
PROPERTY_OVERRIDES = [
    "experiment=fullft_bandgap",
    "model.architecture.band_gap_embedder=null",
    "model.architecture.property_embedders={"
    + ",".join(
        [f"{n}:{{_target_:{PE}.ScalarPropertyEmbedder,hidden_size:64}}" for n in SCALARS]
        + [f"{n}:{{_target_:{PE}.ElementSetEmbedder,hidden_size:64}}" for n in SETS]
    )
    + "}",
    "+model.architecture.multimodal_model.property_per_block=true",
    "+model.architecture.multimodal_model.property_output=true",
]


@pytest.fixture(scope="module")
def mp_cfg():
    return compose_cfg(PROPERTY_OVERRIDES)


@pytest.fixture()
def mp_model(mp_cfg, datamodule):
    torch.manual_seed(0)
    return attach_stub_trainer(build_model(mp_cfg), datamodule)


def _trunk(model):
    return model.model.model


def _value(name, batch_size):
    if name in SCALARS:
        return torch.full((batch_size,), 1.5)
    x = torch.zeros(batch_size, NUM_ELEMENTS)
    x[:, [3, 8]] = 1.0  # Li, O
    return x


def _null(name, batch_size):
    if name in SCALARS:
        return torch.full((batch_size,), float("nan"))
    return torch.zeros(batch_size, NUM_ELEMENTS)


def _loss(model, batch, props=None, seed=0):
    """Loss with `props` ({name: tensor-builder}) injected into the TFT's dense batch."""
    props = props or {}
    tft = model.model
    original = tft.forward

    def forward(dense, *a, **kw):
        bs = dense["padding_mask"].shape[0]
        for k in NAMES:  # drop anything the data pipeline put there, then inject
            if k in dense.keys():
                del dense[k]
        for k, make in props.items():
            dense[k] = make(k, bs).to(dense["padding_mask"].device)
        return original(dense, *a, **kw)

    tft.forward = forward
    try:
        torch.manual_seed(seed)
        return model.forward(prepare_batch(model, batch))["loss"]
    finally:
        tft.forward = original


def _projections(model, names=NAMES):
    trunk = _trunk(model)
    return [p for n in names for p in [*getattr(trunk, f"{n}_block_proj"), getattr(trunk, f"{n}_output_proj")]]


def _randomise(model, seed=1):
    torch.manual_seed(seed)
    for proj in _projections(model):
        torch.nn.init.normal_(proj.weight, std=0.5)


def test_every_property_has_zero_init_projections(mp_model):
    trunk = _trunk(mp_model)
    assert trunk.property_names == list(NAMES)
    for name in NAMES:
        assert len(getattr(trunk, f"{name}_block_proj")) == len(trunk.transformer.layers)
    for proj in _projections(mp_model):
        assert proj.bias is None and (proj.weight == 0).all()


def test_zero_init_matches_model_without_properties(mp_model, matbench_batch):
    """The per-block and output paths start as exact no-ops. The input path is not zero-init (as
    for band gap), so it is switched off for the comparison."""
    mp_model.eval()
    trunk = _trunk(mp_model)
    trunk.property_input = False
    with torch.no_grad():
        with_props = _loss(mp_model, matbench_batch, {n: _value for n in NAMES})
        without = _loss(mp_model, matbench_batch)
    trunk.property_input = True
    torch.testing.assert_close(with_props, without, rtol=0, atol=0)


def test_null_property_adds_nothing(mp_model, matbench_batch):
    mp_model.eval()
    _randomise(mp_model)
    with torch.no_grad():
        nulls = _loss(mp_model, matbench_batch, {n: _null for n in NAMES})
        absent = _loss(mp_model, matbench_batch)
    torch.testing.assert_close(nulls, absent, rtol=0, atol=0)


@pytest.mark.parametrize("name", NAMES)
def test_each_property_alone_changes_output(mp_model, matbench_batch, name):
    mp_model.eval()
    _randomise(mp_model)
    with torch.no_grad():
        on = _loss(mp_model, matbench_batch, {name: _value})
        off = _loss(mp_model, matbench_batch)
    assert not torch.allclose(on, off), name


def _capture(model, batch, props):
    """Capture the conditioning terms the properties contribute (input, per-block, output)."""
    trunk = _trunk(model)
    seen = {}
    original = trunk._property_conditioning

    def wrapped(*a, **kw):
        out = original(*a, **kw)
        seen["terms"] = out
        return out

    trunk._property_conditioning = wrapped
    try:
        with torch.no_grad():
            _loss(model, batch, props)
    finally:
        trunk._property_conditioning = original
    embeds, cond_sum, layer_cond, out_term = seen["terms"]
    return embeds, cond_sum, torch.stack(layer_cond), out_term


def test_properties_are_independent(mp_model, matbench_batch):
    mp_model.eval()
    _randomise(mp_model)
    a, b = "band_gap", "chemical_system"
    e_ab, *terms_ab = _capture(mp_model, matbench_batch, {a: _value, b: _value})
    e_a, *terms_a = _capture(mp_model, matbench_batch, {a: _value})
    _, *terms_b = _capture(mp_model, matbench_batch, {b: _value})
    torch.testing.assert_close(e_ab[a], e_a[a], rtol=0, atol=0)
    for ab, ta, tb in zip(terms_ab, terms_a, terms_b):
        torch.testing.assert_close(ab, ta + tb, rtol=1e-5, atol=1e-6)


def test_joint_drop_nulls_properties_and_dataset_token(mp_model, matbench_batch):
    mp_model.train()
    trunk = _trunk(mp_model)
    trunk.joint_drop_prob = 1.0
    labels_seen = []
    original_ds = trunk.dataset_embedder.forward

    def ds_forward(labels, train, force_drop_ids=None):
        out = original_ds(labels, train, force_drop_ids=force_drop_ids)
        labels_seen.append(trunk.dataset_embedder.token_drop(labels, force_drop_ids))
        return out

    trunk.dataset_embedder.forward = ds_forward
    try:
        embeds, *_ = _capture(mp_model, matbench_batch, {n: _value for n in NAMES})
    finally:
        trunk.dataset_embedder.forward = original_ds
        trunk.joint_drop_prob = 0.0
    for name, emb in embeds.items():
        assert torch.equal(emb, torch.zeros_like(emb)), name
    assert labels_seen and all((lab == 0).all() for lab in labels_seen)


def test_band_gap_keys_unchanged_for_fullft_config(datamodule):
    model = build_model(compose_cfg(["experiment=fullft_bandgap"]))
    keys = [k for k in model.state_dict() if "band_gap" in k]
    trunk = "model.model."
    expected = {f"{trunk}band_gap_embedder.mlp.{i}.{p}" for i in (0, 2) for p in ("weight", "bias")}
    expected |= {f"{trunk}band_gap_block_proj.{i}.weight" for i in range(len(model.model.model.transformer.layers))}
    expected |= {f"{trunk}band_gap_output_proj.weight"}
    assert set(keys) == expected
