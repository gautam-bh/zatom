"""Full fine-tuning with per-block band gap injection (`experiment=fullft_bandgap`).

Checks that the variant is wired as intended: no LoRA and nothing frozen; one zero-initialized
projection per trunk block plus one on the trunk output, so training starts from the pretrained model's exact outputs; a null
band gap adds nothing at any block (CFG's unconditional pass stays clean); gradients reach every
block projection; and a pretrained checkpoint loads with only the new modules absent.
"""

import pytest
import torch

from tests.predeploy.conftest import attach_stub_trainer, build_model, compose_cfg, prepare_batch

NEW_MODULES = ("band_gap_embedder.", "band_gap_block_proj.", "band_gap_output_proj.")
PATHS = ("band_gap_per_block", "band_gap_output")


@pytest.fixture(scope="module")
def fullft_cfg():
    return compose_cfg(["experiment=fullft_bandgap"])


@pytest.fixture()
def fullft_model(fullft_cfg, datamodule):
    torch.manual_seed(0)
    return attach_stub_trainer(build_model(fullft_cfg), datamodule)


def _trunk(model):
    return model.model.model  # Zatom -> TFT -> TransformerModule


def _loss(model, batch, seed=0):
    torch.manual_seed(seed)
    return model.forward(prepare_batch(model, batch))["loss"]


def _fix_band_gap(model, value):
    """Feed `value` eV (NaN = null condition) to the embedder in place of the batch's gaps."""
    embedder = _trunk(model).band_gap_embedder
    original = embedder.forward
    embedder.forward = lambda band_gap, *a, **kw: original(torch.full_like(band_gap, value), *a, **kw)
    return lambda: setattr(embedder, "forward", original)


def _set_paths(model, on):
    for flag in PATHS:
        setattr(_trunk(model), flag, on)


def _new_projections(model):
    trunk = _trunk(model)
    return [*trunk.band_gap_block_proj, trunk.band_gap_output_proj]


def test_config_is_full_finetuning_with_per_block_injection(fullft_cfg, fullft_model):
    assert fullft_cfg.model.architecture.lora_rank == 0
    assert "lora_bandgap_finetuning" not in fullft_cfg.callbacks
    assert fullft_cfg.model.optimizer.lr < 5e-4
    assert not any("lora_" in n for n, _ in fullft_model.named_parameters())
    assert all(p.requires_grad for p in fullft_model.parameters())
    trunk = _trunk(fullft_model)
    assert trunk.band_gap_per_block and trunk.band_gap_input and trunk.band_gap_output
    assert len(trunk.band_gap_block_proj) == len(trunk.transformer.layers)
    for proj in _new_projections(fullft_model):
        assert proj.bias is None
        assert (proj.weight == 0).all()


def test_zero_init_leaves_outputs_unchanged(fullft_model, matbench_batch):
    """At init the per-block and output paths are exact no-ops: same loss with them switched off."""
    fullft_model.eval()
    with torch.no_grad():
        with_blocks = _loss(fullft_model, matbench_batch)
        _set_paths(fullft_model, False)
        without_blocks = _loss(fullft_model, matbench_batch)
    _set_paths(fullft_model, True)
    torch.testing.assert_close(with_blocks, without_blocks, rtol=0, atol=0)


def test_null_band_gap_adds_nothing_but_a_real_one_does(fullft_model, matbench_batch):
    fullft_model.eval()
    torch.manual_seed(1)
    for proj in _new_projections(fullft_model):  # as if trained
        torch.nn.init.normal_(proj.weight, std=0.5)

    def loss_on_off(value):
        restore = _fix_band_gap(fullft_model, value)
        try:
            with torch.no_grad():
                on = _loss(fullft_model, matbench_batch)
                _set_paths(fullft_model, False)
                off = _loss(fullft_model, matbench_batch)
        finally:
            _set_paths(fullft_model, True)
            restore()
        return on, off

    on, off = loss_on_off(float("nan"))
    torch.testing.assert_close(on, off, rtol=0, atol=0)
    on, off = loss_on_off(4.0)
    assert not torch.allclose(on, off), "a 4 eV band gap should change the output via the blocks"


def test_gradients_reach_every_block_projection_and_the_backbone(fullft_model, matbench_batch):
    fullft_model.train()
    _trunk(fullft_model).band_gap_embedder.dropout_prob = 0.0  # keep every sample conditioned
    _loss(fullft_model, matbench_batch).backward()
    # Zero-init projections still get gradients: d(loss)/dW = grad_out * embedding^T
    for i, proj in enumerate(_new_projections(fullft_model)):
        assert proj.weight.grad is not None and proj.weight.grad.abs().sum() > 0, f"proj {i}"
    q = next(p for n, p in fullft_model.named_parameters() if n.endswith("q_proj.weight"))
    assert q.grad is not None and q.grad.abs().sum() > 0, "pretrained weights must train too"


def _init_run(model, datamodule, tmp_path):
    ckpt = tmp_path / "pretrained.ckpt"
    ckpt.touch()
    return attach_stub_trainer(model, datamodule, ckpt_path=str(ckpt), pretrained_ckpt_path=str(ckpt))


def _pretrained_state_dict(model):
    """What a pretrained checkpoint of this model holds: everything but the new modules."""
    return {
        k: (torch.randn_like(v) if v.is_floating_point() else v.clone())
        for k, v in model.state_dict().items()
        if not any(s in k for s in NEW_MODULES)
    }


def test_pretrained_checkpoint_loads_with_only_new_modules_missing(fullft_cfg, datamodule, tmp_path):
    model = _init_run(build_model(fullft_cfg), datamodule, tmp_path)
    state_dict = _pretrained_state_dict(model)
    checkpoint = {"state_dict": dict(state_dict), "loops": {}, "optimizer_states": []}
    model.on_load_checkpoint(checkpoint)
    result = model.load_state_dict(checkpoint["state_dict"], strict=False)
    assert not result.unexpected_keys, result.unexpected_keys[:8]
    assert result.missing_keys and all(any(s in k for s in NEW_MODULES) for k in result.missing_keys)
    for key, val in state_dict.items():
        torch.testing.assert_close(model.state_dict()[key], val, msg=key)


def test_missing_base_weight_is_an_error(fullft_cfg, datamodule, tmp_path):
    model = _init_run(build_model(fullft_cfg), datamodule, tmp_path)
    state_dict = _pretrained_state_dict(model)
    del state_dict[next(k for k in state_dict if k.endswith("q_proj.weight"))]
    with pytest.raises(RuntimeError, match="q_proj"):
        model.on_load_checkpoint({"state_dict": state_dict, "loops": {}, "optimizer_states": []})


def test_output_path_alone_changes_the_output(fullft_model, matbench_batch):
    """The output projection acts on its own, not only through the block projections."""
    fullft_model.eval()
    trunk = _trunk(fullft_model)
    torch.manual_seed(2)
    torch.nn.init.normal_(trunk.band_gap_output_proj.weight, std=0.5)
    restore = _fix_band_gap(fullft_model, 4.0)
    try:
        with torch.no_grad():
            on = _loss(fullft_model, matbench_batch)
            trunk.band_gap_output = False
            off = _loss(fullft_model, matbench_batch)
    finally:
        trunk.band_gap_output = True
        restore()
    assert not torch.allclose(on, off)


def test_every_trainable_weight_gets_a_gradient_after_the_configured_freeze(
    fullft_cfg, fullft_model, matbench_batch
):
    """DDP (find_unused_parameters=false) aborts if any trainable weight gets no gradient.

    The login-node smoke run hit exactly that: the aux property / energy / force heads are
    unused with the aux loss off. `callbacks.freeze_unused_heads` freezes them; check that
    nothing else is left without a gradient, and that only those heads are frozen.
    """
    import hydra

    hydra.utils.instantiate(fullft_cfg.callbacks.freeze_unused_heads).freeze_before_training(
        fullft_model
    )
    frozen = {n for n, p in fullft_model.named_parameters() if not p.requires_grad}
    heads = tuple(f"model.{m}." for m in fullft_cfg.callbacks.freeze_unused_heads.modules)
    assert frozen and all(n.startswith(heads) for n in frozen), sorted(frozen)

    fullft_model.train()
    _trunk(fullft_model).band_gap_embedder.dropout_prob = 0.0
    _loss(fullft_model, matbench_batch).backward()
    no_grad = [
        n for n, p in fullft_model.named_parameters() if p.requires_grad and p.grad is None
    ]
    assert not no_grad, f"DDP would abort: no gradient for {no_grad}"
