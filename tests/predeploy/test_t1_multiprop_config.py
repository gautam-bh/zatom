"""`experiment=multiprop`: config, gradients under the freeze, and starting from epoch 9.

- The config builds the five properties with per-block and output paths and the joint CFG drop.
- Every trainable weight gets a gradient even on a matbench-only batch (energy above hull and
  formation energy unknown there): DDP with find_unused_parameters=false aborts otherwise.
- The fullft_bandgap epoch-9 checkpoint loads with only the four new properties' modules missing,
  band gap weights intact, and none of its training state (loops, optimizer, callbacks incl. the
  Timer that used up its 11 h) carried into the new run.
"""

import os

import hydra
import pytest
import torch

from tests.predeploy.conftest import attach_stub_trainer, build_model, compose_cfg, prepare_batch
from zatom.train_fm import find_latest_step_checkpoint

NAMES = ("band_gap", "e_above_hull", "formation_energy_per_atom", "chemical_system", "required_elements")
NEW = NAMES[1:]
E9 = os.path.join(os.environ.get("SCRATCH", "/nonexistent"), "zatom_eval", "ckpts", "fullft_e9.ckpt")


@pytest.fixture(scope="module")
def cfg():
    return compose_cfg(["experiment=multiprop"])


def test_config_builds_five_properties(cfg, datamodule):
    trunk = build_model(cfg).model.model
    assert trunk.property_names == list(NAMES)
    assert trunk.property_per_block and trunk.property_output and trunk.property_input
    assert trunk.joint_drop_prob == 0.1
    assert cfg.data.datamodule.datasets.mp20.proportion == 1.0
    assert cfg.callbacks.model_checkpoint.filename.startswith("multiprop-epoch@")
    assert cfg.model.optimizer.lr < 5e-4  # full fine-tuning LR, as fullft_bandgap


def test_every_trainable_weight_gets_a_gradient(cfg, datamodule, matbench_batch):
    torch.manual_seed(0)
    model = attach_stub_trainer(build_model(cfg), datamodule)
    hydra.utils.instantiate(cfg.callbacks.freeze_unused_heads).freeze_before_training(model)
    model.train()
    trunk = model.model.model
    for name in NAMES:
        getattr(trunk, f"{name}_embedder").dropout_prob = 0.0
    trunk.joint_drop_prob = 0.0
    torch.manual_seed(0)
    model.forward(prepare_batch(model, matbench_batch))["loss"].backward()
    no_grad = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
    assert not no_grad, f"DDP would abort: no gradient for {no_grad}"


def test_latest_step_checkpoint_wins_over_the_pretrained_one(tmp_path):
    """A requeued run resumes from its own step checkpoint, not from epoch 9 again."""
    (tmp_path / "3-500.ckpt").touch()
    (tmp_path / "5-800.ckpt").touch()
    (tmp_path / "multiprop-epoch@4-step@700.ckpt").touch()
    assert os.path.basename(find_latest_step_checkpoint(str(tmp_path))) == "5-800.ckpt"


@pytest.mark.skipif(not os.path.exists(E9), reason="fullft_bandgap epoch-9 checkpoint not on scratch")
def test_epoch9_checkpoint_loads_without_its_training_state(datamodule):
    model = build_model(compose_cfg(["experiment=multiprop"], tiny=False))
    model = attach_stub_trainer(model, datamodule, ckpt_path=E9, pretrained_ckpt_path=E9)
    checkpoint = torch.load(E9, map_location="cpu", weights_only=False)
    assert "loops" in checkpoint and checkpoint.get("callbacks")  # it has training state to drop
    band_gap_before = {k: v.clone() for k, v in checkpoint["state_dict"].items() if "band_gap" in k}
    model.on_load_checkpoint(checkpoint)
    assert "loops" not in checkpoint and "callbacks" not in checkpoint  # Timer state is in callbacks
    assert checkpoint["optimizer_states"] == []
    result = model.load_state_dict(checkpoint["state_dict"], strict=False)
    assert not result.unexpected_keys, result.unexpected_keys[:8]
    new_mods = tuple(f"{n}_{part}" for n in NEW for part in ("embedder.", "block_proj.", "output_proj."))
    assert all(any(m in k for m in new_mods) for k in result.missing_keys), result.missing_keys[:8]
    assert len(result.missing_keys) == 4 * (4 + 16 + 1)
    state = model.state_dict()
    for key, value in band_gap_before.items():
        assert torch.equal(state[key], value), key


def test_config_requires_band_gap_from_the_checkpoint(cfg):
    assert list(cfg.model.required_pretrained_properties) == ["band_gap"]


@pytest.mark.skipif(not os.path.exists(E9), reason="fullft_bandgap epoch-9 checkpoint not on scratch")
def test_checkpoint_without_band_gap_weights_is_refused(datamodule):
    """Pointing the run at a checkpoint without band gap weights (e.g. the base model) must not
    silently train band gap from scratch (spec anti-goal)."""
    model = build_model(compose_cfg(["experiment=multiprop"], tiny=False))
    model = attach_stub_trainer(model, datamodule, ckpt_path=E9, pretrained_ckpt_path=E9)
    checkpoint = torch.load(E9, map_location="cpu", weights_only=False)
    checkpoint["state_dict"] = {k: v for k, v in checkpoint["state_dict"].items() if "band_gap" not in k}
    with pytest.raises(RuntimeError, match="band_gap"):
        model.on_load_checkpoint(checkpoint)


DROPOUT = {
    "band_gap": 0.3,
    "e_above_hull": 0.3,
    "formation_energy_per_atom": 0.3,
    "chemical_system": 0.5,
    "required_elements": 0.5,
}


def test_dropout_rates(cfg, datamodule):
    """Numeric properties drop 0.3 and the element sets 0.5 (user decision 2026-12-21), so
    single- and partial-property states are common in training; joint drop stays 0.1."""
    trunk = build_model(cfg).model.model
    for name, p in DROPOUT.items():
        assert getattr(trunk, f"{name}_embedder").dropout_prob == p, name
    assert trunk.joint_drop_prob == 0.1


def test_band_gap_only_state_is_common(cfg, datamodule):
    """On a matbench-like sample (band gap + both element sets known), "only band gap kept" should
    occur ~0.7 * 0.5 * 0.5 = 17.5% of the time before the joint drop (it was 0.8% at p = 0.1)."""
    trunk = build_model(cfg).model.model
    trunk.train()
    n = 20000
    torch.manual_seed(0)
    elements = torch.zeros(n, 100)
    elements[:, [3, 8]] = 1.0
    kept = {}
    for name, x in (("band_gap", torch.full((n,), 2.0)), ("chemical_system", elements), ("required_elements", elements)):
        emb = getattr(trunk, f"{name}_embedder")(x, train=True)
        kept[name] = emb.abs().sum(-1) > 0
    only_band_gap = (kept["band_gap"] & ~kept["chemical_system"] & ~kept["required_elements"]).float().mean()
    assert abs(only_band_gap.item() - 0.175) < 0.015, only_band_gap
