"""Sampling batch construction split out of `sample_and_decode` (for GRPO rollouts).

`sample_and_decode` must equal build_sampling_batch -> TFT.sample -> decode_samples under the
same seed, so RL rollouts start from exactly the batches the eval samples.
"""

import torch

from tests.predeploy.test_t1_guidance import _elements, model  # noqa: F401

BINCOUNT = torch.tensor([0, 0, 1, 1, 1])


def _kwargs(model):
    return dict(dataset_index=model.dataset_to_index["matbench"], dataset_idx=model.dataset_to_idx["matbench"])


def test_sample_and_decode_equals_its_parts(model):
    cond = {"band_gap": torch.full((3,), 1.5), "chemical_system": _elements(3, 8)}
    torch.manual_seed(11)
    with torch.no_grad():
        ref, ref_batch = model.sample_and_decode(
            num_nodes_bincount=BINCOUNT, spacegroups_bincount=None, batch_size=3, cfg_scale=2.0,
            steps=3, conditions=cond, **_kwargs(model),
        )
    torch.manual_seed(11)
    with torch.no_grad():
        dense, token_mask, lengths = model.build_sampling_batch(BINCOUNT, None, 3, **_kwargs(model))
        x1, _ = model.model.sample(dense, steps=3, cfg_scale=2.0, use_cfg=True, conditions=cond)
        out, batch = model.decode_samples(x1, token_mask, lengths)
    for k in ref:
        torch.testing.assert_close(out[k], ref[k])
    torch.testing.assert_close(batch["num_atoms"], ref_batch["num_atoms"])


def test_given_lengths_are_used(model):
    dense, token_mask, lengths = model.build_sampling_batch(
        BINCOUNT, None, 3, sample_lengths=torch.tensor([2, 4, 3]), **_kwargs(model)
    )
    assert lengths.tolist() == [2, 4, 3]
    assert token_mask.sum(1).tolist() == [2, 4, 3]
    assert dense["max_num_tokens"].tolist() == [2, 4, 3]
