"""Property embedders for multi-property conditioning (scalar and element-set).

A null input (NaN scalar, empty element set) must embed to exactly zero so an unset property adds
nothing anywhere; `drop_mask` lets the trunk null chosen samples (joint CFG dropout); band gap's
embedder keeps its parameter names so existing checkpoints load.
"""

import torch

from zatom.models.architectures.transformer.band_gap_embedder import BandGapEmbedder
from zatom.models.architectures.transformer.property_embedders import (
    ElementSetEmbedder,
    ScalarPropertyEmbedder,
)

H = 8


def _multihot(*sets, n=100):
    x = torch.zeros(len(sets), n)
    for row, zs in enumerate(sets):
        x[row, list(zs)] = 1.0
    return x


def test_null_embeds_to_exact_zero():
    torch.manual_seed(0)
    scalar = ScalarPropertyEmbedder(H)
    out = scalar(torch.tensor([float("nan"), 2.0]), train=False)
    assert torch.equal(out[0], torch.zeros(H))
    assert out[1].abs().sum() > 0
    elements = ElementSetEmbedder(H)
    out = elements(_multihot([], [3, 8]), train=False)
    assert torch.equal(out[0], torch.zeros(H))
    assert out[1].abs().sum() > 0


def test_is_null():
    assert ScalarPropertyEmbedder(H).is_null(torch.tensor([float("nan"), 0.0])).tolist() == [True, False]
    assert ElementSetEmbedder(H).is_null(_multihot([], [8])).tolist() == [True, False]


def test_drop_mask_nulls_selected_rows():
    torch.manual_seed(0)
    for emb, x in (
        (ScalarPropertyEmbedder(H, dropout_prob=0.0), torch.tensor([1.0, 1.0])),
        (ElementSetEmbedder(H, dropout_prob=0.0), _multihot([8], [8])),
    ):
        out = emb(x, train=True, drop_mask=torch.tensor([True, False]))
        assert torch.equal(out[0], torch.zeros(H))
        assert out[1].abs().sum() > 0


def test_force_uncond_returns_zeros():
    out = ElementSetEmbedder(H)(_multihot([8]), train=False, force_uncond=True)
    assert torch.equal(out, torch.zeros(1, H))


def test_standardisation_applied():
    torch.manual_seed(0)
    emb = ScalarPropertyEmbedder(H, shift=1.0, scale=2.0)
    out = emb(torch.tensor([3.0]), train=False)
    assert torch.allclose(out, emb.mlp(torch.tensor([[1.0]])))


def test_band_gap_embedder_keys_unchanged():
    assert set(BandGapEmbedder(H).state_dict()) == {
        "mlp.0.weight",
        "mlp.0.bias",
        "mlp.2.weight",
        "mlp.2.bias",
    }
    assert isinstance(BandGapEmbedder(H), ScalarPropertyEmbedder)


def test_set_embedder_distinguishes_sets():
    torch.manual_seed(0)
    out = ElementSetEmbedder(H)(_multihot([3, 8], [26, 8]), train=False)
    assert not torch.allclose(out[0], out[1])
