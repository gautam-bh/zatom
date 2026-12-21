"""Property labels for multi-property conditioning.

MP20 structures get band gap, energy above hull and formation energy from the public MP20
`all.csv` (keyed by Materials Project id); matbench structures get NaN there (band gap still comes
from matbench's own target). Every structure gets its element set (chemical system) and a random
non-empty subset of it (required elements), computed from its atoms.
"""

import os

import pytest
import torch
from torch.utils.data import ConcatDataset
from torch_geometric.loader import DataLoader

from tests.predeploy.conftest import REPO_ROOT
from zatom.data.components.property_labels import (
    PROP_COLUMNS,
    element_multihot,
    load_mp20_props,
    mp20_props_transform,
    nan_props_transform,
    sample_required_subset,
)

CSV = os.path.join(REPO_ROOT, "data", "mp_20", "raw", "all.csv")
MP20_PT = os.path.join(REPO_ROOT, "data", "mp_20", "processed", "mp20.pt")
pytestmark = pytest.mark.skipif(not os.path.exists(CSV), reason="data/mp_20/raw/all.csv missing")


@pytest.fixture(scope="module")
def table():
    return load_mp20_props(CSV)


def test_prop_columns():
    assert PROP_COLUMNS == ("band_gap", "e_above_hull", "formation_energy_per_atom")


def test_mp20_csv_covers_every_processed_id(table):
    data = torch.load(MP20_PT, weights_only=False)[0]
    ids = data["id"]
    missing = [i for i in ids if i not in table]
    assert len(ids) == 45229 and not missing, missing[:5]


def test_mp20_props_match_csv(table):
    torch.testing.assert_close(
        table["mp-1221227"], torch.tensor([0.2133, 0.0430, -1.6375]), atol=1e-3, rtol=0
    )


def test_mp20_props_transform_sets_props_and_rejects_unknown_ids(table):
    from torch_geometric.data import Data

    data = mp20_props_transform(Data(id="mp-1221227"), table)
    assert data.props.shape == (1, 3)
    with pytest.raises(KeyError):
        mp20_props_transform(Data(id="mp-does-not-exist"), table)


def test_mixed_batch_collates(datamodule, table):
    """Matbench and MP20 samples go into one batch, each with a (1, 3) `props`."""
    from functools import partial

    from zatom.data.components.mp20_dataset import MP20
    from zatom.data.joint_datamodule import global_property_custom_transform

    def mp20_transform(data):
        data = global_property_custom_transform(data, num_properties=19)
        return mp20_props_transform(data, table)

    mp20 = MP20(root=os.path.join(REPO_ROOT, "data", "mp_20"), transform=mp20_transform)
    mb = datamodule.matbench_train_dataset
    mb.transform = nan_props_transform
    try:
        loader = DataLoader(ConcatDataset([mb[:2], mp20[:2]]), batch_size=4, shuffle=False)
        batch = next(iter(loader))
    finally:
        mb.transform = None
    assert batch.props.shape == (4, 3)
    assert torch.isnan(batch.props[:2]).all() and not torch.isnan(batch.props[2:]).any()


def test_multihot_ignores_padding_and_mask():
    atom_types = torch.tensor([[3, 8, 8, 0], [26, 100, 0, 0]])  # 0 = pad, 100 = mask token
    real = torch.tensor([[True, True, True, False], [True, True, False, False]])
    mh = element_multihot(atom_types, real, num_elements=100)
    assert mh.shape == (2, 100)
    assert mh[0].nonzero().flatten().tolist() == [3, 8]
    assert mh[1].nonzero().flatten().tolist() == [26]


def test_required_is_nonempty_subset():
    mh = torch.zeros(3, 100)
    mh[0, [3, 8, 26]] = 1
    mh[1, [11]] = 1  # row 2 stays empty: null in, null out
    g = torch.Generator().manual_seed(0)
    sizes = set()
    for _ in range(200):
        req = sample_required_subset(mh, generator=g)
        assert ((req > 0) <= (mh > 0)).all()
        assert req[0].sum() >= 1 and req[1].sum() == 1 and req[2].sum() == 0
        sizes.add(int(req[0].sum()))
    assert sizes == {1, 2, 3}


def _dense_batch(model, batch):
    """The dense batch the LightningModule hands the TFT."""
    from tests.predeploy.conftest import prepare_batch

    seen = {}
    tft = model.model
    original = tft.forward

    def forward(dense, *a, **kw):
        seen["dense"] = dense.clone()
        return original(dense, *a, **kw)

    tft.forward = forward
    try:
        with torch.no_grad():
            model.forward(prepare_batch(model, batch))
    finally:
        tft.forward = original
    return seen["dense"]


def test_dense_batch_carries_every_property(datamodule, matbench_batch):
    from tests.predeploy.conftest import attach_stub_trainer, build_model, compose_cfg
    from tests.predeploy.test_t1_multiprop import NAMES, PROPERTY_OVERRIDES

    old = attach_stub_trainer(build_model(compose_cfg(["experiment=fullft_bandgap"])), datamodule)
    new = attach_stub_trainer(build_model(compose_cfg(PROPERTY_OVERRIDES)), datamodule)
    old.eval(), new.eval()
    d_old, d_new = _dense_batch(old, matbench_batch), _dense_batch(new, matbench_batch)
    # matbench band gaps are unchanged; the other scalars are unknown for matbench
    torch.testing.assert_close(d_new["band_gap"], d_old["band_gap"], rtol=0, atol=0)
    assert torch.isnan(d_new["e_above_hull"]).all()
    assert torch.isnan(d_new["formation_energy_per_atom"]).all()
    for name in NAMES:
        assert name in d_new.keys(), name
    cs, req = d_new["chemical_system"], d_new["required_elements"]
    assert cs.shape[-1] == 100 and (cs.sum(-1) >= 1).all()
    assert ((req > 0) <= (cs > 0)).all() and (req.sum(-1) >= 1).all()
    # the band-gap-only model gets no new keys
    assert "chemical_system" not in d_old.keys()


def test_qm9_sample_collates_with_mp20_labels(table):
    """QM9 (or any dataset) must carry `props` too: PyG collate raises KeyError on a batch whose
    first sample has `props` and a later one does not (MP20 + QM9 is the pretraining mix)."""
    from torch_geometric.data import Batch, Data

    from zatom.data.joint_datamodule import qm9_custom_transform

    raw = Data(z=torch.tensor([6, 1, 1, 1, 1]), pos=torch.randn(5, 3), name="gdb_1", y=torch.zeros(1, 19))
    qm9 = qm9_custom_transform(raw, removeHs=True)
    assert qm9.props.shape == (1, 3) and torch.isnan(qm9.props).all()
    mp20 = Data(props=torch.zeros(1, 3), num_nodes=2)
    batch = Batch.from_data_list([mp20, Data(props=qm9.props, num_nodes=1)])
    assert batch.props.shape == (2, 3)
