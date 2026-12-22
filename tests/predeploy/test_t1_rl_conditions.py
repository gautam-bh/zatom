"""GRPO condition sets (zatom/rl/conditions.py): drawn from real MP20 rows."""

import math

import numpy as np
import pandas as pd
import pytest
import torch

from zatom.rl.conditions import (
    PROPERTIES,
    ConditionSet,
    load_mp20_labels,
    sample_condition_sets,
    to_condition_tensors,
)


@pytest.fixture
def labels():
    return pd.DataFrame(
        {
            "band_gap": [0.0, 1.5, 3.2],
            "e_above_hull": [0.0, 0.02, 0.1],
            "formation_energy_per_atom": [-0.5, -1.5, -2.5],
            "elements": [["Na", "Cl"], ["Li", "Mn", "O"], ["Ga", "N"]],
        }
    )


def test_loads_real_mp20_labels():
    df = load_mp20_labels()
    assert len(df) > 40000
    assert set(df.columns) >= {"band_gap", "e_above_hull", "formation_energy_per_atom", "elements"}
    assert isinstance(df.elements.iloc[0], list) and all(isinstance(e, str) for e in df.elements.iloc[0])


def test_empty_fraction(labels):
    sets = sample_condition_sets(labels, 2000, np.random.default_rng(0), p_empty=0.2)
    frac = np.mean([len(s.values) == 0 for s in sets])
    assert 0.17 < frac < 0.23


def test_values_come_from_one_row_and_required_within_chemsys(labels):
    sets = sample_condition_sets(labels, 500, np.random.default_rng(1), p_empty=0.0)
    for s in sets:
        v = s.values
        assert v, "p_empty=0 must give non-empty sets"
        row = labels.iloc[s.row]
        for name in ("band_gap", "e_above_hull", "formation_energy_per_atom"):
            if name in v:
                assert v[name] == row[name]
        if "chemical_system" in v:
            assert sorted(v["chemical_system"]) == sorted(row["elements"])
        if "required_elements" in v:
            assert v["required_elements"] and set(v["required_elements"]) <= set(row["elements"])


def test_guidance_shared_or_per_property(labels):
    sets = sample_condition_sets(labels, 1000, np.random.default_rng(2), scales=(1, 2, 3, 5),
                                 p_per_property=0.25)
    per_prop = [s for s in sets if isinstance(s.guidance, dict)]
    assert per_prop, "some multi-property sets must use per-property guidance"
    for s in per_prop:
        assert len(s.values) >= 2 and set(s.guidance) == set(s.values)
        assert set(s.guidance.values()) <= {1, 2, 3, 5}
    for s in sets:
        if not isinstance(s.guidance, dict):
            assert s.guidance in (1, 2, 3, 5)
    multi = [s for s in sets if len(s.values) >= 2]
    assert 0.15 < len(per_prop) / len(multi) < 0.35


def test_tensors_repeat_each_set_g_times_with_nulls():
    sets = [
        ConditionSet(values={"band_gap": 1.5, "chemical_system": ["Li", "O"]}, guidance=2, row=0),
        ConditionSet(values={}, guidance=1, row=1),
    ]
    t = to_condition_tensors(sets, G=3, property_names=PROPERTIES, num_elements=100, device="cpu")
    assert t["band_gap"].shape == (6,)
    assert t["band_gap"][:3].tolist() == [1.5] * 3 and all(math.isnan(x) for x in t["band_gap"][3:].tolist())
    assert torch.isnan(t["formation_energy_per_atom"]).all()
    cs = t["chemical_system"]
    assert cs.shape == (6, 100)
    assert cs[0, 3] == 1 and cs[0, 8] == 1 and cs[0].sum() == 2  # Li = 3, O = 8
    assert cs[3:].sum() == 0 and t["required_elements"].sum() == 0
