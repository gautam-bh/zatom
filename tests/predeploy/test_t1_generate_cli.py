"""Command-line parsing for multi-property generation (`scripts/eval_bandgap/generate_conditional.py`).

`--cond NAME=VALUE` sets a property (element sets as `Li-Fe-O`), `--guidance S` or
`--guidance NAME=S` sets shared or per-property strength, `--exclude Pb-Cd` bans elements.
"""

import importlib.util
import warnings

import pytest

from tests.predeploy.conftest import REPO_ROOT

_spec = importlib.util.spec_from_file_location(
    "generate_conditional", REPO_ROOT / "scripts" / "eval_bandgap" / "generate_conditional.py"
)
gen = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gen)


def test_parse_scalar_and_sets():
    conds, guidance = gen.parse_conditions(["band_gap=3", "chemical_system=Li-Fe-O"], [])
    assert conds == {"band_gap": 3.0, "chemical_system": [3, 26, 8]}
    assert guidance is None


def test_unknown_element_raises():
    with pytest.raises(ValueError, match="Xx"):
        gen.parse_conditions(["chemical_system=Li-Xx"], [])
    with pytest.raises(ValueError, match="li"):
        gen.parse_conditions(["chemical_system=li-O"], [])


def test_unknown_property_raises():
    with pytest.raises(ValueError, match="density"):
        gen.parse_conditions(["density=3"], [])


def test_required_outside_chemical_system_warns():
    with pytest.warns(UserWarning, match="required"):
        gen.parse_conditions(["chemical_system=Li-O", "required_elements=Fe"], [])


def test_required_inside_chemical_system_does_not_warn():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        gen.parse_conditions(["chemical_system=Li-Fe-O", "required_elements=Fe"], [])


def test_guidance_shared_and_per_property():
    _, g = gen.parse_conditions(["band_gap=3"], ["5"])
    assert g == 5.0
    _, g = gen.parse_conditions(["band_gap=3", "e_above_hull=0"], ["band_gap=5", "e_above_hull=2"])
    assert g == {"band_gap": 5.0, "e_above_hull": 2.0}
    with pytest.raises(ValueError):
        gen.parse_conditions(["band_gap=3"], ["5", "band_gap=2"])  # mixed forms


def test_out_of_range_scalar_warns():
    with pytest.warns(UserWarning, match="e_above_hull"):
        gen.parse_conditions(["e_above_hull=0.5"], [])


def test_parse_exclude():
    assert gen.parse_elements("Pb-Cd") == [82, 48]


MULTI = ["band_gap", "e_above_hull", "formation_energy_per_atom", "chemical_system", "required_elements"]


def test_band_gap_unset_on_multiprop_model_means_unconditioned():
    """`--cond e_above_hull=0` alone must not turn into a band gap sweep (spec: absent = unset)."""
    targets = gen.resolve_targets(None, {"e_above_hull": 0.0}, MULTI)
    assert len(targets) == 1 and targets[0] != targets[0]  # [nan]


def test_band_gap_targets():
    assert gen.resolve_targets(None, {"band_gap": 3.0}, MULTI) == [3.0]
    assert gen.resolve_targets([1.0, 2.0], {}, MULTI) == [1.0, 2.0]  # explicit sweep
    assert gen.resolve_targets(None, {}, ["band_gap"]) == [0.5, 1.0, 2.0, 3.0, 4.0]  # band gap model
    with pytest.raises(ValueError):
        gen.resolve_targets([1.0], {"band_gap": 3.0}, MULTI)  # both forms
