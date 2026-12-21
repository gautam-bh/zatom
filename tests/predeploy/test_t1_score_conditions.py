"""Scoring generated structures against the conditions they were sampled with.

`score_conditions.py` adds ok_<property> columns: chemical system is an exact element-set match,
required elements must all be present, formation energy must be within 0.1 eV/atom (ALIGNN).
"""

import importlib.util

import pandas as pd
from pymatgen.core import Lattice, Structure

from tests.predeploy.conftest import REPO_ROOT

_spec = importlib.util.spec_from_file_location(
    "score_conditions", REPO_ROOT / "scripts" / "eval_bandgap" / "score_conditions.py"
)
sc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sc)


def _cif(tmp_path, name, species):
    s = Structure(Lattice.cubic(4.0), species, [[0, 0, 0], [0.5, 0.5, 0.5], [0.5, 0, 0]][: len(species)])
    path = tmp_path / f"{name}.cif"
    s.to(filename=str(path))
    return str(path)


def test_element_checks():
    assert sc.chemical_system_ok({"Li", "O"}, "Li-O")
    assert not sc.chemical_system_ok({"Li", "O"}, "Li-Fe-O")  # Fe missing: not exact
    assert not sc.chemical_system_ok({"Li", "Fe", "O"}, "Li-O")  # extra element
    assert sc.required_ok({"Li", "Fe", "O"}, "Li-O")
    assert not sc.required_ok({"Li", "O"}, "Fe")


def test_score_manifest_element_columns(tmp_path):
    manifest = pd.DataFrame(
        {
            "id": ["a", "b", "c"],
            "relaxed_cif": [
                _cif(tmp_path, "a", ["Li", "O"]),
                _cif(tmp_path, "b", ["Li", "Fe", "O"]),
                None,  # failed relaxation
            ],
            "cond_chemical_system": ["Li-O", "Li-O", "Li-O"],
            "cond_required_elements": ["Li", "Fe", "Li"],
        }
    )
    out = sc.score_manifest(manifest, formation_energy=None)
    assert out["ok_chemical_system"].tolist() == [True, False, False]
    assert out["ok_required_elements"].tolist() == [True, True, False]
    assert "ok_formation_energy_per_atom" not in out


def test_formation_energy_tolerance(tmp_path):
    manifest = pd.DataFrame(
        {
            "id": ["a", "b"],
            "relaxed_cif": [_cif(tmp_path, "a", ["Li", "O"]), _cif(tmp_path, "b", ["Li", "O"])],
            "cond_formation_energy_per_atom": [-2.0, -1.0],
        }
    )
    out = sc.score_manifest(manifest, formation_energy=lambda structure: -1.95)
    assert out["pred_formation_energy_per_atom"].tolist() == [-1.95, -1.95]
    assert out["ok_formation_energy_per_atom"].tolist() == [True, False]


def test_condition_columns_listed():
    manifest = pd.DataFrame(columns=["id", "cond_chemical_system", "cond_e_above_hull", "target_bandgap"])
    assert sc.condition_columns(manifest) == ["chemical_system", "e_above_hull"]


def test_relax_output_keeps_condition_columns():
    """mlff_relax.py rebuilds rows by hand; the cond_* columns must survive into
    manifest_relaxed.csv, or the conditions stage (gated on them) is silently skipped."""
    spec = importlib.util.spec_from_file_location("mlff_relax", REPO_ROOT / "scripts" / "eval_bandgap" / "mlff_relax.py")
    relax = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(relax)
    manifest = pd.DataFrame(
        {"id": ["a", "b"], "target_bandgap": [None, None], "cond_chemical_system": ["Li-O", "Li-O"], "cif": ["x", "y"]}
    )
    result = pd.DataFrame({"id": ["b", "a"], "target_bandgap": [None, None], "e_relax": [1.0, 2.0]})
    out = relax.carry_condition_columns(result, manifest)
    assert out["cond_chemical_system"].tolist() == ["Li-O", "Li-O"]
    assert out["id"].tolist() == ["b", "a"] and out["e_relax"].tolist() == [1.0, 2.0]
    assert "cif" not in out
