"""Score generated structures against the non-band-gap conditions they were sampled with.

Reads a manifest whose `cond_<property>` columns record each structure's conditions (written by
generate_conditional.py; carried through the later stages) and adds, per property set:

- `ok_chemical_system`: the structure's element set is exactly the requested one;
- `ok_required_elements`: every requested element is present;
- `pred_formation_energy_per_atom` / `ok_formation_energy_per_atom`: ALIGNN `mp_e_form_alignn`
  prediction within 0.1 eV/atom of the target.

Energy above hull is not scored here: the existing E_hull stage (compute_ehull.py) and its
metastable flag judge it. Band gap is scored by predict_bandgap.py as before.

Element checks run anywhere pymatgen does; formation energy needs the ALIGNN env, as
predict_bandgap.py --backend alignn does:

    /pscratch/sd/g/gautama/envs/alignn1/bin/python scripts/eval_bandgap/score_conditions.py \
        --manifest $D/manifest_ehull.csv          # writes $D/manifest_conditions.csv
"""

import argparse
from pathlib import Path
from typing import Callable

import pandas as pd
from pymatgen.core import Structure

FORMATION_ENERGY_TOLERANCE = 0.1  # eV/atom


def chemical_system_ok(elements: set[str], chemical_system: str) -> bool:
    """Whether the structure's element set is exactly `Li-Fe-O`-style `chemical_system`."""
    return elements == set(chemical_system.split("-"))


def required_ok(elements: set[str], required: str) -> bool:
    """Whether every element of `Li-O`-style `required` is in the structure."""
    return set(required.split("-")) <= elements


def condition_columns(manifest: pd.DataFrame) -> list[str]:
    """Names of the properties the manifest records conditions for (`cond_<name>` columns)."""
    return [c[len("cond_") :] for c in manifest.columns if c.startswith("cond_")]


def score_manifest(
    manifest: pd.DataFrame,
    formation_energy: Callable[[Structure], float] | None,
    cif_col: str = "relaxed_cif",
) -> pd.DataFrame:
    """Add ok_<property> columns for the manifest's element-set and formation energy conditions.

    A structure without a CIF (failed relaxation) or that fails to load is not on target.
    `formation_energy=None` skips the formation energy columns.
    """
    out = manifest.copy()
    conds = condition_columns(manifest)
    structures = []
    for path in manifest[cif_col]:
        try:
            structures.append(Structure.from_file(path) if pd.notna(path) else None)
        except Exception as e:  # noqa: BLE001 - unreadable CIFs count as misses
            print(f"Could not read {path}: {e}")
            structures.append(None)
    elements = [None if s is None else {el.symbol for el in s.composition.elements} for s in structures]

    if "chemical_system" in conds:
        out["ok_chemical_system"] = [
            e is not None and pd.notna(c) and chemical_system_ok(e, c)
            for e, c in zip(elements, manifest["cond_chemical_system"])
        ]
    if "required_elements" in conds:
        out["ok_required_elements"] = [
            e is not None and pd.notna(r) and required_ok(e, r)
            for e, r in zip(elements, manifest["cond_required_elements"])
        ]
    if "formation_energy_per_atom" in conds and formation_energy is not None:
        preds = []
        for s in structures:
            try:
                preds.append(formation_energy(s) if s is not None else None)
            except Exception as e:  # noqa: BLE001
                print(f"Formation energy prediction failed: {e}")
                preds.append(None)
        pred = pd.Series(preds, index=out.index, dtype=float)
        out["pred_formation_energy_per_atom"] = pred
        target = manifest["cond_formation_energy_per_atom"].astype(float)
        out["ok_formation_energy_per_atom"] = (
            (pred - target).abs() <= FORMATION_ENERGY_TOLERANCE
        ).fillna(False)
    return out


def make_alignn_formation_energy() -> Callable[[Structure], float]:
    """ALIGNN `mp_e_form_alignn` (formation energy per atom on MP, eV/atom)."""
    import torch
    from alignn.graphs import Graph
    from alignn.pretrained import get_figshare_model
    from jarvis.core.atoms import pmg_to_atoms

    model = get_figshare_model("mp_e_form_alignn")
    model.eval()

    def predict(structure: Structure) -> float:
        atoms = pmg_to_atoms(structure)
        g, lg = Graph.atom_dgl_multigraph(atoms, cutoff=8.0, max_neighbors=12)[:2]
        lat = torch.tensor(atoms.lattice_mat, dtype=torch.float32)
        with torch.no_grad():
            try:
                out = model([g, lg, lat])
            except (ValueError, TypeError):  # older alignn takes [g, lg]
                out = model([g, lg])
        return float(out.detach().cpu().numpy().ravel()[0])

    return predict


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--manifest", required=True)
    p.add_argument("--out", default=None, help="Output dir (default: the manifest's)")
    p.add_argument("--cif-col", default="relaxed_cif")
    args = p.parse_args()

    manifest = pd.read_csv(args.manifest)
    conds = condition_columns(manifest)
    formation_energy = make_alignn_formation_energy() if "formation_energy_per_atom" in conds else None
    out = score_manifest(manifest, formation_energy, cif_col=args.cif_col)
    out_dir = Path(args.out) if args.out else Path(args.manifest).parent
    out.to_csv(out_dir / "manifest_conditions.csv", index=False)
    for col in [c for c in out.columns if c.startswith("ok_")]:
        print(f"{col}: {int(out[col].sum())}/{len(out)}")


if __name__ == "__main__":
    main()
