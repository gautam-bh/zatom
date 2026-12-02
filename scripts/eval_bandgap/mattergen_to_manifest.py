"""Turn MatterGen outputs into the eval pipeline's manifest.csv, so sun_filter.py etc. run unchanged.

Expects the layout written by run_mattergen_eval.sh: <set_dir>/raw/<chunk>/ per mattergen-generate
call, each with generated_crystals_cif.zip and a chunk_meta.json holding the target band gap (null =
unconditional). Writes <set_dir>/cifs/gen_XXXXXX.cif, <set_dir>/manifest.csv (id, target_bandgap,
num_atoms, cif, decode_ok, chunk) and <set_dir>/generation_meta.json. Needs only pymatgen + pandas.

    python scripts/eval_bandgap/mattergen_to_manifest.py $SCRATCH/zatom_eval/mg_test
"""

import json
import sys
import zipfile
from pathlib import Path

import pandas as pd
from pymatgen.core import Structure


def main():
    set_dir = Path(sys.argv[1])
    cif_dir = set_dir / "cifs"
    cif_dir.mkdir(exist_ok=True)
    rows, metas = [], []
    for chunk in sorted(p for p in (set_dir / "raw").iterdir() if p.is_dir() and not p.name.endswith(".tmp")):
        zpath = chunk / "generated_crystals_cif.zip"
        if not zpath.exists():
            print(f"skipping incomplete chunk {chunk.name}")
            continue
        meta = json.loads((chunk / "chunk_meta.json").read_text())
        metas.append({"chunk": chunk.name, **meta})
        with zipfile.ZipFile(zpath) as z:
            for name in sorted(z.namelist(), key=lambda n: (len(n), n)):  # gen_2 before gen_10
                if not name.endswith(".cif"):
                    continue
                sid = f"gen_{len(rows):06d}"
                path = cif_dir / f"{sid}.cif"
                text = z.read(name).decode()
                row = {"id": sid, "target_bandgap": meta["target_bandgap"], "num_atoms": None,
                       "cif": str(path), "decode_ok": False, "chunk": f"{chunk.name}/{name}"}
                try:
                    s = Structure.from_str(text, fmt="cif")
                    s.to(filename=str(path))
                    row.update(num_atoms=len(s), decode_ok=True)
                except Exception as e:  # noqa: BLE001
                    print(f"decode failed for {chunk.name}/{name}: {e}")
                rows.append(row)
    manifest = pd.DataFrame(rows)
    manifest.to_csv(set_dir / "manifest.csv", index=False)
    (set_dir / "generation_meta.json").write_text(json.dumps({"generator": "mattergen", "chunks": metas}, indent=2))
    print(f"{int(manifest['decode_ok'].sum())}/{len(manifest)} structures -> {set_dir / 'manifest.csv'}")
    print(manifest.groupby(manifest["target_bandgap"].fillna(-1))["num_atoms"].describe())


if __name__ == "__main__":
    main()
