#!/bin/bash
# Host-side smoke test of all three reward workers on NaCl (run on a login node, outside shifter).
# Expected: structure valid/known/ehull<0.05; ALIGNN band gap > 3 eV and formation energy ~ -2.1;
# MEGNet band gap > 3 eV. Prints PASS/FAIL.
set -u
REPO=$(cd "$(dirname "$0")/../.." && pwd)
W=${1:-$(mktemp -d /tmp/rl_smoke_XXXX)}
bash $REPO/scripts/rl/start_workers.sh $W ${GPU:-0} 50 || exit 1
/pscratch/sd/g/gautama/envs/alignn1/bin/python - "$W" <<'PY'
import json, sys, time, os
from pathlib import Path
from pymatgen.core import Lattice, Structure
W = Path(sys.argv[1])
s = Structure.from_spacegroup("Fm-3m", Lattice.cubic(5.64), ["Na", "Cl"], [[0, 0, 0], [0.5, 0.5, 0.5]])
cif = W / "nacl.cif"; s.to(filename=str(cif))
def ask(b, items):
    (W / b / ".req_000001.tmp").write_text(json.dumps(items)); os.replace(W / b / ".req_000001.tmp", W / b / "req_000001.json")
    for _ in range(1200):
        if (W / b / "resp_000001.json").exists(): return json.loads((W / b / "resp_000001.json").read_text())
        time.sleep(0.5)
    raise SystemExit(f"FAIL: {b} timed out")
st = ask("structure", [{"id": "nacl", "cif": str(cif), "out_dir": str(W)}])[0]
al = ask("alignn", [{"id": "nacl", "cif": st["relaxed_cif"], "want": ["bg", "eform"]}])[0]
mg = ask("megnet", [{"id": "nacl", "cif": st["relaxed_cif"]}])[0]
print(json.dumps({"structure": st, "alignn": al, "megnet": mg}, indent=1))
ok = st["valid"] and st["known"] and st["ehull"] < 0.05 and al["bg"] > 3 and abs(al["eform"] + 2.1) < 0.2 and mg["bg"] > 3
print("PASS" if ok else "FAIL")
PY
rc=$?
touch $W/*/stop
exit $rc
