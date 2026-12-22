"""Persistent GRPO reward worker (one backend per process; protocol in zatom/rl/scoring.py).

Backends:
  structure  (zatom image)  validity, MP20 match, capped CHGNet relaxation, e_above_hull (no MP2020
                            correction, as in the eval),
                            element-set condition scores. Same checks as the eval pipeline
                            (sun_filter.py, mlff_relax.py, compute_ehull.py).
  alignn     (alignn1 env)  ALIGNN band gap (`bg`) and formation energy (`eform`) on the
                            relaxed structure, only where an item asks for them.
  megnet     (matgl1 env)   MEGNet band gap (`bg`) on the relaxed structure.

Usage: <python> score_worker.py --backend structure --dir <workdir>/structure [--device cuda]
Any per-item failure is reported in the result (`error`), never raised.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
import warnings
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "eval_bandgap"))
sys.path.insert(0, str(REPO))

PPD = "/pscratch/sd/g/gautama/zatom_eval/mp_hull/2023-02-07-ppd-mp.pkl.gz"
MP20 = REPO / "data" / "mp_20" / "processed" / "mp20.pt"


class StructureBackend:
    def __init__(self, device="cuda", max_steps=150, fmax=0.1, ppd=PPD, reference=MP20):
        import numpy as np
        import torch
        from chgnet.model import CHGNet, StructOptimizer
        from pymatgen.analysis.structure_matcher import StructureMatcher

        from compute_ehull import load_ppd

        self.np = np
        self.max_steps, self.fmax = max_steps, fmax
        self.optimizer = StructOptimizer(model=CHGNet.load(), use_device=device)
        self.matcher = StructureMatcher(stol=0.5, angle_tol=10, ltol=0.3)
        self.ppd = load_ppd(ppd)
        self._index_reference(torch, reference)
        warnings.filterwarnings("ignore", module="ase")

    def _index_reference(self, torch, path):
        """formula -> MP20 row indices (structures are built lazily, then cached)."""
        from collections import defaultdict

        from pymatgen.core import Composition

        loaded = torch.load(path, map_location="cpu", weights_only=False)  # nosec
        data, slices = loaded[0], loaded[1]
        get = (lambda k: data[k]) if isinstance(data, dict) else (lambda k: getattr(data, k))
        self._ref = (get("atom_types"), get("frac_coords"), get("lengths"), get("angles"), slices)
        self._by_formula = defaultdict(list)
        at, sl = self._ref[0], slices["atom_types"]
        for i in range(len(slices["lengths"]) - 1):
            z = at[sl[i]: sl[i + 1]].tolist()
            comp = Composition({e: z.count(e) for e in set(z)})
            self._by_formula[comp.reduced_formula].append(i)
        self._cache = {}

    def _reference(self, formula):
        from pymatgen.core import Lattice, Structure

        if formula not in self._cache:
            at, fc, lengths, angles, slices = self._ref
            out = []
            for i in self._by_formula.get(formula, []):
                a0, a1 = slices["atom_types"][i], slices["atom_types"][i + 1]
                f0, f1 = slices["frac_coords"][i], slices["frac_coords"][i + 1]
                try:
                    out.append(Structure(
                        Lattice.from_parameters(*lengths[i].flatten().tolist(), *angles[i].flatten().tolist()),
                        at[a0:a1].tolist(), fc[f0:f1].numpy(), coords_are_cartesian=False,
                    ))
                except Exception:  # noqa: BLE001
                    continue
            self._cache[formula] = out
        return self._cache[formula]

    def _one(self, item):
        from pymatgen.core import Structure
        from pymatgen.entries.computed_entries import ComputedStructureEntry

        from compute_ehull import mp_run_parameters
        from sun_filter import smact_validity, structural_validity
        from zatom.rl.scoring import element_scores

        r = {"id": item["id"], "valid": False, "comp_valid": False, "struct_valid": False,
             "known": False, "ehull": None, "e_relax": None, "rms_dist": None, "n_steps": None,
             "relaxed_cif": None, "chemsys_exact": False, "chemsys_jaccard": None,
             "required_frac": None, "error": None}
        s = Structure.from_file(item["cif"])
        els = {e.symbol for e in s.composition.elements}
        exact, jac, req = element_scores(els, item.get("chemical_system"), item.get("required_elements"))
        r.update(chemsys_exact=bool(exact), chemsys_jaccard=None if jac != jac else jac,
                 required_frac=None if req != req else req)
        from zatom.rl.scoring import sane_lattice

        r["comp_valid"] = bool(smact_validity(s.composition))
        # sane_lattice first: matching/relaxing a degenerate cell can hang pymatgen
        r["struct_valid"] = bool(sane_lattice(s) and structural_validity(s))
        if not (r["comp_valid"] and r["struct_valid"]):
            return r
        formula = s.composition.reduced_formula
        # Full reduction (unlike the eval's skip_structure_reduction=True): a supercell of a
        # known material must still count as known, or RL could dodge the novelty penalty
        r["known"] = any(self.matcher.fit(s, ref) for ref in self._reference(formula))
        res = self.optimizer.relax(s, fmax=self.fmax, steps=self.max_steps, relax_cell=True, verbose=False)
        relaxed, traj = res["final_structure"], res["trajectory"]
        r["e_relax"] = float(traj.energies[-1])
        r["n_steps"] = len(traj.energies) - 1
        # The relaxed cell gets the same guard as the input: relax_cell can blow a cell up or
        # collapse it, and StructureMatcher/hull code can hang on the result
        if not (self.np.isfinite(r["e_relax"]) and sane_lattice(relaxed)):
            r["e_relax"] = None if not self.np.isfinite(r["e_relax"]) else r["e_relax"]
            r["error"] = "relaxation diverged (non-finite energy or degenerate relaxed cell)"
            return r
        rms = self.matcher.get_rms_dist(s, relaxed)
        r["rms_dist"] = float(rms[0]) if rms is not None else None
        out = Path(item["out_dir"]) / f"{item['id']}_relaxed.cif"
        relaxed.to(filename=str(out))
        r["relaxed_cif"] = str(out)
        # No MP2020 correction: CHGNet already predicts MP2020-compatible energies, so correcting
        # again double-counts anion corrections (NaCl -0.28, MgO -0.33 eV/atom below the hull).
        # Same as the eval pipeline (compute_ehull.py without --mp2020).
        entry = ComputedStructureEntry(relaxed, energy=r["e_relax"], parameters=mp_run_parameters(relaxed))
        r["ehull"] = float(self.ppd.get_e_above_hull(entry, allow_negative=True, on_error="raise"))
        r["valid"] = bool(self.np.isfinite(r["ehull"]))
        return r

    def handle(self, items, progress=lambda: None):
        out = []
        for it in items:
            progress()
            try:
                out.append(self._one(it))
            except Exception as e:  # noqa: BLE001 - report, keep serving
                out.append({"id": it["id"], "valid": False, "error": f"{type(e).__name__}: {e}"})
        return out


class AlignnBackend:
    def __init__(self, **_):
        os.chdir("/pscratch/sd/g/gautama/models")  # ALIGNN's figshare model cache
        from predict_bandgap import make_alignn_predictor
        from score_conditions import make_alignn_formation_energy

        self.bg, self.eform = make_alignn_predictor(), make_alignn_formation_energy()

    def handle(self, items, progress=lambda: None):
        from pymatgen.core import Structure

        out = []
        for it in items:
            progress()
            r = {"id": it["id"], "bg": None, "eform": None, "error": None}
            try:
                s = Structure.from_file(it["cif"])
                if "bg" in it.get("want", ["bg"]):
                    r["bg"] = self.bg(s)
                if "eform" in it.get("want", []):
                    r["eform"] = self.eform(s)
            except Exception as e:  # noqa: BLE001
                r["error"] = f"{type(e).__name__}: {e}"
            out.append(r)
        return out


class MegnetBackend:
    def __init__(self, **_):
        os.environ.setdefault("MEGNET_BANDGAP_MODEL", "/pscratch/sd/g/gautama/models/MEGNet-MP-2019.4.1-BandGap-mfi")
        from predict_bandgap import make_matgl_predictor

        self.bg = make_matgl_predictor()

    def handle(self, items, progress=lambda: None):
        from pymatgen.core import Structure

        out = []
        for it in items:
            progress()
            r = {"id": it["id"], "bg": None, "error": None}
            try:
                r["bg"] = self.bg(Structure.from_file(it["cif"]))
            except Exception as e:  # noqa: BLE001
                r["error"] = f"{type(e).__name__}: {e}"
            out.append(r)
        return out


BACKENDS = {"structure": StructureBackend, "alignn": AlignnBackend, "megnet": MegnetBackend}


def serve(backend, d: Path, poll=0.2, beat=10.0, stall=240.0):
    """Answer requests in <d> until <d>/stop exists.

    Heartbeat: a thread touches <d>/alive every `beat` s while the worker is idle or has
    finished an item within the last `stall` s (backends call `progress()` per item). A dead
    process or one item stuck for longer than `stall` lets the heartbeat go stale, which the
    client (zatom.rl.scoring.Scorer) reports; a long batch that keeps making progress does not.
    """
    import threading

    d.mkdir(parents=True, exist_ok=True)
    last = [time.time()]
    stopped = threading.Event()

    def progress():
        last[0] = time.time()

    def heartbeat():
        while not stopped.is_set():
            if time.time() - last[0] < stall:
                (d / "alive").touch()
            stopped.wait(beat)

    (d / "alive").touch()
    threading.Thread(target=heartbeat, daemon=True).start()
    try:
        while not (d / "stop").exists():
            progress()  # idle counts as progress
            for req in sorted(d.glob("req_*.json")):
                try:
                    items = json.loads(req.read_text())
                    out = backend.handle(items, progress=progress)
                except Exception:  # noqa: BLE001 - a malformed request must not kill the worker
                    traceback.print_exc()
                    out = []
                tmp = d / (".resp_" + req.name[4:] + ".tmp")
                tmp.write_text(json.dumps(out, default=str))
                os.replace(tmp, d / ("resp_" + req.name[4:]))
                req.unlink()
                progress()
            time.sleep(poll)
    finally:
        stopped.set()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--backend", choices=list(BACKENDS), required=True)
    p.add_argument("--dir", required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--max-steps", type=int, default=150)
    a = p.parse_args()
    kwargs = {"device": a.device, "max_steps": a.max_steps} if a.backend == "structure" else {}
    backend = BACKENDS[a.backend](**kwargs)
    print(f"{a.backend} worker ready in {a.dir}", flush=True)
    serve(backend, Path(a.dir))


if __name__ == "__main__":
    main()
