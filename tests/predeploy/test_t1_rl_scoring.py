"""GRPO reward scoring: element scores, duplicates, the file-protocol client, and the
structure worker (validity, MP20 match, capped CHGNet relaxation, e_above_hull).

ALIGNN/MEGNet workers run in host environments outside the container; they are checked by
scripts/rl/score_worker_smoke.sh, not here.
"""

import json
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest
from pymatgen.core import Lattice, Structure

from tests.predeploy.conftest import REPO_ROOT
from zatom.rl.scoring import Scorer, WorkerTimeout, element_scores, mark_duplicates

WORKER = REPO_ROOT / "scripts" / "rl" / "score_worker.py"


def nacl():
    return Structure.from_spacegroup("Fm-3m", Lattice.cubic(5.64), ["Na", "Cl"], [[0, 0, 0], [0.5, 0.5, 0.5]])


def test_element_scores():
    assert element_scores({"Li", "Mn", "O"}, ["Li", "Mn", "O"], None)[:2] == (True, 1.0)
    exact, jac, req = element_scores({"Li", "O"}, ["Li", "Mn", "O"], ["O", "Mn"])
    assert exact is False and jac == pytest.approx(2 / 3) and req == pytest.approx(0.5)
    exact, jac, req = element_scores({"Na"}, None, None)
    assert np.isnan(jac) and np.isnan(req)


def test_mark_duplicates_flags_later_copies_only():
    a, b = nacl(), nacl()
    b.perturb(0.01)
    c = Structure(Lattice.cubic(3.0), ["Cu"], [[0, 0, 0]])
    flags = mark_duplicates([a, None, b, c])
    assert flags.tolist() == [False, False, True, False]


def _fake_worker(dirpath: Path, delay=0.0, stop_after=None):
    """Answer requests like a worker: echo ids with a field, keep the heartbeat fresh."""

    def run():
        n = 0
        while not (dirpath / "stop").exists():
            (dirpath / "alive").touch()
            for req in sorted(dirpath.glob("req_*.json")):
                items = json.loads(req.read_text())
                time.sleep(delay)
                out = [{"id": it["id"], "echo": it["id"] * 2} for it in items]
                tmp = dirpath / (req.name.replace("req_", "resp_") + ".tmp")
                tmp.write_text(json.dumps(out))
                tmp.rename(dirpath / req.name.replace("req_", "resp_"))
                req.unlink()
                n += 1
                if stop_after and n >= stop_after:
                    return
            time.sleep(0.05)

    th = threading.Thread(target=run, daemon=True)
    th.start()
    return th


def test_client_roundtrip_with_a_worker(tmp_path):
    d = tmp_path / "structure"
    d.mkdir()
    _fake_worker(d)
    sc = Scorer(tmp_path, backends=("structure",), timeout=20, heartbeat_timeout=5)
    out = sc.request("structure", [{"id": 1}, {"id": 2}])
    assert [r["echo"] for r in out] == [2, 4]
    out = sc.request("structure", [{"id": 5}])  # request numbers advance
    assert out[0]["echo"] == 10
    sc.close()
    assert (d / "stop").exists()


def test_client_fails_fast_when_worker_is_dead(tmp_path):
    d = tmp_path / "structure"
    d.mkdir()
    (d / "alive").touch()
    old = time.time() - 100
    import os

    os.utime(d / "alive", (old, old))
    sc = Scorer(tmp_path, backends=("structure",), timeout=60, heartbeat_timeout=2)
    t0 = time.time()
    with pytest.raises(WorkerTimeout):
        sc.request("structure", [{"id": 1}])
    assert time.time() - t0 < 15


@pytest.fixture(scope="module")
def structure_backend():
    sys.path.insert(0, str(WORKER.parent))
    import score_worker

    return score_worker.StructureBackend(device="cpu", max_steps=50)


def test_structure_backend_scores_nacl(structure_backend, tmp_path):
    cif = tmp_path / "nacl.cif"
    nacl().to(filename=str(cif))
    [r] = structure_backend.handle([{"id": "a", "cif": str(cif), "out_dir": str(tmp_path),
                                     "chemical_system": ["Na", "Cl"], "required_elements": ["Cl"]}])
    assert r["valid"] and r["error"] is None, r
    assert r["known"] is True  # NaCl rock salt is in MP20
    assert abs(r["ehull"]) < 0.06, r["ehull"]  # on the hull; a double MP2020 correction gives about -0.28
    assert r["chemsys_exact"] is True and r["required_frac"] == 1.0
    assert Path(r["relaxed_cif"]).exists()


def test_structure_backend_rejects_garbage_without_crashing(structure_backend, tmp_path):
    bad = Structure(Lattice.cubic(5.0), ["Na", "Na"], [[0, 0, 0], [0.01, 0, 0]])
    cif = tmp_path / "bad.cif"
    bad.to(filename=str(cif))
    (tmp_path / "junk.cif").write_text("not a cif")
    rs = structure_backend.handle([
        {"id": "bad", "cif": str(cif), "out_dir": str(tmp_path)},
        {"id": "junk", "cif": str(tmp_path / "junk.cif"), "out_dir": str(tmp_path)},
    ])
    assert [r["valid"] for r in rs] == [False, False]
    assert rs[1]["error"]


def test_mark_duplicates_survives_degenerate_lattices():
    flat = Structure(Lattice([[1e-9, 0, 0], [0, 1e-9, 0], [0, 0, 1e-9]]), ["Na", "Na"], [[0, 0, 0], [0.5, 0.5, 0.5]])
    flags = mark_duplicates([flat, flat.copy(), nacl()])
    assert flags.tolist()[2] is False and len(flags) == 3


class _SlowBackend:
    """Each item takes `per_item` s and reports progress; optionally hangs on item `hang_at`."""

    def __init__(self, per_item, hang_at=None):
        self.per_item, self.hang_at = per_item, hang_at

    def handle(self, items, progress=lambda: None):
        out = []
        for k, it in enumerate(items):
            if k == self.hang_at:
                time.sleep(3600)
            time.sleep(self.per_item)
            progress()
            out.append({"id": it["id"], "echo": it["id"] * 2})
        return out


def _serve_in_thread(backend, d, **kw):
    sys.path.insert(0, str(WORKER.parent))
    from score_worker import serve

    th = threading.Thread(target=serve, args=(backend, d), kwargs=kw, daemon=True)
    th.start()
    return th


def test_long_batch_with_progress_is_not_mistaken_for_a_dead_worker(tmp_path):
    d = tmp_path / "structure"
    _serve_in_thread(_SlowBackend(per_item=0.5), d, beat=0.2, stall=2.0)
    sc = Scorer(tmp_path, backends=("structure",), timeout=60, heartbeat_timeout=1.5)
    out = sc.request("structure", [{"id": i} for i in range(8)])  # 4 s total > heartbeat_timeout
    assert [r["echo"] for r in out] == [2 * i for i in range(8)]
    sc.close()


def test_hung_item_is_detected_by_the_client(tmp_path):
    d = tmp_path / "structure"
    _serve_in_thread(_SlowBackend(per_item=0.1, hang_at=1), d, beat=0.2, stall=1.0)
    sc = Scorer(tmp_path, backends=("structure",), timeout=60, heartbeat_timeout=1.5)
    t0 = time.time()
    with pytest.raises(WorkerTimeout):
        sc.request("structure", [{"id": i} for i in range(4)])
    assert time.time() - t0 < 15
    (d / "stop").touch()


def test_exploded_relaxation_is_invalid_not_a_hang(structure_backend, tmp_path, monkeypatch):
    """CHGNet with relax_cell can blow a cell up; the relaxed cell must pass sane_lattice
    before StructureMatcher/hull see it (they can hang or explode on degenerate cells)."""
    from types import SimpleNamespace

    exploded = Structure(Lattice.cubic(500.0), ["Na", "Cl"], [[0, 0, 0], [0.5, 0.5, 0.5]])
    fake = lambda s, **kw: {"final_structure": exploded, "trajectory": SimpleNamespace(energies=[-1.0, -2.0])}
    monkeypatch.setattr(structure_backend.optimizer, "relax", fake)
    cif = tmp_path / "nacl.cif"
    nacl().to(filename=str(cif))
    [r] = structure_backend.handle([{"id": "x", "cif": str(cif), "out_dir": str(tmp_path)}])
    assert r["valid"] is False and r["ehull"] is None and "relax" in (r["error"] or "")


def test_nonfinite_relaxed_energy_is_invalid(structure_backend, tmp_path, monkeypatch):
    from types import SimpleNamespace

    fake = lambda s, **kw: {"final_structure": s.copy(), "trajectory": SimpleNamespace(energies=[-1.0, float("nan")])}
    monkeypatch.setattr(structure_backend.optimizer, "relax", fake)
    cif = tmp_path / "nacl.cif"
    nacl().to(filename=str(cif))
    [r] = structure_backend.handle([{"id": "y", "cif": str(cif), "out_dir": str(tmp_path)}])
    assert r["valid"] is False and r["ehull"] is None
