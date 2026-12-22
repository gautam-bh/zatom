"""Trainer side of GRPO reward scoring.

Scoring workers (scripts/rl/score_worker.py) run as persistent processes *outside* the
training container: ALIGNN and MEGNet live in host Python environments the container cannot
run. The trainer talks to them through a directory per backend:

    <workdir>/<backend>/req_<n>.json    list of items, written atomically by the client
    <workdir>/<backend>/resp_<n>.json   list of results (same ids), written atomically by the worker
    <workdir>/<backend>/alive           touched by the worker every loop (heartbeat)
    <workdir>/<backend>/stop            ask the worker to exit
"""

from __future__ import annotations

import json
import os
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

import numpy as np


class WorkerTimeout(RuntimeError):
    pass


def element_scores(elements: set, chemical_system: Sequence[str] | None, required: Sequence[str] | None):
    """(chemsys_exact, chemsys_jaccard, required_frac); NaN / False where not requested."""
    exact, jac, req = False, float("nan"), float("nan")
    if chemical_system:
        cs = set(chemical_system)
        exact = set(elements) == cs
        jac = len(set(elements) & cs) / len(set(elements) | cs)
    if required:
        req = len(set(required) & set(elements)) / len(set(required))
    return exact, jac, req


def sane_lattice(s) -> bool:
    """Lattice pymatgen can reduce without hanging: lengths 0.5-100 A, angles 10-170 deg,
    at least 1 A^3 per atom. StructureMatcher/Niggli reduction can loop forever otherwise."""
    try:
        lat = s.lattice
        ok = all(0.5 <= x <= 100 for x in lat.abc) and all(10 <= x <= 170 for x in lat.angles)
        return bool(ok and np.isfinite(lat.volume) and lat.volume / len(s) >= 1.0)
    except Exception:  # noqa: BLE001
        return False


def mark_duplicates(structures: List) -> np.ndarray:
    """True for every structure that matches an earlier one (StructureMatcher, by formula).
    None entries (undecodable) and insane lattices are never duplicates (and never compared)."""
    from pymatgen.analysis.structure_matcher import StructureMatcher

    matcher = StructureMatcher(stol=0.5, angle_tol=10, ltol=0.3)
    flags = np.zeros(len(structures), dtype=bool)
    seen: Dict[str, list] = defaultdict(list)
    for i, s in enumerate(structures):
        if s is None or not sane_lattice(s):
            continue
        f = s.composition.reduced_formula
        if any(matcher.fit(s, prev) for prev in seen[f]):
            flags[i] = True
        else:
            seen[f].append(s)
    return flags


class Scorer:
    def __init__(
        self,
        workdir,
        backends: Iterable[str] = ("structure", "alignn", "megnet"),
        timeout: float = 3600.0,
        heartbeat_timeout: float = 300.0,
        poll: float = 0.2,
    ):
        self.workdir = Path(workdir)
        self.backends = tuple(backends)
        self.timeout = timeout
        self.heartbeat_timeout = heartbeat_timeout
        self.poll = poll
        self._n = {b: 0 for b in self.backends}
        for b in self.backends:
            (self.workdir / b).mkdir(parents=True, exist_ok=True)

    def _alive(self, backend: str) -> bool:
        hb = self.workdir / backend / "alive"
        return hb.exists() and time.time() - hb.stat().st_mtime < self.heartbeat_timeout

    def request(self, backend: str, items: List[dict]) -> List[dict]:
        """Send items to a backend worker and wait for its results (same order)."""
        if not items:
            return []
        d = self.workdir / backend
        n = self._n[backend] = self._n[backend] + 1
        req, resp = d / f"req_{n:06d}.json", d / f"resp_{n:06d}.json"
        tmp = d / f".req_{n:06d}.tmp"
        tmp.write_text(json.dumps(items, default=str))
        os.replace(tmp, req)
        t0 = time.time()
        while not resp.exists():
            waited = time.time() - t0
            if waited > self.timeout:
                raise WorkerTimeout(f"{backend}: no response to {req.name} after {waited:.0f}s")
            if waited > 1.0 and not self._alive(backend):
                raise WorkerTimeout(f"{backend}: worker heartbeat stale (>{self.heartbeat_timeout}s)")
            time.sleep(self.poll)
        out = json.loads(resp.read_text())
        resp.unlink()
        by_id = {json.dumps(r["id"]): r for r in out}
        return [by_id[json.dumps(it["id"])] for it in items]

    def close(self):
        for b in self.backends:
            (self.workdir / b / "stop").touch()
