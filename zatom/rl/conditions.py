"""Condition sets for GRPO rollouts, drawn from real MP20 structures.

Each set takes one MP20 row and keeps a random subset of its five properties, so combined
conditions are physically consistent. About `p_empty` of sets request nothing
(unconditional). Guidance per set: a shared scale, or for multi-property sets sometimes
per-property scales (spec: docs/superpowers/specs/2026-12-22-grpo-stability-design.md).
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
from typing import Dict, List, Sequence

import numpy as np
import pandas as pd
import torch

SCALAR_PROPERTIES = ("band_gap", "e_above_hull", "formation_energy_per_atom")
ELEMENT_SET_PROPERTIES = ("chemical_system", "required_elements")
PROPERTIES = SCALAR_PROPERTIES + ELEMENT_SET_PROPERTIES


@dataclass
class ConditionSet:
    values: Dict[str, float | List[str]] = field(default_factory=dict)  # requested only
    guidance: float | Dict[str, float] = 1.0
    row: int = -1  # source row in the labels table


def load_mp20_labels(csv_path: str = "data/mp_20/raw/all.csv") -> pd.DataFrame:
    df = pd.read_csv(csv_path, usecols=list(SCALAR_PROPERTIES) + ["elements"])
    df["elements"] = df["elements"].apply(ast.literal_eval)
    return df.reset_index(drop=True)


def sample_condition_sets(
    labels: pd.DataFrame,
    P: int,
    rng: np.random.Generator,
    p_empty: float = 0.2,
    scales: Sequence[float] = (1, 2, 3, 5),
    p_per_property: float = 0.25,
) -> List[ConditionSet]:
    sets = []
    for _ in range(P):
        row = int(rng.integers(len(labels)))
        r = labels.iloc[row]
        values: Dict[str, float | List[str]] = {}
        if rng.random() >= p_empty:
            k = int(rng.integers(1, len(PROPERTIES) + 1))
            for name in rng.choice(PROPERTIES, size=k, replace=False):
                if name in SCALAR_PROPERTIES:
                    values[name] = float(r[name])
                elif name == "chemical_system":
                    values[name] = list(r["elements"])
                else:  # required_elements: a random non-empty subset of the row's elements
                    els = list(r["elements"])
                    n = int(rng.integers(1, len(els) + 1))
                    values[name] = [str(e) for e in rng.choice(els, size=n, replace=False)]
        if len(values) >= 2 and rng.random() < p_per_property:
            guidance: float | Dict[str, float] = {n: float(rng.choice(scales)) for n in values}
        else:
            guidance = float(rng.choice(scales))
        sets.append(ConditionSet(values=values, guidance=guidance, row=row))
    return sets


def to_condition_tensors(
    sets: List[ConditionSet],
    G: int,
    property_names: Sequence[str],
    num_elements: int,
    device="cpu",
) -> Dict[str, torch.Tensor]:
    """Each set repeated G times, in the layout `TFT.sample(conditions=...)` takes:
    (B,) scalars with NaN = unset; (B, num_elements) multi-hot by atomic number, zeros = unset."""
    from pymatgen.core.periodic_table import Element

    B = len(sets) * G
    out: Dict[str, torch.Tensor] = {}
    for name in property_names:
        if name in ELEMENT_SET_PROPERTIES:
            t = torch.zeros(B, num_elements)
            for i, s in enumerate(sets):
                if name in s.values:
                    for sym in s.values[name]:
                        t[i * G : (i + 1) * G, Element(sym).Z] = 1.0
        else:
            t = torch.full((B,), float("nan"))
            for i, s in enumerate(sets):
                if name in s.values:
                    t[i * G : (i + 1) * G] = float(s.values[name])
        out[name] = t.to(device)
    return out
