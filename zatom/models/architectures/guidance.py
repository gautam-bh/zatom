"""Classifier-free guidance over several independent conditioning properties.

Sampling runs the model on K "copies" of the batch at once, each with a different subset of the
set properties kept (the rest nulled), and combines the K predictions linearly. Weights sum to 1.

- Shared strength `s` (a float): copies [S, ∅], v = v_∅ + s (v_S - v_∅). ∅ also nulls the
  dataset token and spacegroup, exactly as the original band gap guidance did.
- Per-property strengths {name: s_i}: copies [S, S∖i for i in S],
  v = v_S + Σ_i (s_i - 1)(v_S - v_{S∖i}). `S∖i` nulls only property i and keeps the dataset
  token, except when S = {i}, where S∖i is ∅; with one property this equals the shared form.
  Costs 1 + |S| copies against 2 for the shared form.
"""

from dataclasses import dataclass
from typing import Dict, List


@dataclass
class GuidancePlan:
    """The conditioning copies to run and how to combine their predictions.

    Attributes:
        copies: Per copy, {property name: kept?} over the set properties.
        null_dataset: Per copy, whether the dataset token (and spacegroup) is nulled.
        weights: Per copy, the weight of its prediction; they sum to 1.
    """

    copies: List[Dict[str, bool]]
    null_dataset: List[bool]
    weights: List[float]


def make_plan(set_props: List[str], cfg_scale: float | Dict[str, float]) -> GuidancePlan:
    """Build the guidance plan for the properties set at sampling.

    Args:
        set_props: Names of the properties given a value (may be empty).
        cfg_scale: A shared strength, or one strength per set property.

    Returns:
        The plan. With no property set, shared guidance still compares against ∅ (dataset token
        nulled), as unconditional sampling with guidance always has.

    Raises:
        ValueError: If a per-property dict names a property that is not set, or misses one.
    """
    keep_all = {name: True for name in set_props}
    null_all = {name: False for name in set_props}
    if not isinstance(cfg_scale, dict):
        s = float(cfg_scale)
        return GuidancePlan([keep_all, null_all], [False, True], [s, 1.0 - s])

    unknown = sorted(set(cfg_scale) - set(set_props))
    if unknown:
        raise ValueError(f"Guidance given for properties that are not set: {unknown}")
    missing = sorted(set(set_props) - set(cfg_scale))
    if missing:
        raise ValueError(f"No guidance strength for set properties: {missing}")
    if not set_props:
        raise ValueError("Per-property guidance needs at least one set property.")

    copies, null_dataset, weights = [keep_all], [False], [1.0]
    for name in set_props:
        s_i = float(cfg_scale[name])
        copies.append({other: other != name for other in set_props})
        null_dataset.append(len(set_props) == 1)
        weights[0] += s_i - 1.0
        weights.append(-(s_i - 1.0))
    return GuidancePlan(copies, null_dataset, weights)
