"""GRPO reward: stability first, requested conditions second, mild novelty penalty.

    R = valid * S(e_above_hull) * (floor + (1 - floor) * C) * N

numpy only, so the scoring side can import it without torch. Arrays are per structure.
Values are pinned by docs/superpowers/specs/2026-12-22-grpo-stability-design.md.
"""

from __future__ import annotations

import numpy as np

STABILITY_MID = 0.10  # eV/atom: the metastable line, where S = ~0.5
STABILITY_WIDTH = 0.03
STABILITY_FLOOR = 0.02  # unstable structures earn little, never zero
RMS_SCALE = 0.5  # Å: relaxation displacement scale
RMS_FLOOR = 0.5


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def stability_score(ehull: np.ndarray, rms_dist: np.ndarray | None = None) -> np.ndarray:
    """~1 on the hull, 0.87 at 0.05, 0.52 at 0.1, 0.17 at 0.15, 0.02 floor beyond ~0.25.

    Capped at e <= 0 (below-hull energies are often MLFF errors). Optional factor
    max(0.5, exp(-rms/0.5)) for structures that relaxation moved a lot; NaN rms = no penalty.
    """
    e = np.clip(np.asarray(ehull, dtype=float), 0.0, None)
    s = _sigmoid((STABILITY_MID - e) / STABILITY_WIDTH) / _sigmoid(STABILITY_MID / STABILITY_WIDTH)
    s = np.clip(s, STABILITY_FLOOR, 1.0)
    if rms_dist is not None:
        rms = np.nan_to_num(np.asarray(rms_dist, dtype=float), nan=0.0)
        s = s * np.maximum(RMS_FLOOR, np.exp(-rms / RMS_SCALE))
    return s


def gauss(pred, target, sigma) -> np.ndarray:
    return np.exp(-0.5 * ((np.asarray(pred, dtype=float) - target) / sigma) ** 2)


def _requested(values) -> np.ndarray:
    return ~np.isnan(np.asarray(values, dtype=float))


def condition_score(pred: dict, cond: dict) -> np.ndarray:
    """Product over requested conditions of scores in [0, 1]; nothing requested -> 1.

    `cond[name]` is NaN where `name` is not requested. For chemical_system and
    required_elements any number marks "requested" (the scorer has the element sets and
    reports `chemsys_exact`, `chemsys_jaccard`, `required_frac`).
    """
    n = len(pred["ehull"])
    c = np.ones(n)

    def apply(name, score):
        nonlocal c
        req = _requested(cond.get(name, np.full(n, np.nan)))
        c = np.where(req, c * np.nan_to_num(score, nan=0.0), c)

    bg = cond.get("band_gap", np.full(n, np.nan))
    apply("band_gap", np.minimum(gauss(pred["bg_alignn"], bg, 0.5), gauss(pred["bg_megnet"], bg, 0.5)))
    ef = cond.get("formation_energy_per_atom", np.full(n, np.nan))
    apply("formation_energy_per_atom", gauss(pred["eform_alignn"], ef, 0.2))
    apply(
        "chemical_system",
        np.where(pred["chemsys_exact"], 1.0, 0.5 * np.asarray(pred["chemsys_jaccard"], dtype=float)),
    )
    apply("required_elements", pred["required_frac"])
    # e_above_hull: target 0 is the stability term itself; targets above 0 are scored here
    eh = np.asarray(cond.get("e_above_hull", np.full(n, np.nan)), dtype=float)
    positive = np.where(_requested(eh), eh, 0.0) > 0
    c = np.where(positive, c * np.nan_to_num(gauss(pred["ehull"], eh, 0.05), nan=0.0), c)
    return c


def combine(valid, S, C, known_or_dup, floor: float = 0.25, novelty_factor: float = 0.65) -> np.ndarray:
    """R = valid * S * (floor + (1 - floor) * C) * (novelty_factor if known/duplicate else 1)."""
    valid = np.asarray(valid, dtype=bool)
    r = np.asarray(S, dtype=float) * (floor + (1.0 - floor) * np.asarray(C, dtype=float))
    r = r * np.where(np.asarray(known_or_dup, dtype=bool), novelty_factor, 1.0)
    return np.where(valid, np.nan_to_num(r, nan=0.0), 0.0)
