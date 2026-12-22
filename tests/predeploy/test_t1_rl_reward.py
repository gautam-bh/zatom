"""GRPO reward (zatom/rl/reward.py): values pinned by the design spec."""

import numpy as np
import pytest

from zatom.rl.reward import combine, condition_score, gauss, stability_score

NAN = np.nan


def test_stability_curve_matches_spec():
    e = np.array([-0.1, 0.0, 0.05, 0.1, 0.15, 0.3])
    np.testing.assert_allclose(stability_score(e), [1.0, 1.0, 0.87, 0.52, 0.17, 0.02], atol=0.01)


def test_stability_is_monotone_and_never_zero():
    e = np.linspace(-0.2, 2.0, 200)
    s = stability_score(e)
    assert (np.diff(s) <= 1e-12).all()
    assert s.min() >= 0.02 - 1e-12


def test_relaxation_displacement_factor():
    e = np.zeros(4)
    s = stability_score(e, rms_dist=np.array([0.0, 0.2, 0.5, 5.0]))
    np.testing.assert_allclose(s, [1.0, np.exp(-0.4), 0.5, 0.5], atol=1e-6)


def test_nan_rms_means_no_displacement_penalty():
    np.testing.assert_allclose(stability_score(np.zeros(1), rms_dist=np.array([NAN])), [1.0])


def _pred(n=1, **kw):
    base = dict(
        ehull=np.zeros(n), bg_alignn=np.full(n, NAN), bg_megnet=np.full(n, NAN),
        eform_alignn=np.full(n, NAN), chemsys_exact=np.zeros(n, bool),
        chemsys_jaccard=np.full(n, NAN), required_frac=np.full(n, NAN),
    )
    base.update({k: np.asarray(v) for k, v in kw.items()})
    return base


def _cond(n=1, **kw):
    base = {k: np.full(n, NAN) for k in
            ("band_gap", "e_above_hull", "formation_energy_per_atom", "chemical_system", "required_elements")}
    base.update({k: np.asarray(v, dtype=float) for k, v in kw.items()})
    return base


def test_no_conditions_gives_one():
    np.testing.assert_allclose(condition_score(_pred(), _cond()), [1.0])


def test_band_gap_uses_the_worse_predictor():
    p = _pred(bg_alignn=[2.0], bg_megnet=[2.5])
    np.testing.assert_allclose(condition_score(p, _cond(band_gap=[2.0])), gauss(2.5, 2.0, 0.5))
    assert gauss(2.5, 2.0, 0.5) == pytest.approx(np.exp(-0.5))


def test_formation_energy_gaussian():
    p = _pred(eform_alignn=[-1.8])
    np.testing.assert_allclose(condition_score(p, _cond(formation_energy_per_atom=[-2.0])),
                               np.exp(-0.5), atol=1e-9)


def test_chemical_system_exact_or_half_jaccard():
    # "requested" = cond value not NaN (any number; the element set itself lives in the scorer)
    p = _pred(n=2, chemsys_exact=[True, False], chemsys_jaccard=[1.0, 0.5])
    np.testing.assert_allclose(condition_score(p, _cond(n=2, chemical_system=[1, 1])), [1.0, 0.25])


def test_required_elements_fraction():
    p = _pred(required_frac=[0.5])
    np.testing.assert_allclose(condition_score(p, _cond(required_elements=[1])), [0.5])


def test_ehull_target_zero_is_left_to_stability_but_positive_target_scored():
    p = _pred(n=2, ehull=[0.05, 0.05])
    c = condition_score(p, _cond(n=2, e_above_hull=[0.0, 0.05]))
    np.testing.assert_allclose(c, [1.0, 1.0])
    c2 = condition_score(_pred(ehull=[0.10]), _cond(e_above_hull=[0.05]))
    np.testing.assert_allclose(c2, [np.exp(-0.5)], atol=1e-9)


def test_combine_floor_novelty_and_validity():
    valid = np.array([False, True, True, True])
    S = np.array([1.0, 1.0, 1.0, 0.02])
    C = np.array([1.0, 0.0, 1.0, 1.0])
    known = np.array([False, False, True, False])
    np.testing.assert_allclose(combine(valid, S, C, known), [0.0, 0.25, 0.65, 0.02])


def test_combine_never_nan_for_invalid_rows():
    r = combine(np.array([False]), np.array([NAN]), np.array([NAN]), np.array([False]))
    assert r.tolist() == [0.0]
