"""Tests for Nominal and Clopper-Pearson operating-point calibration."""
import numpy as np

from src.confcascade.calibration import (
    clopper_pearson_upper,
    max_fp_clopper_pearson,
    select_cp_threshold,
    select_nominal_threshold,
)


def test_clopper_pearson_dev_cal_cap():
    assert max_fp_clopper_pearson(n_neg=118, alpha=0.20, delta=0.15) == 18
    assert clopper_pearson_upper(18, 118, delta=0.15) <= 0.20
    assert clopper_pearson_upper(19, 118, delta=0.15) > 0.20


def test_nominal_vs_cp_monotonicity():
    rng = np.random.default_rng(20260928)
    y = np.array([1] * 60 + [0] * 118, dtype=np.int8)
    scores = np.concatenate([rng.normal(1.2, 1.0, 60), rng.normal(-0.5, 1.0, 118)])
    nom = select_nominal_threshold(scores, y, alpha=0.20)
    cp = select_cp_threshold(scores, y, alpha=0.20, delta=0.15)
    assert nom["cal_FP"] <= 23
    assert cp["cal_FP"] <= 18
    assert cp["threshold"] >= nom["threshold"]


def test_cp_exact_upper_bound_18_of_118():
    ub18 = clopper_pearson_upper(18, 118, delta=0.15)
    ub19 = clopper_pearson_upper(19, 118, delta=0.15)
    assert abs(ub18 - 0.1944453437033214) < 1e-12
    assert ub18 <= 0.20 < ub19
    assert max_fp_clopper_pearson(118, alpha=0.20, delta=0.15) == 18
