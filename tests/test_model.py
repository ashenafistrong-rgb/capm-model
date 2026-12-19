import numpy as np
import pandas as pd

from capm.data import synthetic_dataset
from capm.model import estimate_capm, ols, rolling_beta


def test_recovers_known_betas():
    true = {"A": 0.5, "B": 1.0, "C": 1.7}
    df = synthetic_dataset(true, months=600, seed=1)
    for t, b in true.items():
        r = estimate_capm(df, t)
        assert abs(r.beta - b) < 0.1
        assert r.beta_ci_low < b < r.beta_ci_high


def test_ols_matches_numpy_polyfit():
    rng = np.random.default_rng(0)
    x = rng.normal(size=200)
    y = 0.3 + 1.4 * x + rng.normal(scale=0.5, size=200)
    slope, intercept = np.polyfit(x, y, 1)
    fit = ols(y, x)
    assert np.allclose(fit["coef"], [intercept, slope])


def test_market_has_beta_one():
    df = synthetic_dataset({"X": 1.0}, months=60)
    df["MKT"] = df["market"]
    r = estimate_capm(df, "MKT")
    assert abs(r.beta - 1) < 1e-9 and abs(r.alpha_annual) < 1e-9 and r.r_squared > 0.999


def test_expected_return_formula():
    df = synthetic_dataset({"X": 1.2}, months=60)
    r = estimate_capm(df, "X", market_premium=0.06)
    assert np.isclose(r.capm_expected_return, r.rf_annual + r.beta * 0.06)


def test_rolling_beta_length():
    df = synthetic_dataset({"X": 1.2}, months=60)
    assert len(rolling_beta(df, "X", 24)) == 60 - 23
