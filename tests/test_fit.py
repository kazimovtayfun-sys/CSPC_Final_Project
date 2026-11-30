"""Fitting synthetic data must recover the known generating parameters."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.fit import (MODELS, eol_from_model, f_exponential, f_linear, fit_all,  # noqa: E402
                     fit_cell, fit_double_exponential, fit_exponential,
                     fit_linear, fit_sqrt, f_double_exponential, f_sqrt)

X = np.arange(1, 61, dtype=float)


def test_linear_recovers_params():
    p, rss = fit_linear(X, 1.0 - 0.002 * X)
    assert p == pytest.approx([1.0, 0.002], rel=1e-9)
    assert rss < 1e-20


def test_sqrt_recovers_params():
    p, _ = fit_sqrt(X, 1.01 - 0.03 * np.sqrt(X))
    assert p == pytest.approx([1.01, 0.03], rel=1e-9)


def test_exponential_recovers_params():
    p, _ = fit_exponential(X, 1.02 * np.exp(-0.004 * X))
    assert p == pytest.approx([1.02, 0.004], rel=1e-4)


def test_double_exponential_recovers_params():
    # rates must be distinguishable within the window (a rate of 0.001 over
    # 60 cycles is not identifiable), hence 0.002 and 0.05
    true = [0.4, 0.002, 0.6, 0.05]
    y = f_double_exponential(X, true)
    p, _ = fit_double_exponential(X, y)
    assert p == pytest.approx(true, rel=1e-2)
    assert np.abs(f_double_exponential(X, p) - y).max() < 1e-5


def test_exponential_with_noise():
    rng = np.random.default_rng(1)
    y = 1.0 * np.exp(-0.004 * X) + 0.002 * rng.standard_normal(X.size)
    p, _ = fit_exponential(X, y)
    assert p[0] == pytest.approx(1.0, rel=0.02)
    assert p[1] == pytest.approx(0.004, rel=0.1)


@pytest.mark.parametrize("fit, curve, true, rel", [
    (fit_linear, f_linear, [1.0, 0.0019], 0.05),
    (fit_sqrt, f_sqrt, [1.01, 0.03], 0.05),
    (fit_exponential, f_exponential, [1.0, 0.004], 0.1),
    (fit_double_exponential, f_double_exponential, [0.4, 0.002, 0.6, 0.05], 0.15),
])
def test_all_models_recover_params_with_small_noise(fit, curve, true, rel):
    rng = np.random.default_rng(7)
    y = curve(X, true) + 0.0005 * rng.standard_normal(X.size)
    p, _ = fit(X, y)
    assert p == pytest.approx(true, rel=rel)


def test_aic_prefers_sqrt_on_sqrt_data():
    rng = np.random.default_rng(2)
    y = 1.0 - 0.03 * np.sqrt(X) + 0.001 * rng.standard_normal(X.size)
    rows = {r["model"]: r["aic"] for r in fit_cell(X, y, n_fit=60)}
    assert rows["sqrt"] < rows["linear"]
    assert rows["sqrt"] < rows["exponential"]


def test_aic_prefers_double_exponential_on_double_exponential_data():
    rng = np.random.default_rng(3)
    y = f_double_exponential(X, [0.4, 0.002, 0.6, 0.05]) + 0.0005 * rng.standard_normal(X.size)
    rows = {r["model"]: r["aic"] for r in fit_cell(X, y, n_fit=60)}
    assert min(rows, key=rows.get) == "double_exponential"


def test_extrapolates_exponential_to_80_percent():
    # 0.8 is reached at ln(1.25)/0.002 = 111.57 -> first cycle below is 112
    y = np.exp(-0.002 * X)
    rows = {r["model"]: r for r in fit_cell(X, y, n_fit=40)}
    assert rows["exponential"]["pred_eol_cycle"] == 112


def test_extrapolates_linear_to_80_percent():
    # 1 - 0.0019 x < 0.8  <=>  x > 105.26 -> 106
    y = 1.0 - 0.0019 * X
    rows = {r["model"]: r for r in fit_cell(X, y, n_fit=40)}
    assert rows["linear"]["pred_eol_cycle"] == 106


def test_eol_is_nan_if_never_reached():
    assert np.isnan(eol_from_model(f_linear, [1.0, 0.0]))
    assert np.isnan(eol_from_model(f_exponential, [1.0, 1e-9]))


def test_only_first_n_cycles_are_used():
    y = np.exp(-0.002 * X)
    y_bad = y.copy()
    y_bad[40:] = 5.0                       # garbage after the fit window
    a = pd.DataFrame(fit_cell(X, y, n_fit=40))
    b = pd.DataFrame(fit_cell(X, y_bad, n_fit=40))
    pd.testing.assert_frame_equal(a, b)


def test_too_few_points_gives_nan_not_crash():
    rows = {r["model"]: r for r in fit_cell(X[:4], 1 - 0.01 * X[:4], n_fit=4)}
    assert np.isnan(rows["double_exponential"]["aic"])
    assert np.isfinite(rows["linear"]["aic"])


def test_fit_all_table():
    frames = []
    for bid, r in (("A", 0.002), ("B", 0.004)):
        frames.append(pd.DataFrame({"battery_id": bid, "cycle": X, "soh_f": np.exp(-r * X),
                                    "eol_cycle": np.log(1 / 0.8) / r}))
    res = fit_all(pd.concat(frames), n_fit=40)
    assert len(res) == 2 * len(MODELS)
    assert res.groupby("battery_id")["best_by_aic"].sum().tolist() == [1, 1]
    assert (res.groupby("battery_id")["delta_aic"].min() == 0).all()
    e = res[(res.model == "exponential")].set_index("battery_id")
    assert e.loc["A", "pred_eol_cycle"] == 112
    assert e.loc["B", "pred_eol_cycle"] == 56
    assert e.loc["A", "eol_error"] == pytest.approx(112 - 111.57, abs=0.01)