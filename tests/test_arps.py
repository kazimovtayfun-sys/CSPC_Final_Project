from math import expm1, log

import numpy as np
import pandas as pd

from src.arps import ArpsFit, predict_eol, solve_arps
from src.arps_predictions import MODELS, _first_cycle_below, build_predictions


def test_hyperbolic_solution_matches_closed_form():
    q0, d0, b = 2.1, 0.012, 0.65
    start = 10
    cycles = np.array([10, 11, 20, 40, 75, 110, 160])
    elapsed = cycles - start
    expected = q0 / (1 + b * d0 * elapsed) ** (1 / b)

    actual = solve_arps(cycles, q0, d0, b, start_cycle=start)
    np.testing.assert_allclose(actual, expected, rtol=1e-8)

    crossing = predict_eol(ArpsFit(q0, d0, b, start))
    expected_crossing = start + (0.8 ** (-b) - 1) / (b * d0)
    np.testing.assert_allclose(crossing, expected_crossing, rtol=1e-8)


def test_integer_threshold_uses_next_cycle():
    b, start, threshold_cycle = 0.65, 1, 100
    d0 = expm1(-b * log(0.8)) / (b * (threshold_cycle - start))
    fit = ArpsFit(2.1, d0, b, start)

    assert _first_cycle_below(fit, predict_eol(fit)) == threshold_cycle + 1


def test_batch_uses_early_cutoffs_and_retains_no_crossing():
    cycles = pd.DataFrame({
        "battery_id": ["test"] * 7,
        "cycle": range(1, 8),
        "Capacity": [2.0, 2.0, 2.0, 2.0, 2.0, 1.5, 1.4],
        "c0": 2.0,
        "eol_cycle": 6,
    })

    forecasts = build_predictions(cycles, n_values=[5, 6, 8])

    assert forecasts["n_cycles"].tolist() == [5] * len(MODELS)
    assert forecasts["model"].tolist() == list(MODELS)
    assert forecasts["eol_cycle"].tolist() == [6] * len(MODELS)
    assert forecasts["predicted_eol"].isna().all()
