"""Fitting synthetic data must recover the known generating parameters."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.fit import (
    MODELS,
    eol_from_model,
    f_exponential,
    f_linear,
    fit_all,
    fit_cell,
    fit_double_exponential,
    fit_exponential,
    fit_linear,
    fit_sqrt,
    f_double_exponential,
    f_sqrt,
)

from src.signal import filter_cycles

X = np.arange(1, 61, dtype=float)


# Keep all your existing test functions here:
# - test_eol_from_model
# - test_f_linear
# - test_f_exponential
# - test_f_double_exponential
# - test_f_sqrt
# - test_fit_linear
# - test_fit_exponential
# - test_fit_double_exponential
# - test_fit_sqrt
# - test_fit_cell
# - test_fit_all_table


def test_hampel_filter_uses_only_the_fitted_prefix():
    cycle = np.arange(1, 26)

    cycles = pd.DataFrame({
        "battery_id": "A",
        "cycle": cycle,
        "soh": 1 - 0.002 * cycle,
        "eol_cycle": 100,
    })

    cycles.loc[19, "soh"] = 0.88

    changed = cycles.copy()
    changed.loc[changed["cycle"] > 20, "soh"] = 0.90

    full = filter_cycles(cycles)
    altered_full = filter_cycles(changed)

    assert full.loc[19, "soh_f"] != altered_full.loc[19, "soh_f"]

    expected = fit_all(cycles.iloc[:20], n_fit=20)

    pd.testing.assert_frame_equal(
        fit_all(full, n_fit=20),
        expected,
    )

    pd.testing.assert_frame_equal(
        fit_all(altered_full, n_fit=20),
        expected,
    )


def test_cli_writes_one_csv_with_complete_pre_eol_windows(tmp_path):
    cells = []

    for battery_id, n, eol in (
        ("A", 40, 100),
        ("B", 19, 100),
        ("C", 40, 20),
    ):
        cycle = np.arange(1, n + 1)

        cells.append(pd.DataFrame({
            "battery_id": battery_id,
            "cycle": cycle,
            "soh": np.exp(-0.002 * cycle),
            "eol_cycle": eol,
        }))

    input_path = tmp_path / "cycles.csv"
    output_path = tmp_path / "fit_predictions.csv"

    pd.concat(cells, ignore_index=True).to_csv(
        input_path,
        index=False,
    )

    subprocess.run(
        [
            sys.executable,
            "-m",
            "src.fit",
            "--n",
            "20",
            "--n",
            "30",
            "--input",
            str(input_path),
            "--output",
            str(output_path),
        ],
        cwd=Path(__file__).resolve().parents[1],
        check=True,
        capture_output=True,
        text=True,
    )

    forecasts = pd.read_csv(output_path)

    assert forecasts.columns[:5].tolist() == [
        "battery_id",
        "n_cycles",
        "model",
        "eol_cycle",
        "predicted_eol",
    ]

    assert list(
        forecasts.groupby(["battery_id", "n_cycles"]).size().items()
    ) == [
        (("A", 20), 4),
        (("A", 30), 4),
    ]

    assert set(forecasts["model"]) == set(MODELS)

    assert forecasts.groupby("n_cycles")["delta_aic"].min().eq(0).all()

@pytest.mark.parametrize(
    ("fit_model", "synthetic_soh", "expected"),
    [
        pytest.param(
            fit_linear,
            1.02 - 0.002 * X,
            [1.02, 0.002],
            id="linear",
        ),
        pytest.param(
            fit_exponential,
            1.02 * np.exp(-0.008 * X),
            [1.02, 0.008],
            id="exponential",
        ),
        pytest.param(
            fit_double_exponential,
            0.75 * np.exp(-0.005 * X) + 0.25 * np.exp(-0.08 * X),
            [0.75, 0.005, 0.25, 0.08],
            id="double_exponential",
        ),
        pytest.param(
            fit_sqrt,
            1.02 - 0.025 * np.sqrt(X),
            [1.02, 0.025],
            id="sqrt",
        ),
    ],
)
def test_recovers_known_parameters(fit_model, synthetic_soh, expected):
    estimated, _ = fit_model(X, synthetic_soh)
    np.testing.assert_allclose(estimated, expected, rtol=0.01, atol=1e-8)
