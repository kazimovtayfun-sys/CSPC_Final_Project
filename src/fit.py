import argparse
import itertools
from pathlib import Path

import numpy as np
import pandas as pd

from src.features import N_VALUES
from src.load import EOL_SOH, load_cycles
from src.signal import filter_cycles

N_FIT = 30
HORIZON = 5000


# Keep your existing fitting functions here:
# - f_linear
# - f_exponential
# - f_double_exponential
# - f_sqrt
# - fit_linear
# - fit_exponential
# - fit_double_exponential
# - fit_sqrt
# - fit_cell
# - eol_from_model
# - MODELS


def fit_all(cycles, n_fit=N_FIT, col="soh_f"):
    """Fit each cell with a complete window before its observed EOL, if known.

    When raw SOH is available, derive filtered SOH from the prefix alone.
    Callers supplying only prefiltered values must filter within that prefix.
    """
    if n_fit < 1:
        raise ValueError("The cutoff must be a positive number of cycles")

    out = []

    for bid, d in cycles.sort_values(
        ["battery_id", "cycle"]
    ).groupby("battery_id"):

        if len(d) < n_fit:
            continue

        window = d.iloc[:n_fit]
        true_eol = d["eol_cycle"].iat[0]

        if pd.notna(true_eol) and window["cycle"].iat[-1] >= true_eol:
            continue

        if col == "soh_f" and "soh" in window:
            window = filter_cycles(window)

        rows = pd.DataFrame(
            fit_cell(window["cycle"], window[col], n_fit)
        )

        rows.insert(0, "battery_id", bid)

        rows["delta_aic"] = rows["aic"] - rows["aic"].min()
        rows["best_by_aic"] = rows["aic"] == rows["aic"].min()

        rows["true_eol_cycle"] = true_eol
        rows["eol_error"] = (
            rows["pred_eol_cycle"] - rows["true_eol_cycle"]
        )

        out.append(rows)

    if not out:
        return pd.DataFrame(columns=[
            "battery_id",
            "model",
            "n_fit",
            "k",
            "rss",
            "aic",
            "pred_eol_cycle",
            "p0",
            "p1",
            "p2",
            "p3",
            "delta_aic",
            "best_by_aic",
            "true_eol_cycle",
            "eol_error",
        ])

    return pd.concat(out, ignore_index=True)


def build_predictions(cycles, n_values=N_VALUES, col="soh_f"):
    """Combine cutoffs in one table with join keys shared by the Arps output."""

    tables = [
        fit_all(cycles, n, col).assign(n_cycles=n)
        for n in n_values
    ]

    predictions = pd.concat(tables, ignore_index=True)

    predictions = predictions.rename(columns={
        "true_eol_cycle": "eol_cycle",
        "pred_eol_cycle": "predicted_eol",
    })

    keys = [
        "battery_id",
        "n_cycles",
        "model",
        "eol_cycle",
        "predicted_eol",
    ]

    diagnostics = [
        column for column in predictions
        if column not in keys
    ]

    return predictions[keys + diagnostics].astype({
        "eol_cycle": "Int64",
        "predicted_eol": "Int64",
    })


def main():
    ap = argparse.ArgumentParser(description=__doc__)

    ap.add_argument(
        "--n",
        type=int,
        action="append",
        help="override a cutoff; repeat for multiple cutoffs",
    )

    ap.add_argument(
        "--col",
        choices=("soh", "soh_f"),
        default="soh_f",
        help="SOH column to fit",
    )

    ap.add_argument(
        "--input",
        type=Path,
        help="read a cycles.csv instead of loading the raw metadata",
    )

    ap.add_argument(
        "--output",
        type=Path,
        default="results/fit_predictions.csv",
    )

    a = ap.parse_args()

    cycles = (
        pd.read_csv(a.input)
        if a.input is not None
        else load_cycles()
    )

    res = build_predictions(
        cycles,
        dict.fromkeys(a.n or N_VALUES),
        a.col,
    )

    a.output.parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(a.output, index=False)

    print(f"Saved {len(res)} forecasts to {a.output}")


if __name__ == "__main__":
    main()