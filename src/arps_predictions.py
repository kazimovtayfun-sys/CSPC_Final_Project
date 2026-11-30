"""Build EOL forecasts from the first N retained discharge cycles per cell."""

import argparse
from math import floor, isclose, log, log1p
from pathlib import Path

import pandas as pd

from src.arps import fit_arps, predict_eol
from src.features import N_VALUES
from src.load import EOL_SOH, N_C0


MODELS = ("exponential", "hyperbolic", "harmonic")
COLUMNS = ("battery_id", "n_cycles", "model", "eol_cycle", "predicted_eol")
MAX_CYCLE = 10_000


def _first_cycle_below(fit, crossing):
    if crossing is None:
        return None

    cycle = floor(crossing) + 1
    nearest = round(crossing)
    if isclose(crossing, nearest, rel_tol=1e-8, abs_tol=1e-8):
        # An ODE event can round to either side of an integer. Check the
        # fitted curve at that integer in log space to preserve strictness.
        scaled_time = fit.d0 * (nearest - fit.start_cycle)
        log_fade = log1p(fit.b * scaled_time) / fit.b if fit.b else scaled_time
        threshold = -log(EOL_SOH)
        below = log_fade > threshold and not isclose(log_fade, threshold, rel_tol=1e-13)
        cycle = nearest if below else nearest + 1
    return cycle if cycle <= MAX_CYCLE else None


def build_predictions(cycles: pd.DataFrame, n_values=N_VALUES) -> pd.DataFrame:
    """Return one row per cell, eligible cutoff, and Arps model.

    A cutoff is eligible if it has N retained readings and ends before the
    observed EOL, when known. A missing prediction means there was no
    80% crossing within the Arps solver's forecast horizon.
    """
    n_values = tuple(n_values)
    if any(n < N_C0 for n in n_values):
        raise ValueError(f"Each cutoff must include the {N_C0} cycles used to compute c0")

    rows = []
    for battery_id, group in cycles.groupby("battery_id"):
        group = group.sort_values("cycle")
        eol = group["eol_cycle"].iat[0]
        q0 = group["c0"].iat[0]
        for n in n_values:
            if len(group) < n:
                continue
            prefix = group.iloc[:n]
            if pd.notna(eol) and prefix["cycle"].iat[-1] >= eol:
                continue

            cycle = prefix["cycle"].to_numpy()
            capacity = prefix["Capacity"].to_numpy()
            for model in MODELS:
                fit = fit_arps(cycle, capacity, q0, model=model)
                crossing = predict_eol(fit, eol_soh=EOL_SOH, max_cycle=MAX_CYCLE)
                predicted_eol = _first_cycle_below(fit, crossing)
                rows.append((battery_id, n, model, eol, predicted_eol))

    return pd.DataFrame(rows, columns=COLUMNS).astype({
        "eol_cycle": "Int64", "predicted_eol": "Int64",
    })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default="results/cycles.csv")
    parser.add_argument("--output", type=Path, default="results/arps_predictions.csv")
    args = parser.parse_args()

    predictions = build_predictions(pd.read_csv(args.input))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(args.output, index=False)
    print(f"Saved {len(predictions)} forecasts to {args.output}")


if __name__ == "__main__":
    main()
