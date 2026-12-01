"""Residual bootstrap for a fitted battery capacity curve."""

import numpy as np


def bootstrap_eol(
    cycles,
    capacity,
    *,
    fit_curve,
    predict_curve,
    predict_eol,
    n_bootstrap=1000,
    seed=None,
):
    """Return one predicted EOL cycle per bootstrap draw."""
    cycles = np.asarray(cycles, dtype=float)
    capacity = np.asarray(capacity, dtype=float)

    if cycles.ndim != 1 or cycles.size < 2 or capacity.shape != cycles.shape:
        raise ValueError("Provide matching arrays of cycles and capacities")
    if not np.isfinite(cycles).all() or not np.isfinite(capacity).all():
        raise ValueError("Cycles and capacities must be finite")
    if np.any(np.diff(cycles) <= 0):
        raise ValueError("Cycles must be strictly increasing")
    if (
        isinstance(n_bootstrap, (bool, np.bool_))
        or not isinstance(n_bootstrap, (int, np.integer))
        or n_bootstrap < 1
    ):
        raise ValueError("n_bootstrap must be a positive integer")

    initial_fit = fit_curve(cycles, capacity)
    fitted = np.asarray(predict_curve(initial_fit, cycles), dtype=float)
    if fitted.shape != capacity.shape or not np.isfinite(fitted).all():
        raise ValueError("The model must return one finite capacity per cycle")

    residuals = capacity - fitted
    residuals -= residuals.mean()

    rng = np.random.default_rng(seed)
    draws = np.full(n_bootstrap, np.nan)

    for i in range(n_bootstrap):
        sampled = rng.choice(residuals, size=cycles.size, replace=True)
        bootstrap_fit = fit_curve(cycles, fitted + sampled)
        crossing = predict_eol(bootstrap_fit)
        if crossing is None:
            continue
        if not np.isfinite(crossing):
            raise ValueError("The predicted crossing cycle must be finite")
        draws[i] = crossing

    return draws


def bootstrap_arps_eol(prefix, model, *, n_bootstrap=1000, seed=None):
    """Bootstrap EOL cycles for one battery, cutoff, and Arps model."""
    from src.arps import fit_arps, predict_eol, solve_arps
    from src.arps_predictions import MAX_CYCLE, _first_cycle_below
    from src.load import EOL_SOH

    prefix = prefix.sort_values("cycle")
    q0 = float(prefix["c0"].iat[0])

    def fit_curve(cycles, capacity):
        return fit_arps(cycles, capacity, q0, model=model)

    def predict_curve(fit, cycles):
        return solve_arps(
            cycles, fit.q0, fit.d0, fit.b, start_cycle=fit.start_cycle
        )

    def predict_crossing(fit):
        crossing = predict_eol(fit, eol_soh=EOL_SOH, max_cycle=MAX_CYCLE)
        return _first_cycle_below(fit, crossing)

    return bootstrap_eol(
        prefix["cycle"],
        prefix["Capacity"],
        fit_curve=fit_curve,
        predict_curve=predict_curve,
        predict_eol=predict_crossing,
        n_bootstrap=n_bootstrap,
        seed=seed,
    )


def bootstrap_fit_eol(prefix, model, *, n_bootstrap=1000, seed=None):
    """Bootstrap EOL cycles for one empirical fade model on a cycle prefix."""
    from src.fit import MODELS, eol_from_model
    from src.signal import filter_cycles

    window = filter_cycles(prefix.sort_values("cycle").copy())
    valid = np.isfinite(window["soh_f"])
    fit_model, curve, parameter_count = MODELS[model]

    if valid.sum() <= parameter_count + 1:
        raise ValueError(f"Too few finite SOH readings for {model}")

    def fit_curve(cycles, soh):
        params, _ = fit_model(cycles, soh)
        return params

    def predict_curve(params, cycles):
        return curve(cycles, params)

    def predict_crossing(params):
        crossing = eol_from_model(curve, params)
        return float(crossing) if np.isfinite(crossing) else None

    return bootstrap_eol(
        window.loc[valid, "cycle"],
        window.loc[valid, "soh_f"],
        fit_curve=fit_curve,
        predict_curve=predict_curve,
        predict_eol=predict_crossing,
        n_bootstrap=n_bootstrap,
        seed=seed,
    )


def ml_interval_bounds(features, forecasts):
    """Estimate empirical 90% EOL intervals from other batteries' signed errors."""
    from src.ml import build_predictions

    result = forecasts.copy()
    result["lower_90"] = np.nan
    result["upper_90"] = np.nan
    result["n_calibration"] = 0

    for battery, target in result.groupby("battery_id"):
        other = features.loc[features["battery_id"] != battery]
        eligible = other.loc[other["eol_cycle"] > other["n_cycles"]]
        counts = eligible.groupby("n_cycles")["battery_id"].nunique()
        cutoffs = counts.index[counts >= 2]
        if len(cutoffs) == 0:
            continue

        calibration = build_predictions(eligible.loc[eligible["n_cycles"].isin(cutoffs)])
        calibration["error"] = calibration["eol_cycle"] - calibration["predicted_eol"]

        for (cutoff, model), rows in target.groupby(["n_cycles", "model"]):
            errors = calibration.loc[
                (calibration["n_cycles"] == cutoff) & (calibration["model"] == model),
                "error",
            ].dropna()
            result.loc[rows.index, "n_calibration"] = len(errors)
            if len(errors) < 2:
                continue

            low, high = errors.quantile([0.05, 0.95])
            result.loc[rows.index, "lower_90"] = rows["predicted_eol"] + low
            result.loc[rows.index, "upper_90"] = rows["predicted_eol"] + high

    return result


def build_intervals(results_dir="results", n_bootstrap=200, seed=42):
    """Build nominal 90% intervals and measure coverage by method and cutoff."""
    from pathlib import Path
    import pandas as pd
    from src.fit import HORIZON
    from src.arps_predictions import MAX_CYCLE

    folder = Path(results_dir)
    cycles = pd.read_csv(folder / "cycles.csv")
    features = pd.read_csv(folder / "features.csv")
    cells = {
        battery: group.sort_values("cycle")
        for battery, group in cycles.groupby("battery_id")
    }
    rng = np.random.default_rng(seed)
    tables = []

    for source in ("fit", "arps", "ml"):
        forecasts = pd.read_csv(folder / f"{source}_predictions.csv")
        table = forecasts[
            ["battery_id", "n_cycles", "model", "eol_cycle", "predicted_eol"]
        ].copy()
        table["source"] = source

        if source == "ml":
            table = ml_interval_bounds(features, table)
        else:
            bootstrap, horizon = (
                (bootstrap_fit_eol, HORIZON)
                if source == "fit" else (bootstrap_arps_eol, MAX_CYCLE)
            )
            table["lower_90"] = np.nan
            table["upper_90"] = np.nan
            table["n_bootstrap"] = n_bootstrap
            table["n_crossings"] = 0

        for row in table.itertuples():
            prefix = cells[row.battery_id].iloc[:row.n_cycles]
            if len(prefix) != row.n_cycles:
                raise ValueError(f"Incomplete prefix for {row.battery_id}")
            earliest = int(prefix["cycle"].iat[-1]) + 1

            if source != "ml":
                draws = bootstrap(
                    prefix, row.model, n_bootstrap=n_bootstrap,
                    seed=int(rng.integers(2**32)),
                )
                finite = np.isfinite(draws)
                table.at[row.Index, "n_crossings"] = int(finite.sum())

                # A missing crossing means EOL lies beyond the forecast horizon.
                ordered = np.sort(np.where(finite, draws, np.inf))
                low = ordered[int(np.ceil(0.05 * len(draws))) - 1]
                high = ordered[int(np.ceil(0.95 * len(draws))) - 1]
                table.at[row.Index, "lower_90"] = low if np.isfinite(low) else horizon + 1
                table.at[row.Index, "upper_90"] = high

            low = table.at[row.Index, "lower_90"]
            high = table.at[row.Index, "upper_90"]
            if pd.notna(low) and pd.notna(high):
                table.at[row.Index, "lower_90"] = max(earliest, low)
                table.at[row.Index, "upper_90"] = max(earliest, high)

            if source != "ml" and (row.Index + 1) % 10 == 0:
                print(f"{source}: {row.Index + 1}/{len(table)}", flush=True)

        tables.append(table)

    result = pd.concat(tables, ignore_index=True)
    valid = result[["eol_cycle", "lower_90", "upper_90"]].notna().all(axis=1)
    result["covered"] = pd.Series(pd.NA, index=result.index, dtype="boolean")
    result.loc[valid, "covered"] = result.loc[valid, "eol_cycle"].between(
        result.loc[valid, "lower_90"], result.loc[valid, "upper_90"]
    )
    groups = result.groupby(["source", "model", "n_cycles"])["covered"]
    result["n_evaluated"] = groups.transform("count")
    result["coverage_rate"] = groups.transform("mean")
    return result
