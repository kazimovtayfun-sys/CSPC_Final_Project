"""Fade fits on the first N cycles of each cell, AIC ranking, extrapolation to 80 % SOH.

Models (x = cycle number, y = SOH as a fraction of C0):
    linear              y = a - b*x                       params: a, b
    exponential         y = a*exp(-r*x)                   params: a, r
    double_exponential  y = a*exp(-r1*x) + b*exp(-r2*x)   params: a, r1, b, r2   (r1 < r2)
    sqrt                y = a - c*sqrt(x)                 params: a, c

Only numpy and pandas are used. Models with rates are fitted by variable
projection: for fixed rates the amplitudes are an ordinary linear least-squares
problem, so we only search over the rates (coarse log-grid, then local zooms).

Run from the project root (it reads data/raw/metadata.csv by default):
      python -m src.fit            (N = 20, 30, ..., 80, uses prefix-filtered SOH)
      python -m src.fit --n 50 --col soh --output results/fit_n50.csv
"""
import argparse
import itertools
from pathlib import Path

import numpy as np
import pandas as pd

from src.features import N_VALUES
from src.load import EOL_SOH, load_cycles
from src.signal import filter_cycles

N_FIT = 30            # default: cycles used for fitting
HORIZON = 5000        # how far we extrapolate when looking for the 80 % crossing
MIN_DU = 0.1          # min distance between the two log10 rates (double exponential)
U_LO, U_HI = -6.0, -0.5   # log10 of the rate search range (per cycle)


# ---------------------------------------------------------------- model curves
def f_linear(x, p):
    return p[0] - p[1] * x


def f_exponential(x, p):
    return p[0] * np.exp(-p[1] * x)


def f_double_exponential(x, p):
    return p[0] * np.exp(-p[1] * x) + p[2] * np.exp(-p[3] * x)


def f_sqrt(x, p):
    return p[0] - p[1] * np.sqrt(x)


# ------------------------------------------------------------------- fitting
def _lstsq(B, y):
    coef = np.linalg.lstsq(B, y, rcond=None)[0]
    r = y - B @ coef
    return coef, float(r @ r)


def _varpro(x, y, basis, grids, valid=lambda u: True, starts=4,
            min_step=1e-6, max_iter=1000):
    """Search log10 rates u; amplitudes by linear least squares for each u.
    1) coarse scan on `grids`;
    2) pattern search from the `starts` best LOCAL MINIMA of the coarse scan:
       try all neighbours at +-step, move if one is better, else halve the step.
    (Rates are strongly correlated, so the optimum sits in a long narrow valley;
    a pattern search can walk along it. Starting from several different basins
    avoids the local minimum where one rate collapses to the edge of the range.)
    Returns (amplitudes, u, rss) of the best result."""
    shape = tuple(len(g) for g in grids)
    rss_grid = np.full(shape, np.inf)
    for idx in itertools.product(*[range(n) for n in shape]):
        u = [g[i] for g, i in zip(grids, idx)]
        if valid(u):
            rss_grid[idx] = _lstsq(basis(x, u), y)[1]
    near = [d for d in itertools.product((-1, 0, 1), repeat=len(shape)) if any(d)]
    minima = []
    for idx in itertools.product(*[range(n) for n in shape]):
        r = rss_grid[idx]
        if not np.isfinite(r):
            continue
        nb = [tuple(i + di for i, di in zip(idx, d)) for d in near]
        nb = [t for t in nb if all(0 <= ti < n for ti, n in zip(t, shape))]
        if all(r <= rss_grid[t] for t in nb):
            minima.append((r, idx))
    minima.sort()

    step0 = max(g[1] - g[0] for g in grids)
    moves = [np.asarray(m) for m in itertools.product((-1, 0, 1), repeat=len(shape)) if any(m)]
    best = None
    for rss, idx in minima[:starts]:
        u = np.array([g[i] for g, i in zip(grids, idx)])
        coef = _lstsq(basis(x, u), y)[0]
        step = step0
        for _ in range(max_iter):
            if step < min_step:
                break
            improved = False
            for m in moves:
                cand = u + step * m
                if not valid(cand):
                    continue
                c, r = _lstsq(basis(x, cand), y)
                if r < rss:
                    rss, coef, u, improved = r, c, cand, True
            if not improved:
                step /= 2
        if best is None or rss < best[2]:
            best = (coef, u, rss)
    return best


def fit_linear(x, y):
    c, rss = _lstsq(np.column_stack([np.ones_like(x), -x]), y)
    return np.array([c[0], c[1]]), rss


def fit_sqrt(x, y):
    c, rss = _lstsq(np.column_stack([np.ones_like(x), -np.sqrt(x)]), y)
    return np.array([c[0], c[1]]), rss


def fit_exponential(x, y):
    grid = [np.linspace(U_LO, U_HI, 56)]
    basis = lambda x, u: np.exp(-10 ** u[0] * x)[:, None]
    amp, u, rss = _varpro(x, y, basis, grid)
    return np.array([amp[0], 10 ** u[0]]), rss


def fit_double_exponential(x, y):
    g = np.linspace(U_LO + 0.5, U_HI, 30)
    basis = lambda x, u: np.column_stack([np.exp(-10 ** u[0] * x), np.exp(-10 ** u[1] * x)])
    amp, u, rss = _varpro(x, y, basis, [g, g], valid=lambda u: u[1] - u[0] >= MIN_DU)
    return np.array([amp[0], 10 ** u[0], amp[1], 10 ** u[1]]), rss


# name -> (fit function, curve function, number of parameters)
MODELS = {
    "linear": (fit_linear, f_linear, 2),
    "exponential": (fit_exponential, f_exponential, 2),
    "double_exponential": (fit_double_exponential, f_double_exponential, 4),
    "sqrt": (fit_sqrt, f_sqrt, 2),
}


def aic(rss, n, k):
    """Gaussian AIC up to a constant that is the same for every model."""
    return n * np.log(max(rss, 1e-30) / n) + 2 * k


def eol_from_model(curve, params, thr=EOL_SOH, horizon=HORIZON):
    """First cycle (1, 2, ...) where the fitted curve is below thr; nan if never
    within `horizon` cycles. Same 'below' rule as src.load.find_eol, but without
    the 3-in-a-row rule: a fitted curve is smooth, so it is not needed."""
    x = np.arange(1, horizon + 1, dtype=float)
    with np.errstate(all="ignore"):
        q = curve(x, params)
    hit = np.flatnonzero(np.isfinite(q) & (q < thr))
    return float(x[hit[0]]) if hit.size else np.nan


def fit_cell(cycle, soh, n_fit=N_FIT):
    """Fit all models to the first n_fit points of one cell.
    Returns a list of dicts, one per model."""
    cycle = np.asarray(cycle, dtype=float)[:n_fit]
    soh = np.asarray(soh, dtype=float)[:n_fit]
    ok = np.isfinite(soh)
    x, y = cycle[ok], soh[ok]
    rows = []
    for name, (fit, curve, k) in MODELS.items():
        row = {"model": name, "n_fit": len(x), "k": k}
        if len(x) <= k + 1:                       # not enough points for this model
            p, rss = np.full(k, np.nan), np.nan
        else:
            p, rss = fit(x, y)
        row.update(rss=rss,
                   aic=aic(rss, len(x), k) if np.isfinite(rss) else np.nan,
                   pred_eol_cycle=(eol_from_model(curve, p)
                                   if np.isfinite(rss) else np.nan))
        for i in range(4):
            row[f"p{i}"] = p[i] if i < k else np.nan
        rows.append(row)
    return rows


def fit_all(cycles, n_fit=N_FIT, col="soh_f"):
    """Fit each cell with a complete window before its observed EOL, if known.

    When raw SOH is available, derive filtered SOH from the prefix alone.
    Callers supplying only prefiltered values must filter within that prefix.
    """
    if n_fit < 1:
        raise ValueError("The cutoff must be a positive number of cycles")

    out = []
    for bid, d in cycles.sort_values(["battery_id", "cycle"]).groupby("battery_id"):
        if len(d) < n_fit:
            continue
        window = d.iloc[:n_fit]
        true_eol = d["eol_cycle"].iat[0]
        if pd.notna(true_eol) and window["cycle"].iat[-1] >= true_eol:
            continue
        if col == "soh_f" and "soh" in window:
            window = filter_cycles(window)

        rows = pd.DataFrame(fit_cell(window["cycle"], window[col], n_fit))
        rows.insert(0, "battery_id", bid)
        rows["delta_aic"] = rows["aic"] - rows["aic"].min()
        rows["best_by_aic"] = rows["aic"] == rows["aic"].min()
        rows["true_eol_cycle"] = true_eol
        rows["eol_error"] = rows["pred_eol_cycle"] - rows["true_eol_cycle"]
        out.append(rows)
    if not out:
        return pd.DataFrame(columns=[
            "battery_id", "model", "n_fit", "k", "rss", "aic", "pred_eol_cycle",
            "p0", "p1", "p2", "p3", "delta_aic", "best_by_aic", "true_eol_cycle", "eol_error",
        ])
    return pd.concat(out, ignore_index=True)


def build_predictions(cycles, n_values=N_VALUES, col="soh_f"):
    """Combine cutoffs in one table with join keys shared by the Arps output."""
    tables = [fit_all(cycles, n, col).assign(n_cycles=n) for n in n_values]
    predictions = pd.concat(tables, ignore_index=True)
    predictions = predictions.rename(columns={
        "true_eol_cycle": "eol_cycle", "pred_eol_cycle": "predicted_eol",
    })
    keys = ["battery_id", "n_cycles", "model", "eol_cycle", "predicted_eol"]
    diagnostics = [column for column in predictions if column not in keys]
    return predictions[keys + diagnostics].astype({
        "eol_cycle": "Int64", "predicted_eol": "Int64",
    })


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, action="append", help="override a cutoff; repeat for multiple cutoffs")
    ap.add_argument("--col", choices=("soh", "soh_f"), default="soh_f", help="SOH column to fit")
    ap.add_argument("--input", type=Path, help="read a cycles.csv instead of loading the raw metadata")
    ap.add_argument("--output", type=Path, default="results/fit_predictions.csv")
    a = ap.parse_args()

    cycles = pd.read_csv(a.input) if a.input is not None else load_cycles()
    res = build_predictions(cycles, dict.fromkeys(a.n or N_VALUES), a.col)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(a.output, index=False)
    print(f"Saved {len(res)} forecasts to {a.output}")


if __name__ == "__main__":
    main()