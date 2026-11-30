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
