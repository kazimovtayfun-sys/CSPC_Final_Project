from functools import partial

import numpy as np
import pandas as pd

from src.arps import fit_arps, predict_eol, solve_arps
from src.uncertainty import bootstrap_eol


def arps_capacity(fit, cycles):
    return solve_arps(
        cycles, fit.q0, fit.d0, fit.b, start_cycle=fit.start_cycle
    )


data = pd.read_csv("results/cycles.csv")
early = data.loc[data["battery_id"] == "B0005"].sort_values("cycle").head(50)
q0 = early["c0"].iloc[0]

draws = bootstrap_eol(
    early["cycle"].to_numpy(),
    early["Capacity"].to_numpy(),
    fit_curve=partial(fit_arps, q0=q0, model="exponential"),
    predict_curve=arps_capacity,
    predict_eol=predict_eol,
    n_bootstrap=200,
    seed=42,
)

finite = draws[np.isfinite(draws)]
print("First five predicted EOL cycles:", np.round(draws[:5], 2))
print("Crossings found:", finite.size, "/", draws.size)
if finite.size:
    print("Median predicted EOL:", round(float(np.median(finite)), 2))