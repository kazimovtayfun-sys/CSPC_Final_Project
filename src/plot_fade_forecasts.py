"""Compare early-cycle fade forecasts against the observed life of one battery."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.arps import fit_arps, solve_arps
from src.fit import MODELS
from src.load import EOL_SOH


BATTERY = "B0005"
CUTOFF = 50

STYLES = {
    ("fit", "linear"): ("Linear", "#0072B2", "-"),
    ("fit", "exponential"): ("Exponential", "#009E73", "--"),
    ("fit", "double_exponential"): ("Double exponential", "#D55E00", "-"),
    ("fit", "sqrt"): ("Square root", "#CC79A7", "-."),
    ("arps", "exponential"): ("Arps exponential", "#5B4696", "--"),
    ("arps", "hyperbolic"): ("Arps hyperbolic", "#333333", ":"),
    ("arps", "harmonic"): ("Arps harmonic", "#A56A00", "-."),
}


def forecasts_for_cell(path):
    forecasts = pd.read_csv(path)
    selected = forecasts.loc[
        (forecasts["battery_id"] == BATTERY) & (forecasts["n_cycles"] == CUTOFF)
    ]
    return selected.set_index("model", verify_integrity=True)


def main():
    results = Path("results")
    cycles = pd.read_csv(results / "cycles.csv")
    cell = cycles.loc[cycles["battery_id"] == BATTERY].sort_values("cycle")
    prefix = cell.iloc[:CUTOFF]
    if len(prefix) != CUTOFF:
        raise ValueError(f"Expected {CUTOFF} observations for {BATTERY}")

    cutoff_cycle = prefix["cycle"].iloc[-1]
    observed_eol = int(cell["eol_cycle"].dropna().unique().item())
    q0 = float(prefix["c0"].iloc[0])
    x = np.arange(prefix["cycle"].iloc[0], cell["cycle"].iloc[-1] + 1, dtype=float)

    fits = forecasts_for_cell(results / "fit_predictions.csv")
    arps = forecasts_for_cell(results / "arps_predictions.csv")

    fig, (curves, crossings) = plt.subplots(
        1, 2, figsize=(10.2, 4.1),
        gridspec_kw={"width_ratios": [1.65, 1]},
        layout="constrained",
    )

    curves.axvspan(x[0], cutoff_cycle, color="#E8EFF5", zorder=0)
    curves.scatter(cell["cycle"], 100 * cell["soh"], s=8, color="0.55",
                   alpha=0.65, linewidths=0, label="Measured SOH")
    curves.axvline(cutoff_cycle, color="0.45", linestyle=":", linewidth=1)
    curves.axhline(100 * EOL_SOH, color="0.35", linestyle="--", linewidth=1)

    labels = []
    for position, ((family, model), (label, color, style)) in enumerate(STYLES.items()):
        if family == "fit":
            row = fits.loc[model]
            _, curve, k = MODELS[model]
            params = row[[f"p{i}" for i in range(k)]].to_numpy(dtype=float)
            soh = curve(x, params)
        else:
            row = arps.loc[model]
            fitted = fit_arps(prefix["cycle"], prefix["Capacity"], q0, model=model)
            capacity = solve_arps(
                x, fitted.q0, fitted.d0, fitted.b, start_cycle=fitted.start_cycle
            )
            soh = capacity / q0

        curves.plot(x, 100 * soh, color=color, linestyle=style,
                    linewidth=1.4, label=label)

        prediction = float(row["predicted_eol"])
        if not np.isfinite(prediction):
            raise ValueError(f"Missing EOL prediction for {label}")
        crossings.scatter(prediction, position, color=color, s=28)
        crossings.annotate(f"{prediction:.0f}", (prediction, position),
                           xytext=(6, 0), textcoords="offset points",
                           va="center", fontsize=8)
        labels.append(label)

    curves.set(title=f"{BATTERY}: first {CUTOFF} cycles used for fitting",
               xlabel="Discharge cycle", ylabel="State of health (%)")
    curves.set_xlim(x[0], x[-1])
    curves.legend(fontsize=7, ncol=2, frameon=False)

    crossings.axvline(observed_eol, color="0.25", linestyle="--", linewidth=1.2,
                      label=f"Observed EOL: {observed_eol}")
    crossings.set_yticks(range(len(labels)), labels)
    crossings.invert_yaxis()
    crossings.set(title="Predicted 80% SOH crossing", xlabel="Discharge cycle")
    crossings.set_xlim(0, max(fits["predicted_eol"].max(),
                              arps["predicted_eol"].max()) * 1.16)
    crossings.legend(fontsize=8, frameon=False, loc="lower right")

    for ax in (curves, crossings):
        ax.tick_params(labelsize=8)
        ax.spines[["top", "right"]].set_visible(False)

    output = results / "fig2.pdf"
    fig.savefig(output, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {output}: {BATTERY}, {CUTOFF} training cycles, {len(labels)} models.")


if __name__ == "__main__":
    main()
