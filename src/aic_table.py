"""Generate the AIC comparison for the empirical models shown in Figure 2."""

from pathlib import Path

import numpy as np
import pandas as pd


LABELS = {
    "linear": "Linear",
    "exponential": "Exponential",
    "double_exponential": "Double exponential",
    "sqrt": "Square root",
}


def main():
    results = Path("results")
    forecasts = pd.read_csv(results / "fit_predictions.csv")
    fits = forecasts.loc[
        (forecasts["battery_id"] == "B0005") & (forecasts["n_cycles"] == 50)
    ].copy()

    if len(fits) != len(LABELS) or set(fits["model"]) != set(LABELS):
        raise ValueError("Expected exactly one row per empirical model.")
    if not fits["n_fit"].eq(50).all() or not np.isfinite(fits["aic"]).all():
        raise ValueError("Expected four finite AIC scores fitted on 50 observations.")

    fits = fits.sort_values("aic")
    delta = fits["aic"] - fits["aic"].min()
    if not np.allclose(fits["delta_aic"], delta):
        raise ValueError("Stored delta AIC differs from the calculated difference.")

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{AIC comparison of empirical fade models fitted to the "
        r"first 50 cycles of battery B0005. Lower AIC indicates a better fit "
        r"after accounting for model complexity.}",
        r"\label{tab:fade-model-aic}",
        r"\begin{tabular}{lrrr}",
        r"\hline",
        r"Model & Parameters & AIC & $\Delta$AIC \\",
        r"\hline",
    ]
    for row in fits.itertuples():
        lines.append(
            f"{LABELS[row.model]} & {row.k:.0f} & "
            f"{row.aic:.2f} & {row.delta_aic:.2f}" + r" \\"
        )
    lines.extend([r"\hline", r"\end{tabular}", r"\end{table}"])

    output = results / "table3.tex"
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved {output}")
    print(fits[["model", "aic", "delta_aic"]].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
