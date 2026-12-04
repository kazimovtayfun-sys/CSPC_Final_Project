"""Plot raw and filtered state of health for batteries in the forecast analysis."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

from src.load import EOL_SOH


def main():
    results = Path("results")
    cycles = pd.read_csv(results / "cycles_filtered.csv")
    forecasts = pd.read_csv(results / "fit_predictions.csv")
    batteries = sorted(forecasts["battery_id"].dropna().unique())

    if not batteries:
        raise ValueError("No batteries found in the forecast analysis")

    columns = 2
    rows = (len(batteries) + columns - 1) // columns
    fig, axes = plt.subplots(
        rows, columns, figsize=(7.0, 1.12 * rows + 1.0),
        sharex=True, sharey=True, squeeze=False,
    )

    for ax, battery in zip(axes.flat, batteries):
        cell = cycles.loc[cycles["battery_id"] == battery].sort_values("cycle")
        if cell.empty:
            raise ValueError(f"No cycle measurements for {battery}")

        ax.plot(cell["cycle"], 100 * cell["soh"], color="0.65",
                linewidth=0.9, label="Raw SOH")
        ax.plot(cell["cycle"], 100 * cell["soh_f"], color="#145b83",
                linewidth=1.1, label="Filtered SOH")
        ax.axhline(100 * EOL_SOH, color="#a23b22", linestyle="--",
                   linewidth=0.9, label="80% EOL threshold")
        ax.set_title(battery, loc="left", fontsize=9)
        ax.tick_params(labelsize=8)
        ax.spines[["top", "right"]].set_visible(False)

    for ax in list(axes.flat)[len(batteries):]:
        ax.set_visible(False)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3,
               frameon=False, fontsize=8)
    fig.supxlabel("Discharge cycle", fontsize=10)
    fig.supylabel("State of health (%)", fontsize=10)
    fig.tight_layout(rect=(0.035, 0.025, 1, 0.95))

    output = results / "fig1.pdf"
    fig.savefig(output, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {output} with {len(batteries)} battery panels.")


if __name__ == "__main__":
    main()
