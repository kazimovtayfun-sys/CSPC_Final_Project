"""Plot predicted versus observed battery EOL with nominal 90% intervals."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd


PANELS = [
    ("fit", "linear", "Linear fade"),
    ("fit", "exponential", "Exponential fade"),
    ("fit", "double_exponential", "Double exponential"),
    ("fit", "sqrt", "Square-root fade"),
    ("arps", "exponential", "Arps exponential"),
    ("arps", "hyperbolic", "Arps hyperbolic"),
    ("arps", "harmonic", "Arps harmonic"),
    ("ml", "linear_regression", "Linear regression (LOBO)"),
    ("ml", "random_forest", "Random forest (LOBO)"),
]


def main():
    results = Path("results")
    data = pd.read_csv(results / "intervals.csv")
    keys = ["source", "model", "battery_id", "n_cycles"]
    if data.duplicated(keys).any():
        raise ValueError("Duplicate method, battery, and observation window.")

    windows = sorted(data["n_cycles"].unique())
    palette = plt.get_cmap("viridis")(np.linspace(0.08, 0.88, len(windows)))
    colors = dict(zip(windows, palette))

    # Keep the same vertical scale in every panel, including negative forecasts.
    values = data[["predicted_eol", "lower_90", "upper_90", "eol_cycle"]].to_numpy()
    finite = values[np.isfinite(values)]
    bottom = min(0.0, finite.min() * 1.15)
    top = max(150.0, finite.max() * 1.25)
    xmin = data["eol_cycle"].min() - 5
    xmax = data["eol_cycle"].max() + 5

    fig, axes = plt.subplots(
        3, 3, figsize=(11, 9), sharex=True, sharey=True,
    )

    for ax, (source, model, title) in zip(axes.flat, PANELS):
        group = data.loc[(data["source"] == source) & (data["model"] == model)]
        if group.empty:
            raise ValueError(f"Missing forecasts for {source}/{model}")

        ax.set_yscale("symlog", linthresh=150)
        ax.set_ylim(bottom, top)
        ax.set_xlim(xmin, xmax)
        ax.plot([xmin, xmax], [xmin, xmax], "--", color="0.25", lw=1, zorder=2)

        for window, rows in group.groupby("n_cycles"):
            color = colors[window]
            x = rows["eol_cycle"]
            low = rows["lower_90"]
            high = rows["upper_90"]

            bounded = np.isfinite(x) & np.isfinite(low) & np.isfinite(high)
            ax.vlines(x[bounded], low[bounded], high[bounded],
                      color=color, alpha=0.55, lw=1)

            unbounded = np.isfinite(x) & np.isfinite(low) & np.isposinf(high)
            ax.vlines(x[unbounded], low[unbounded], top,
                      color=color, alpha=0.55, lw=1, linestyles=":")
            ax.scatter(x[unbounded], np.full(unbounded.sum(), top),
                       marker="^", color=color, s=20, clip_on=False, zorder=4)

            predicted = np.isfinite(x) & np.isfinite(rows["predicted_eol"])
            ax.scatter(x[predicted], rows.loc[predicted, "predicted_eol"],
                       color=color, s=14, alpha=0.85, zorder=3)

        ax.set_title(title, fontsize=11)
        ax.grid(axis="y", alpha=0.2)
        ax.tick_params(labelsize=8)

    tick_candidates = [-10000, -5000, -1000, -500, -100, 0, 100, 250,
                       500, 1000, 2500, 5000, 10000, 25000]
    ticks = [tick for tick in tick_candidates if bottom <= tick <= top]
    axes[0, 0].set_yticks(ticks, labels=[str(tick) for tick in ticks])

    legend = [
        Line2D([], [], marker="o", linestyle="none", color=colors[n],
               markersize=5, label=f"N={n}")
        for n in windows
    ]
    legend.extend([
        Line2D([], [], linestyle="none", marker="|", markersize=10, color="0.35", label="90% prediction interval"),
        Line2D([], [], linestyle="--", color="0.25", label="Predicted = observed"),
        Line2D([], [], marker="^", linestyle="none", color="0.35",
               label="Open upper bound"),
    ])
    fig.legend(handles=legend, loc="upper center", ncol=5,
               frameon=False, fontsize=9)
    fig.supxlabel("Observed EOL (discharge cycles)")
    fig.supylabel("Predicted EOL (cycles; symmetric log scale)")
    fig.tight_layout(rect=(0.04, 0.04, 1, 0.91))

    output = results / "fig4.pdf"
    fig.savefig(output, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {output}: {len(PANELS)} methods, {len(windows)} windows.")
    print("Finite point predictions:", np.isfinite(data["predicted_eol"]).sum())
    print("Open upper bounds:", np.isposinf(data["upper_90"]).sum())


if __name__ == "__main__":
    main()
