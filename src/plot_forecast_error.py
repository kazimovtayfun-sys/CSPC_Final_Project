"""Plot battery EOL forecast error against the number of observed cycles."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd


GROUPS = {
    "Empirical fade models": {
        "fit/linear": "Linear",
        "fit/exponential": "Exponential",
        "fit/double_exponential": "Double exponential",
        "fit/sqrt": "Square root",
    },
    "Arps decline models": {
        "arps/exponential": "Exponential",
        "arps/hyperbolic": "Hyperbolic",
        "arps/harmonic": "Harmonic",
    },
    "Machine learning": {
        "ml/linear_regression": "Linear regression",
        "ml/random_forest": "Random forest",
    },
}

COLORS = ["#0072B2", "#D55E00", "#00835D", "#8B5697"]
MARKERS = ["o", "s", "^", "D"]
LINESTYLES = ["-", "--", "-.", ":"]
WINDOWS = [20, 30, 40, 50, 60, 70, 80]


def main():
    results = Path("results")
    data = pd.read_csv(results / "mae_by_window.csv")
    expected = {
        (method, window)
        for methods in GROUPS.values()
        for method in methods
        for window in WINDOWS
    }
    keys = ["method", "n_cycles"]
    actual = set(data[keys].itertuples(index=False, name=None))
    if actual != expected or data.duplicated(keys).any():
        raise ValueError("Expected one MAE row per method and observation window.")

    fig, axes = plt.subplots(
        1, 3, figsize=(10.2, 3.5), sharex=True, sharey=True,
        layout="constrained",
    )

    for ax, (title, methods) in zip(axes, GROUPS.items()):
        for index, (method, label) in enumerate(methods.items()):
            rows = data.loc[data["method"] == method].sort_values("n_cycles")
            ax.plot(
                rows["n_cycles"], rows["mae"],
                color=COLORS[index], marker=MARKERS[index],
                linestyle=LINESTYLES[index], linewidth=1.6,
                markersize=4, label=label,
            )
        ax.set_title(title, fontsize=10)
        ax.set_xticks(WINDOWS)
        ax.tick_params(labelsize=8)
        ax.grid(axis="y", color="0.88", linewidth=0.6)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(fontsize=8, frameon=False)

    axes[0].set_yscale("log")
    ticks = [5, 10, 20, 50, 100, 200, 500, 1000]
    axes[0].set_yticks(ticks, labels=[str(tick) for tick in ticks])
    axes[0].set_ylabel("Mean absolute EOL error (cycles, log scale)")
    fig.supxlabel("Number of observed discharge cycles", fontsize=10)

    output = results / "fig3.pdf"
    fig.savefig(output, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {output}: 9 methods across 7 observation windows.")


if __name__ == "__main__":
    main()
