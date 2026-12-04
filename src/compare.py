"""Compare battery EOL forecasts across observation windows."""

from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import PermutationMethod, wilcoxon


RESULTS = Path("results")


def main():
    data = pd.read_csv(RESULTS / "intervals.csv")
    keys = ["battery_id", "n_cycles", "source", "model"]
    if data[keys].isna().any().any() or data.duplicated(keys).any():
        raise ValueError("Expected one row per battery, window, and method.")

    data["method"] = data["source"] + "/" + data["model"]
    data["error"] = (data["predicted_eol"] - data["eol_cycle"]).abs()
    data["error"] = data["error"].replace([np.inf, -np.inf], np.nan)

    rng = np.random.default_rng(42)
    summaries = []
    comparisons = []

    for cutoff, window in data.groupby("n_cycles"):
        # Each row is one battery, so the same battery is paired across methods.
        errors = window.pivot(index="battery_id", columns="method", values="error")
        totals = window.groupby("method").size()

        for method in errors.columns:
            values = errors[method].dropna().to_numpy()
            count = len(values)
            low = high = np.nan
            if count >= 2:
                draws = rng.choice(values, size=(10000, count), replace=True)
                low, high = np.quantile(draws.mean(axis=1), [0.025, 0.975])

            summaries.append({
                "method": method,
                "n_cycles": cutoff,
                "n_total": totals[method],
                "n_evaluated": count,
                "mae": values.mean() if count else np.nan,
                "ci_low": low,
                "ci_high": high,
            })

        for first, second in combinations(errors.columns, 2):
            pair = errors[[first, second]].dropna()
            differences = (pair[first] - pair[second]).round(10).to_numpy()
            p_value = np.nan
            if len(pair) >= 2:
                if np.all(differences == 0):
                    p_value = 1.0
                else:
                    test = wilcoxon(
                        differences,
                        alternative="two-sided",
                        method=PermutationMethod(n_resamples=np.inf),
                    )
                    p_value = test.pvalue

            comparisons.append({
                "n_cycles": cutoff,
                "method_a": first,
                "method_b": second,
                "n_paired": len(pair),
                "p_value": p_value,
            })

    summary = pd.DataFrame(summaries)
    tests = pd.DataFrame(comparisons)

    # Adjust for multiple comparisons separately at each observation window.
    tests["p_holm"] = np.nan
    for _, group in tests.groupby("n_cycles"):
        ordered = group["p_value"].dropna().sort_values()
        if len(ordered):
            factors = np.arange(len(ordered), 0, -1)
            adjusted = np.maximum.accumulate(ordered.to_numpy() * factors)
            tests.loc[ordered.index, "p_holm"] = np.minimum(adjusted, 1.0)

    summary.to_csv(RESULTS / "mae_by_window.csv", index=False)
    tests.to_csv(RESULTS / "wilcoxon_by_window.csv", index=False)

    # One column per method family keeps the LaTeX table suitable for the paper.
    # Each observation window has one row per method, with MAE and its interval.
    table = summary[["n_cycles", "method", "n_evaluated", "mae", "ci_low", "ci_high"]]
    table = table.rename(columns={
        "n_cycles": "Window",
        "method": "Method",
        "n_evaluated": "Cells",
        "mae": "MAE",
        "ci_low": "Lower 95%",
        "ci_high": "Upper 95%",
    })

    # Arrange the seven windows side by side for a compact nine-row table.
    def format_cell(row):
        if pd.isna(row["MAE"]):
            return "--"
        return f"{row['MAE']:.1f}"

    table = table.copy()
    table["value"] = table.apply(format_cell, axis=1)
    compact = table.pivot(index="Method", columns="Window", values="value")
    compact.index = compact.index.str.replace("_", " ", regex=False)

    # Write plain LaTeX without requiring extra Python or LaTeX packages.
    header = ["Method"] + [f"$N={int(n)}$" for n in compact.columns]
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Mean absolute EOL prediction error in cycles. Each entry uses the batteries with a finite forecast for that method and window.}",
        r"\label{tab:eol-mae}",
        r"\begin{tabular}{l" + "r" * len(compact.columns) + "}",
        r"\hline",
        " & ".join(header) + r" \\",
        r"\hline",
    ]
    for method, row in compact.iterrows():
        lines.append(" & ".join([method, *row.tolist()]) + r" \\")
    lines.extend([r"\hline", r"\end{tabular}", r"\end{table*}"])
    (RESULTS / "table2.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"Saved MAE and 95% bootstrap CIs for {len(summary)} method-window groups.")
    print(f"Saved {len(tests)} paired comparisons.")
    print("Saved results/table2.tex")


if __name__ == "__main__":
    main()