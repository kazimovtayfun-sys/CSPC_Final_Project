"""Generate the paper's battery dataset table from the project results."""

from pathlib import Path

import pandas as pd


def build_dataset_table(cycles, battery_ids):
    rows = []
    for battery_id in sorted(battery_ids):
        cell = cycles.loc[cycles["battery_id"] == battery_id]
        capacities = cell["c0"].dropna().unique()
        eol_cycles = cell["eol_cycle"].dropna().unique()
        temperatures = sorted(cell["ambient_temperature"].dropna().unique())

        if len(capacities) != 1 or len(eol_cycles) != 1 or not temperatures:
            raise ValueError(f"Incomplete or inconsistent data for {battery_id}")

        temperature_text = ", ".join(f"{value:g}" for value in temperatures)
        eol = float(eol_cycles[0])
        if not eol.is_integer():
            raise ValueError(f"Expected a whole EOL cycle for {battery_id}")

        rows.append(
            f"{battery_id} & {temperature_text} & "
            f"{capacities[0]:.3f} & {int(eol)}" + r" \\"
        )

    return "\n".join([
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Batteries used in the EOL prediction analysis. "
        r"Temperatures are the recorded ambient conditions.}",
        r"\label{tab:battery-dataset}",
        r"\begin{tabular}{lrrr}",
        r"\hline",
        r"Cell & Temp. ($^\circ$C) & $C_0$ (Ah) & EOL (cycle) \\",
        r"\hline",
        *rows,
        r"\hline",
        r"\end{tabular}",
        r"\end{table}",
        "",
    ])


def main():
    results = Path("results")
    cycles = pd.read_csv(results / "cycles.csv")
    forecasts = pd.read_csv(results / "intervals.csv", usecols=["battery_id"])
    battery_ids = forecasts["battery_id"].dropna().unique()
    if not len(battery_ids):
        raise ValueError("No batteries found in the prediction analysis")

    output = results / "table1.tex"
    output.write_text(build_dataset_table(cycles, battery_ids), encoding="utf-8")
    print(f"Saved {len(battery_ids)} batteries to {output}")


if __name__ == "__main__":
    main()
