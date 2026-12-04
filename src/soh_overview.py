import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.load import read_discharge, load_cycles

MIN_CLEAN_CYCLES = 40
MIN_EOL_CYCLE = 40


def main():
    os.makedirs("results", exist_ok=True)
    cycles = load_cycles(cells=None)          # all cells
    n_total = read_discharge().groupby("battery_id").size()

    rows = []
    for b, d in cycles.groupby("battery_id"):
        eol = d["eol_cycle"].iloc[0]
        rows.append({
            "battery_id": b,
            "temp_C": d["ambient_temperature"].iloc[0],
            "n_cycles_total": n_total[b],
            "n_valid": len(d),
            "C0": round(d["c0"].iloc[0], 3),
            "min_soh": round(d["soh"].min(), 3),
            "eol_cycle": eol,
            "reaches_80": not np.isnan(eol),
            "usable": (len(d) >= MIN_CLEAN_CYCLES)
                      and (not np.isnan(eol))
                      and (eol >= MIN_EOL_CYCLE),
        })

    summary = pd.DataFrame(rows)
    print(summary.to_string(index=False))
    print("\nUsable cells (>= 40 valid cycles, reach 80% SOH, end of life at cycle 40 or later):")
    print(summary[summary["usable"]]["battery_id"].tolist())
    summary.to_csv("results/soh_cells.csv", index=False)

    cells = sorted(cycles["battery_id"].unique())
    fig, axes = plt.subplots(6, 6, figsize=(16, 14), sharey=True)
    for ax, b in zip(axes.ravel(), cells):
        d = cycles[cycles["battery_id"] == b]
        ax.plot(d["cycle"], d["soh"], lw=1)
        ax.axhline(0.8, color="red", lw=0.8, ls="--")
        ax.set_title(b, fontsize=9)
    for ax in axes.ravel()[len(cells):]:
        ax.axis("off")
    fig.supxlabel("Cycle")
    fig.supylabel("SOH = capacity / C0")
    plt.tight_layout()
    plt.savefig("results/fig_soh_all_cells.png", dpi=150)
    print("Saved: results/soh_cells.csv and results/fig_soh_all_cells.png")


if __name__ == "__main__":
    main()
