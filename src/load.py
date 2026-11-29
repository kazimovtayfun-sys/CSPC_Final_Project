import os
import numpy as np
import pandas as pd

RAW_PATH = "data/raw/metadata.csv"
CELLS = ["B0005", "B0006", "B0007", "B0018", "B0034",
         "B0042", "B0043", "B0044", "B0054", "B0055"]

MIN_VALID_CAP = 0.5   # Ah: capacities at or below this are failed runs
EOL_SOH = 0.8         # end of life = SOH below 80 %
N_IN_ROW = 3          # ... for 3 cycles in a row
N_C0 = 5              # C0 = best capacity of the first 5 valid cycles


def read_discharge(path=RAW_PATH):
    """All discharge rows that have a capacity value (bad runs included)."""
    df = pd.read_csv(path)
    df["Capacity"] = pd.to_numeric(df["Capacity"], errors="coerce")
    dis = df[df["type"] == "discharge"].dropna(subset=["Capacity"])
    return dis.sort_values(["battery_id", "test_id"]).copy()


def find_eol(cycle, soh, eol_soh=EOL_SOH, n_in_row=N_IN_ROW):
    """First cycle where SOH is below eol_soh n_in_row times in a row.
    Returns nan if this never happens."""
    cycle = np.asarray(cycle)
    below = np.asarray(soh) < eol_soh
    for i in range(len(below) - n_in_row + 1):
        if below[i:i + n_in_row].all():
            return float(cycle[i])
    return np.nan


def add_soh_eol_rul(d):
    """d = valid discharge rows of ONE cell. Adds c0, soh, eol_cycle, rul."""
    d = d.copy()
    d["c0"] = d["Capacity"].iloc[:N_C0].max()
    d["soh"] = d["Capacity"] / d["c0"]
    d["eol_cycle"] = find_eol(d["cycle"], d["soh"])
    d["rul"] = d["eol_cycle"] - d["cycle"]
    return d


def load_cycles(path=RAW_PATH, cells=CELLS):
    """One row per cell per valid discharge cycle. cells=None means all cells."""
    dis = read_discharge(path)
    if cells is not None:
        dis = dis[dis["battery_id"].isin(cells)]
    dis = dis[dis["Capacity"] > MIN_VALID_CAP].copy()
    dis["cycle"] = dis.groupby("battery_id").cumcount() + 1

    out = [add_soh_eol_rul(d) for _, d in dis.groupby("battery_id")]
    cols = ["battery_id", "cycle", "test_id", "ambient_temperature",
            "Capacity", "c0", "soh", "eol_cycle", "rul"]
    return pd.concat(out)[cols].reset_index(drop=True)


if __name__ == "__main__":
    os.makedirs("results", exist_ok=True)
    cycles = load_cycles()
    cycles.to_csv("results/cycles.csv", index=False)
    print(cycles.groupby("battery_id").agg(
        n_cycles=("cycle", "max"), c0=("c0", "first"),
        eol_cycle=("eol_cycle", "first")))
    print("Saved: results/cycles.csv")