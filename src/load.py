import numpy as np
import pandas as pd
CELLS = ["B0005", "B0006", "B0007", "B0018"]

MIN_VALID_CAP = 0.5  
EOL_SOH = 0.8        
N_IN_ROW = 3         


def load_cycles(path="data/raw/metadata.csv", cells=CELLS):
    df = pd.read_csv(path)
    df["Capacity"] = pd.to_numeric(df["Capacity"], errors="coerce")

    dis = df[(df["type"] == "discharge") & (df["battery_id"].isin(cells))]
    dis = dis.dropna(subset=["Capacity"])
    dis = dis[dis["Capacity"] > MIN_VALID_CAP].copy()
    dis = dis.sort_values(["battery_id", "test_id"])

    dis["cycle"] = dis.groupby("battery_id").cumcount() + 1

    out = []
    for b, d in dis.groupby("battery_id"):
        d = d.copy()
        c0 = d["Capacity"].iloc[:5].max()
        d["c0"] = c0
        d["soh"] = d["Capacity"] / c0
        below = (d["soh"] < EOL_SOH).to_numpy()
        eol = np.nan
        for i in range(len(below) - N_IN_ROW + 1):
            if below[i:i + N_IN_ROW].all():
                eol = d["cycle"].iloc[i]
                break

        d["eol_cycle"] = eol
        d["rul"] = eol - d["cycle"]
        out.append(d)

    cols = ["battery_id", "cycle", "test_id", "ambient_temperature",
            "Capacity", "c0", "soh", "eol_cycle", "rul"]
    return pd.concat(out)[cols].reset_index(drop=True)


if __name__ == "__main__":
    cycles = load_cycles()
    cycles.to_csv("results/cycles.csv", index=False)
    print(cycles.groupby("battery_id").agg(
        n_cycles=("cycle", "max"), c0=("c0", "first"), eol_cycle=("eol_cycle", "first")))
    print("Saved: results/cycles.csv")