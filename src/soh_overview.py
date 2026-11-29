import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  
import matplotlib.pyplot as plt

MIN_VALID_CAP = 0.5   
MIN_CLEAN_CYCLES = 40  
EOL_SOH = 0.8          
N_IN_ROW = 3           

df = pd.read_csv("data/raw/metadata.csv")
df["Capacity"] = pd.to_numeric(df["Capacity"], errors="coerce")

dis = df[df["type"] == "discharge"].dropna(subset=["Capacity"]).copy()
dis = dis.sort_values(["battery_id", "test_id"])
dis["cycle"] = dis.groupby("battery_id").cumcount() + 1

dis["valid"] = dis["Capacity"] > MIN_VALID_CAP
valid = dis[dis["valid"]].copy()

rows = []
soh_by_cell = {}
for b, d in valid.groupby("battery_id"):
    d = d.sort_values("cycle")
    c0 = d["Capacity"].iloc[:5].max()
    soh = d["Capacity"] / c0
    soh_by_cell[b] = (d["cycle"].to_numpy(), soh.to_numpy())

    below = (soh < EOL_SOH).to_numpy()
    eol = np.nan
    for i in range(len(below) - N_IN_ROW + 1):
        if below[i:i + N_IN_ROW].all():
            eol = d["cycle"].iloc[i]
            break

    n_all = (dis["battery_id"] == b).sum()
    rows.append({
        "battery_id": b,
        "temp_C": d["ambient_temperature"].iloc[0],
        "n_cycles_total": n_all,
        "n_valid": len(d),
        "C0": round(c0, 3),
        "min_soh": round(soh.min(), 3),
        "eol_cycle": eol,
        "reaches_80": not np.isnan(eol),
        "usable": (len(d) >= MIN_CLEAN_CYCLES) and (not np.isnan(eol)),
    })

summary = pd.DataFrame(rows)
print(summary.to_string(index=False))
print("\nUsable cells (>= 40 valid cycles and reach 80% SOH):")
print(summary[summary["usable"]]["battery_id"].tolist())
summary.to_csv("results/soh_cells.csv", index=False)

cells = sorted(soh_by_cell)
fig, axes = plt.subplots(6, 6, figsize=(16, 14), sharey=True)
for ax, b in zip(axes.ravel(), cells):
    x, y = soh_by_cell[b]
    ax.plot(x, y, lw=1)
    ax.axhline(EOL_SOH, color="red", lw=0.8, ls="--")
    ax.set_title(b, fontsize=9)
for ax in axes.ravel()[len(cells):]:
    ax.axis("off")
fig.supxlabel("Cycle")
fig.supylabel("SOH = capacity / C0")
plt.tight_layout()
plt.savefig("results/fig_soh_all_cells.png", dpi=150)
print("Saved: results/soh_cells.csv and results/fig_soh_all_cells.png")