import pandas as pd
CLEAN = ["B0005", "B0006", "B0007", "B0018"] #Batteries with clean, comparable data: all tested at 24 C under the same conditions
THRESHOLDS = [1.4, 1.45] #Main end-of-life rule (1.4 Ah) and a sensitivity check (1.45 Ah)

df = pd.read_csv("data/raw/metadata.csv")
df["Capacity"] = pd.to_numeric(df["Capacity"], errors="coerce")

dis = df[(df["type"] == "discharge") & (df["battery_id"].isin(CLEAN))]# Keep only discharge rows of the clean batteries (capacity is measured only in discharge)
dis = dis.dropna(subset=["Capacity"]).copy()
dis = dis.sort_values(["battery_id", "test_id"])# Number the discharge cycles 1, 2, 3, ... for each battery in time order
dis["cycle"] = dis.groupby("battery_id").cumcount() + 1

rows = []
for b, d in dis.groupby("battery_id"):
    row = {
        "battery_id": b,
        "n_cycles": len(d),
        "cap_first": round(d["Capacity"].iloc[0], 3),
        "cap_last": round(d["Capacity"].iloc[-1], 3),
    }
    for t in THRESHOLDS:
        below = d[d["Capacity"] <= t]# End of life = first cycle where capacity is at or below the threshold
        row[f"eol_{t}"] = below["cycle"].iloc[0] if len(below) else float("nan")# NaN means the battery never reached the threshold (censored)

    rows.append(row)

summary = pd.DataFrame(rows)
print(summary.to_string(index=False))

# Save the per-cycle table (used later for features) and the EOL summary

dis[["battery_id", "cycle", "test_id", "ambient_temperature", "Capacity"]].to_csv("results/cycles.csv", index=False)
summary.to_csv("results/eol.csv", index=False)
print("Saved: results/cycles.csv and results/eol.csv")