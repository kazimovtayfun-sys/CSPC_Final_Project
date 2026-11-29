"""Build results/features.csv: features from the first N cycles of each battery."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


N_VALUES = list(range(20, 90, 10))  # 20, 30, ..., 80
EOL_CAPACITY = 1.4  # Ah; used only if cycles.csv has no eol_cycle column


def find_eol(group: pd.DataFrame) -> float:
    """First cycle where capacity <= EOL_CAPACITY, or NaN if it never happens."""
    below = group[group["capacity"] <= EOL_CAPACITY].sort_values("cycle")
    return float(below["cycle"].iloc[0]) if len(below) else np.nan


def features_for(group: pd.DataFrame, n: int):
    """Features from the first n cycles of one battery. None if it has fewer than n cycles."""
    first = group.sort_values("cycle").head(n)
    if len(first) < n:
        return None

    x = first["cycle"].to_numpy(dtype=float)
    y = first["capacity"].to_numpy(dtype=float)

    row = {
        "n_cycles": n,
        "slope": np.polyfit(x, y, 1)[0],       # Ah per cycle (straight-line fit)
        "curvature": np.polyfit(x, y, 2)[0],   # x^2 coefficient (quadratic fit)
        "drop": y[0] - y[-1],                  # capacity lost between cycle 1 and cycle n
    }
    if "ambient_temperature" in first.columns:
        row["mean_temperature"] = first["ambient_temperature"].mean()
    if "mean_voltage" in first.columns:
        row["mean_voltage"] = first["mean_voltage"].mean()
    return row


def build_features(cycles: pd.DataFrame, n_values=N_VALUES) -> pd.DataFrame:
    """One row per battery per N."""
    cycles = cycles.copy()
    cycles.columns = [c.strip().lower() for c in cycles.columns]
    rows = []
    for battery, group in cycles.groupby("battery_id"):
        if "eol_cycle" in group.columns and group["eol_cycle"].notna().any():
            eol = float(group["eol_cycle"].dropna().iloc[0])
        else:
            eol = find_eol(group)
        for n in n_values:
            feats = features_for(group, n)
            if feats is None:
                continue
            rows.append({"battery_id": battery, "eol_cycle": eol, **feats})
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    features = build_features(pd.read_csv(args.input))
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    features.to_csv(args.output, index=False)
    print(f"Saved {len(features)} rows for {features['battery_id'].nunique()} batteries")


if __name__ == "__main__":
    main()
