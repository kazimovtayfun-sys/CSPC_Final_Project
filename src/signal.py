import os
import numpy as np
import pandas as pd

from src.load import load_cycles


def hampel(x, window=7, n_sigmas=3.0):
    """Replace spikes by the local median (Hampel filter).
    x: 1D array. window: how many points we look at around each point."""
    x = np.asarray(x, dtype=float)
    half = window // 2
    out = x.copy()
    for i in range(len(x)):
        lo, hi = max(0, i - half), min(len(x), i + half + 1)
        w = x[lo:hi]
        med = np.median(w)
        mad = 1.4826 * np.median(np.abs(w - med))   # typical size of the noise
        if np.abs(x[i] - med) > n_sigmas * mad:
            out[i] = med
    return out


def filter_cycles(cycles, window=7, n_sigmas=3.0):
    """Adds the column soh_f (filtered SOH), one cell at a time."""
    out = cycles.copy()
    out["soh_f"] = out.groupby("battery_id")["soh"].transform(
        lambda s: pd.Series(hampel(s.to_numpy(), window, n_sigmas), index=s.index))
    return out


if __name__ == "__main__":
    os.makedirs("results", exist_ok=True)
    f = filter_cycles(load_cycles())
    f.to_csv("results/cycles_filtered.csv", index=False)
    changed = (f["soh"] != f["soh_f"]).groupby(f["battery_id"]).sum()
    print("Points changed by the filter, per cell:")
    print(changed)
    print("Saved: results/cycles_filtered.csv")
