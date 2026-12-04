import numpy as np
import pandas as pd

from src.signal import hampel, filter_cycles


def smooth_curve(n=50):
    """A clean falling SOH curve with no noise."""
    return np.linspace(1.0, 0.8, n)


def test_injected_spike_is_removed():
    clean = smooth_curve()
    noisy = clean.copy()
    noisy[25] += 0.3                      # inject a spike
    filtered = hampel(noisy)
    assert abs(filtered[25] - clean[25]) < 0.01


def test_clean_series_is_unchanged():
    clean = smooth_curve()
    assert np.allclose(hampel(clean), clean)


def test_only_the_spike_is_changed():
    clean = smooth_curve()
    noisy = clean.copy()
    noisy[25] += 0.3
    filtered = hampel(noisy)
    changed = np.where(filtered != noisy)[0]
    assert list(changed) == [25]


def test_filter_cycles_keeps_cells_apart():
    n = 30
    base = np.linspace(1.0, 0.85, n)
    a = base.copy()
    a[15] += 0.3                          # spike only in cell A
    df = pd.DataFrame({
        "battery_id": ["A"] * n + ["B"] * n,
        "cycle": list(range(1, n + 1)) * 2,
        "soh": np.concatenate([a, base]),
    })
    out = filter_cycles(df)
    assert "soh_f" in out.columns
    assert len(out) == len(df)
    assert abs(out["soh_f"].iloc[15] - base[15]) < 0.01     # spike gone in A
    assert np.allclose(out["soh_f"].iloc[n:], base)         # B unchanged