import numpy as np
import pandas as pd

from src.features import build_features, features_for, find_eol


def make_battery(capacities, name="B1"):
    return pd.DataFrame(
        {
            "battery_id": name,
            "cycle": range(1, len(capacities) + 1),
            "capacity": capacities,
            "ambient_temperature": 24,
        }
    )


def test_slope_of_straight_line():
    caps = [2.0 - 0.01 * i for i in range(30)]
    row = features_for(make_battery(caps), 20)
    assert np.isclose(row["slope"], -0.01)
    assert np.isclose(row["curvature"], 0.0, atol=1e-9)


def test_drop_uses_first_and_last_of_window():
    caps = [2.0, 1.9, 1.8, 1.7, 1.0, 0.5]
    row = features_for(make_battery(caps), 4)
    assert np.isclose(row["drop"], 0.3)


def test_only_first_n_cycles_are_used():
    a = make_battery([2.0 - 0.01 * i for i in range(30)])
    b = a.copy()
    b.loc[b["cycle"] > 20, "capacity"] = 0.1  
    assert features_for(a, 20) == features_for(b, 20)


def test_short_battery_is_skipped():
    assert features_for(make_battery([2.0] * 10), 20) is None


def test_find_eol():
    assert find_eol(make_battery([2.0, 1.6, 1.4, 1.3])) == 3
    assert np.isnan(find_eol(make_battery([2.0, 1.9])))


def test_build_features_has_one_row_per_battery_per_n():
    caps = [2.0 - 0.005 * i for i in range(100)]
    cycles = pd.concat([make_battery(caps, "B1"), make_battery(caps, "B2")])
    out = build_features(cycles, n_values=[20, 30])
    assert len(out) == 4
    assert set(out["battery_id"]) == {"B1", "B2"}