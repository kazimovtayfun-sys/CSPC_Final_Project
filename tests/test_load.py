import numpy as np
import pandas as pd
import pytest

from src.load import find_eol, add_soh_eol_rul, load_cycles, CELLS


def make_cell(capacities):
    """A fake cell with the given capacities."""
    return pd.DataFrame({
        "battery_id": "TEST",
        "cycle": np.arange(1, len(capacities) + 1),
        "Capacity": capacities,
    })


# first 5 cycles are 1.0 (so C0 = 1.0), then the capacity falls
TOY = [1.0] * 5 + [0.9, 0.85, 0.79, 0.78, 0.77, 0.76]


def test_soh_starts_at_one():
    d = add_soh_eol_rul(make_cell(TOY))
    assert d["soh"].iloc[0] == pytest.approx(1.0)


def test_eol_on_toy_series():
    d = add_soh_eol_rul(make_cell(TOY))
    # cycles 8, 9, 10 are below 0.8, so the end of life is cycle 8
    assert d["eol_cycle"].iloc[0] == 8


def test_rul_is_zero_at_eol():
    d = add_soh_eol_rul(make_cell(TOY))
    assert d["rul"].iloc[7] == 0      # cycle 8
    assert d["rul"].iloc[0] == 7      # cycle 1


def test_no_eol_when_dip_is_short():
    # one low value is not enough, we need 3 in a row
    soh = [1, 1, 1, 1, 1, 0.7, 0.9, 0.9, 0.9]
    assert np.isnan(find_eol(range(1, 10), soh))


def test_real_data_cells_and_cycles():
    cycles = load_cycles()
    assert set(cycles["battery_id"]) == set(CELLS)
    assert (cycles["Capacity"] > 0.5).all()
    assert (cycles.groupby("battery_id")["cycle"].min() == 1).all()
    assert cycles.groupby("battery_id")["eol_cycle"].first().notna().all()
