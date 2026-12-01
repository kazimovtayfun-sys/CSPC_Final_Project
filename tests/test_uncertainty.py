

def test_linear_fade_interval_coverage_on_simulated_batteries(tmp_path):
    import numpy as np
    import pandas as pd

    from src.uncertainty import build_intervals

    rng = np.random.default_rng(7301)
    n_batteries = 120
    cutoff = 40
    cycle = np.arange(1, cutoff + 1)
    cycle_tables = []
    forecasts = []

    for index in range(n_batteries):
        battery = f"sim_{index:03d}"
        # The latent curve crosses 0.80 between two integer cycles.
        crossing = rng.uniform(75, 110)
        slope = 0.20 / crossing
        true_eol = int(np.floor(crossing)) + 1
        observed = 1.0 - slope * cycle + rng.normal(0, 0.008, size=cutoff)

        cycle_tables.append(pd.DataFrame({
            "battery_id": battery,
            "cycle": cycle,
            "Capacity": observed,
            "c0": 1.0,
            "soh": observed,
            "eol_cycle": true_eol,
        }))
        forecasts.append({
            "battery_id": battery,
            "n_cycles": cutoff,
            "model": "linear",
            "eol_cycle": true_eol,
            "predicted_eol": np.nan,
        })

    pd.concat(cycle_tables, ignore_index=True).to_csv(
        tmp_path / "cycles.csv", index=False
    )
    fit = pd.DataFrame(forecasts)
    fit.to_csv(tmp_path / "fit_predictions.csv", index=False)

    # This simulation exercises the linear fade method only.
    for source in ("arps", "ml"):
        fit.iloc[:0].to_csv(tmp_path / f"{source}_predictions.csv", index=False)
    pd.DataFrame(columns=["battery_id", "n_cycles", "eol_cycle"]).to_csv(
        tmp_path / "features.csv", index=False
    )

    result = build_intervals(tmp_path, n_bootstrap=300, seed=901)
    assert len(result) == n_batteries
    assert result["battery_id"].nunique() == n_batteries
    assert np.isfinite(result[["lower_90", "upper_90"]].to_numpy()).all()

    # Score the bounds independently against the known generating values.
    truth = fit.set_index("battery_id").loc[result["battery_id"], "eol_cycle"].to_numpy()
    hits = (result["lower_90"].to_numpy() <= truth) & (
        truth <= result["upper_90"].to_numpy()
    )
    coverage = hits.mean()

    np.testing.assert_array_equal(result["covered"].to_numpy(dtype=bool), hits)
    np.testing.assert_allclose(result["coverage_rate"].to_numpy(dtype=float), coverage)
    print(f"Simulated linear EOL coverage: {hits.sum()}/{n_batteries} ({coverage:.1%})")

    # Allow three Monte Carlo standard errors around the nominal 90% target.
    tolerance = 3 * np.sqrt(0.90 * 0.10 / n_batteries)
    assert abs(coverage - 0.90) <= tolerance, f"Observed coverage: {coverage:.1%}"
