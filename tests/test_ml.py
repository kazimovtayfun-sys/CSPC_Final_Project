from collections import Counter

import pandas as pd
from sklearn.pipeline import Pipeline

from src import ml


def test_each_model_holds_out_the_entire_battery(monkeypatch):
    batteries = {"A", "B", "C"}
    cutoffs = [20, 30]
    features = pd.DataFrame([
        {
            "battery_id": battery,
            "n_cycles": cutoff,
            "eol_cycle": 90 + i * 10,
            "slope": -0.001 * (i + 1),
            "curvature": 0.0001 * i,
            "drop": 0.001 * (i + 1) * cutoff,
            "mean_temperature": 25 + i,
        }
        for i, battery in enumerate(sorted(batteries))
        for cutoff in cutoffs
    ])

    original_fit = Pipeline.fit
    original_predict = Pipeline.predict
    training_rows = {}
    observed = Counter()

    def track_fit(pipeline, x, y, **kwargs):
        training_rows[pipeline] = features.loc[x.index]
        return original_fit(pipeline, x, y, **kwargs)

    def check_predict(pipeline, x, **kwargs):
        train = training_rows[pipeline]
        test = features.loc[x.index]

        assert len(test) == 1
        battery = test["battery_id"].iat[0]
        cutoff = test["n_cycles"].iat[0]

        assert set(train["battery_id"]) == batteries - {battery}
        assert set(train["n_cycles"]) == {cutoff}

        estimator = pipeline.steps[-1][1]
        observed[type(estimator).__name__, battery, cutoff] += 1
        return original_predict(pipeline, x, **kwargs)

    monkeypatch.setattr(Pipeline, "fit", track_fit)
    monkeypatch.setattr(Pipeline, "predict", check_predict)

    ml.build_predictions(features)

    expected = Counter(
        (model, battery, cutoff)
        for model in ["LinearRegression", "RandomForestRegressor"]
        for battery in batteries
        for cutoff in cutoffs
    )
    assert observed == expected