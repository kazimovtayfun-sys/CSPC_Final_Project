from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import make_pipeline


FEATURES = ["slope", "curvature", "drop", "mean_temperature"]
KEYS = ["battery_id", "n_cycles"]
OUTPUT_COLUMNS = [*KEYS, "model", "eol_cycle", "predicted_eol"]


def build_predictions(features):
    required = [*KEYS, "eol_cycle", *FEATURES]
    data = features.loc[:, required].copy()

    if data[KEYS].isna().any().any() or data.duplicated(KEYS).any():
        raise ValueError("Expected one feature row per battery and cutoff.")

    # Evaluate only batteries whose EOL was observed after the cutoff.
    data = data.dropna(subset=["eol_cycle"])
    data = data.loc[data["n_cycles"] < data["eol_cycle"]]
    rows = []

    for cutoff, group in data.groupby("n_cycles", sort=True):
        if group["battery_id"].nunique() < 2:
            continue

        x = group[FEATURES].replace([np.inf, -np.inf], np.nan)
        y = group["eol_cycle"]
        folds = LeaveOneGroupOut().split(x, y, groups=group["battery_id"])

        for train, test in folds:
            # Feature selection and imputation use only the training batteries.
            usable = x.iloc[train].notna().any()
            columns = usable.index[usable].tolist()
            if not columns:
                raise ValueError(f"No usable training features at N={cutoff}.")

            models = {
                "linear_regression": LinearRegression(),
                "random_forest": RandomForestRegressor(
                    n_estimators=300, random_state=42, n_jobs=-1
                ),
            }
            for name, estimator in models.items():
                model = make_pipeline(SimpleImputer(strategy="median"), estimator)
                model.fit(x.iloc[train][columns], y.iloc[train])
                predictions = model.predict(x.iloc[test][columns])

                for position, prediction in zip(test, predictions):
                    rows.append({
                        "battery_id": group["battery_id"].iloc[position],
                        "n_cycles": cutoff,
                        "model": name,
                        "eol_cycle": y.iloc[position],
                        "predicted_eol": float(prediction),
                    })

    if not rows:
        raise ValueError("No cutoff has two eligible batteries for validation.")

    return pd.DataFrame(rows, columns=OUTPUT_COLUMNS)


if __name__ == "__main__":
    features = pd.read_csv("results/features.csv")
    predictions = build_predictions(features)
    output = Path("results/ml_predictions.csv")
    predictions.to_csv(output, index=False)
    print(f"Saved {len(predictions)} predictions to {output}")