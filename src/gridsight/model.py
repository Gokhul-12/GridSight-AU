from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    precision_score,
    recall_score,
)

from gridsight.data import validate_market_data
from gridsight.features import DEMAND_FEATURES, build_features


@dataclass
class TrainingMetrics:
    region: str
    train_rows: int
    calibration_rows: int
    test_rows: int
    test_start: str
    demand_mae_mw: float
    demand_rmse_mw: float
    demand_mape_pct: float
    interval_coverage_pct: float
    spike_threshold_aud_mwh: float
    spike_decision_threshold: float
    spike_events_test: int
    spike_average_precision: float | None
    spike_precision: float
    spike_recall: float


def train_and_evaluate(
    frame: pd.DataFrame,
    region: str,
    output_dir: str | Path = "artifacts",
    test_fraction: float = 0.2,
    spike_threshold: float = 300.0,
) -> TrainingMetrics:
    data = validate_market_data(frame)
    data = data[data["region"] == region.upper()].copy()
    if len(data) < 1_000:
        raise ValueError("At least 1,000 intervals are required for a credible chronological split")

    featured = build_features(data)
    split = int(len(featured) * (1 - test_fraction))
    development, test = featured.iloc[:split], featured.iloc[split:]
    calibration_split = int(len(development) * 0.8)
    train = development.iloc[:calibration_split]
    calibration = development.iloc[calibration_split:]
    if train.empty or calibration.empty or test.empty:
        raise ValueError("Chronological train/test split produced an empty partition")

    x_train = train[DEMAND_FEATURES]
    x_calibration = calibration[DEMAND_FEATURES]
    x_test = test[DEMAND_FEATURES]
    demand_model = HistGradientBoostingRegressor(
        learning_rate=0.06, max_iter=250, max_leaf_nodes=31, l2_regularization=0.2
    )
    demand_model.fit(x_train, train["demand_mw"])
    demand_prediction = demand_model.predict(x_test)

    calibration_residual = (
        calibration["demand_mw"].to_numpy() - demand_model.predict(x_calibration)
    )
    interval_half_width = float(np.quantile(np.abs(calibration_residual), 0.90))
    lower = demand_prediction - interval_half_width
    upper = demand_prediction + interval_half_width

    spike_train = (train["price_aud_mwh"] >= spike_threshold).astype(int)
    if spike_train.nunique() < 2:
        raise ValueError("Training data has no price-spike examples; lower the threshold or add data")
    spike_model = HistGradientBoostingClassifier(
        learning_rate=0.06, max_iter=200, max_leaf_nodes=15, l2_regularization=0.3
    )
    spike_model.fit(x_train, spike_train)
    spike_calibration_actual = (
        calibration["price_aud_mwh"] >= spike_threshold
    ).astype(int).to_numpy()
    spike_calibration_probability = spike_model.predict_proba(x_calibration)[:, 1]
    candidate_thresholds = np.linspace(0.01, 0.50, 100)
    decision_threshold = float(
        max(
            candidate_thresholds,
            key=lambda threshold: f1_score(
                spike_calibration_actual,
                spike_calibration_probability >= threshold,
                zero_division=0,
            ),
        )
    )
    spike_probability = spike_model.predict_proba(x_test)[:, 1]
    spike_actual = (test["price_aud_mwh"] >= spike_threshold).astype(int).to_numpy()
    spike_prediction = (spike_probability >= decision_threshold).astype(int)

    if spike_actual.sum() > 0:
        average_precision = float(average_precision_score(spike_actual, spike_probability))
    else:
        average_precision = None

    predictions = test[["timestamp", "region", "demand_mw", "price_aud_mwh"]].copy()
    predictions["demand_prediction_mw"] = demand_prediction
    predictions["demand_lower_90_mw"] = lower
    predictions["demand_upper_90_mw"] = upper
    predictions["price_spike_actual"] = spike_actual
    predictions["price_spike_probability"] = spike_probability

    metrics = TrainingMetrics(
        region=region.upper(),
        train_rows=len(train),
        calibration_rows=len(calibration),
        test_rows=len(test),
        test_start=str(test["timestamp"].iloc[0]),
        demand_mae_mw=float(mean_absolute_error(test["demand_mw"], demand_prediction)),
        demand_rmse_mw=float(mean_squared_error(test["demand_mw"], demand_prediction) ** 0.5),
        demand_mape_pct=float(
            100 * mean_absolute_percentage_error(test["demand_mw"], demand_prediction)
        ),
        interval_coverage_pct=float(
            100 * np.mean((test["demand_mw"].to_numpy() >= lower) & (test["demand_mw"].to_numpy() <= upper))
        ),
        spike_threshold_aud_mwh=spike_threshold,
        spike_decision_threshold=decision_threshold,
        spike_events_test=int(spike_actual.sum()),
        spike_average_precision=average_precision,
        spike_precision=float(precision_score(spike_actual, spike_prediction, zero_division=0)),
        spike_recall=float(recall_score(spike_actual, spike_prediction, zero_division=0)),
    )

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(destination / "predictions.csv", index=False)
    (destination / "metrics.json").write_text(json.dumps(asdict(metrics), indent=2))
    joblib.dump(
        {
            "demand_model": demand_model,
            "spike_model": spike_model,
            "features": DEMAND_FEATURES,
            "interval_half_width_mw": interval_half_width,
            "spike_threshold_aud_mwh": spike_threshold,
            "spike_decision_threshold": decision_threshold,
            "region": region.upper(),
        },
        destination / "models.joblib",
    )
    return metrics

