from __future__ import annotations

import hashlib
import io
import json
import tempfile
from enum import Enum
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import (
    average_precision_score,
    mean_absolute_error,
    mean_squared_error,
    precision_recall_curve,
    precision_score,
    recall_score,
)


class ModelTask(str, Enum):
    DEMAND = "demand"
    PRICE_RISK = "price-risk"


def load_certified_series(root: Path, task: ModelTask) -> tuple[pd.DataFrame, dict]:
    metadata_bytes = (root / "metadata.json").read_bytes()
    metadata = json.loads(metadata_bytes)
    if metadata["quality_status"] != "pass":
        raise ValueError("Training requires a passing dataset export")
    name = "demand_30m" if task == ModelTask.DEMAND else "price_risk_5m"
    dataset = metadata["datasets"][name]
    content = (root / f"{name}.csv").read_bytes()
    if hashlib.sha256(content).hexdigest() != dataset["sha256"]:
        raise ValueError(f"Checksum mismatch for {name}")
    frame = pd.read_csv(io.BytesIO(content))
    if list(frame.columns) != dataset["columns"] or len(frame) != dataset["rows"]:
        raise ValueError(f"Schema or row-count mismatch for {name}")
    utc = pd.to_datetime(frame["interval_end_utc"], utc=True)
    local = pd.to_datetime(frame["timestamp"])
    expected_local = (utc + pd.Timedelta(hours=10)).dt.tz_localize(None)
    step = pd.Timedelta(minutes=30 if task == ModelTask.DEMAND else 5)
    if (
        len(frame) == 0
        or not frame["region"].eq(metadata["region"]).all()
        or not local.eq(expected_local).all()
        or not utc.diff().iloc[1:].eq(step).all()
    ):
        raise ValueError(f"Invalid region, timestamp or interval sequence for {name}")
    columns = ["demand_mw"]
    if task == ModelTask.PRICE_RISK:
        columns.append("price_aud_mwh")
    if not np.isfinite(frame[columns]).all().all() or not frame["demand_mw"].gt(0).all():
        raise ValueError(f"Invalid numeric observations for {name}")
    frame["timestamp"] = local
    lineage = {
        "dataset_version": metadata["dataset_version"],
        "export_id": hashlib.sha256(metadata_bytes).hexdigest()[:32],
        "contract_version": metadata["contract_version"],
        "quality_run_id": metadata["quality_run_id"],
        "region": metadata["region"],
        "input_sha256": dataset["sha256"],
    }
    return frame, lineage


def lagged_features(
    frame: pd.DataFrame, task: ModelTask, extra_delay_intervals: int = 0
) -> pd.DataFrame:
    """Build features with an optional delay on the observed measurement history."""
    if extra_delay_intervals < 0:
        raise ValueError("Availability delay must be non-negative")
    per_day = 48 if task == ModelTask.DEMAND else 288
    time = frame["timestamp"].dt
    hour = time.hour + time.minute / 60
    features = pd.DataFrame(
        {
            "hour_sin": np.sin(2 * np.pi * hour / 24),
            "hour_cos": np.cos(2 * np.pi * hour / 24),
            "day_of_week": time.day_of_week,
        },
        index=frame.index,
    )
    columns = ["demand_mw"]
    if task == ModelTask.PRICE_RISK:
        columns.append("price_aud_mwh")
    for column in columns:
        series = frame[column].shift(extra_delay_intervals)
        for lag in (1, 2, per_day, per_day * 7):
            features[f"{column}_lag_{lag}"] = series.shift(lag)
        features[f"{column}_prior_hour_mean"] = series.shift(1).rolling(per_day // 24).mean()
    return features.dropna()


def _demand_backtest(x_train, x_cal, x_test, target):
    model = HistGradientBoostingRegressor(random_state=42, early_stopping=False, max_iter=150)
    model.fit(x_train, target.loc[x_train.index])
    errors = abs(target.loc[x_cal.index] - model.predict(x_cal))
    width = float(np.quantile(errors, 0.9))
    actual = target.loc[x_test.index]
    prediction = model.predict(x_test)
    lower, upper = prediction - width, prediction + width
    persistence = x_test["demand_mw_lag_1"]
    daily = x_test["demand_mw_lag_48"]
    metrics = {
        "mae_mw": float(mean_absolute_error(actual, prediction)),
        "rmse_mw": float(mean_squared_error(actual, prediction) ** 0.5),
        "persistence_mae_mw": float(mean_absolute_error(actual, persistence)),
        "daily_baseline_mae_mw": float(mean_absolute_error(actual, daily)),
        "empirical_90_interval_coverage": float(((actual >= lower) & (actual <= upper)).mean()),
        "interval_half_width_mw": width,
    }
    return model, metrics, {
        "actual_mw": actual, "predicted_mw": prediction, "lower_mw": lower, "upper_mw": upper,
        "persistence_mw": persistence, "daily_baseline_mw": daily,
    }


def _price_backtest(x_train, x_cal, x_test, target, spike_threshold):
    labels = target.ge(spike_threshold)
    for name, partition in (("training", x_train), ("calibration", x_cal), ("test", x_test)):
        if labels.loc[partition.index].nunique() != 2:
            raise ValueError(f"Price-risk {name} period needs both spike and non-spike intervals")
    model = HistGradientBoostingClassifier(random_state=42, early_stopping=False, max_iter=150)
    model.fit(x_train, labels.loc[x_train.index])
    precision, recall, thresholds = precision_recall_curve(
        labels.loc[x_cal.index], model.predict_proba(x_cal)[:, 1]
    )
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    threshold = float(thresholds[np.argmax(f1)])
    probability = model.predict_proba(x_test)[:, 1]
    alerts = probability >= threshold
    actual = labels.loc[x_test.index]
    persistence = x_test["price_aud_mwh_lag_1"].ge(spike_threshold)
    metrics = {
        "spike_threshold_aud_mwh": spike_threshold,
        "decision_threshold": threshold,
        "test_spikes": int(actual.sum()),
        "test_spike_rate": float(actual.mean()),
        "average_precision": float(average_precision_score(actual, probability)),
        "persistence_average_precision": float(average_precision_score(actual, persistence)),
        "precision": float(precision_score(actual, alerts, zero_division=0)),
        "recall": float(recall_score(actual, alerts, zero_division=0)),
        "alerts": int(alerts.sum()),
    }
    return model, metrics, {
        "actual_price_aud_mwh": target.loc[x_test.index], "actual_spike": actual,
        "spike_probability": probability, "alert": alerts, "persistence_alert": persistence,
    }


def train_certified(
    dataset_dir: Path,
    output_dir: Path,
    task: ModelTask,
    calibration_after: str = "2025-07-01",
    test_after: str = "2025-10-01",
    spike_threshold: float = 300.0,
) -> dict:
    """Fit on earlier endpoints, calibrate on the next block, then evaluate once on the holdout."""
    if output_dir.exists():
        raise FileExistsError(f"Choose a new run directory. Already exists: {output_dir}")
    frame, lineage = load_certified_series(dataset_dir, task)
    features = lagged_features(frame, task)
    timestamps = frame.loc[features.index, "timestamp"]
    calibration_cut, test_cut = pd.Timestamp(calibration_after), pd.Timestamp(test_after)
    if calibration_cut >= test_cut or not np.isfinite(spike_threshold):
        raise ValueError("Use ordered split boundaries and a finite price threshold")
    x_train = features[timestamps <= calibration_cut]
    x_cal = features[(timestamps > calibration_cut) & (timestamps <= test_cut)]
    x_test = features[timestamps > test_cut]
    partitions = {"train": x_train, "calibration": x_cal, "test": x_test}
    if any(partition.empty for partition in partitions.values()):
        raise ValueError("Train, calibration and test periods must all contain usable rows")
    if task == ModelTask.DEMAND:
        model, scores, values = _demand_backtest(x_train, x_cal, x_test, frame["demand_mw"])
    else:
        model, scores, values = _price_backtest(
            x_train, x_cal, x_test, frame["price_aud_mwh"], spike_threshold
        )
    predictions = frame.loc[x_test.index, ["interval_end_utc", "interval_end_aemo", "region"]].copy()
    for name, value in values.items():
        predictions[name] = value
    metrics = {
        **lineage,
        "model_version": "certified-backtest-v1",
        "task": task.value,
        "horizon_minutes": 30 if task == ModelTask.DEMAND else 5,
        "features": list(features.columns),
        "splits": {
            name: {
                "rows": len(partition),
                "first_endpoint_aemo": str(timestamps.loc[partition.index[0]]),
                "last_endpoint_aemo": str(timestamps.loc[partition.index[-1]]),
            }
            for name, partition in partitions.items()
        },
        **scores,
    }
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output_dir.parent) as staging:
        bundle = Path(staging) / "run"
        bundle.mkdir()
        predictions.to_csv(bundle / "predictions.csv", index=False)
        (bundle / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
        joblib.dump({"model": model, "metrics": metrics}, bundle / "model.joblib")
        bundle.rename(output_dir)
    return metrics
