from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, mean_absolute_error

from gridsight.certified_model import ModelTask, lagged_features, load_certified_series


def replay_availability(
    dataset_dir: Path,
    model_path: Path,
    task: ModelTask,
    extra_delay_intervals: int = 1,
) -> dict:
    """Score the saved model on the same holdout under two availability assumptions."""
    if extra_delay_intervals < 1:
        raise ValueError("Replay requires at least one extra interval of delay")
    frame, lineage = load_certified_series(dataset_dir, task)
    bundle = joblib.load(model_path)
    model, metrics = bundle["model"], bundle["metrics"]
    if (
        metrics["task"] != task.value
        or metrics["model_version"] != "certified-backtest-v1"
        or any(metrics.get(key) != value for key, value in lineage.items())
    ):
        raise ValueError("Saved model does not match the task or certified export")

    split = metrics["splits"]["test"]
    on_holdout = frame["timestamp"].between(
        pd.Timestamp(split["first_endpoint_aemo"]), pd.Timestamp(split["last_endpoint_aemo"])
    )
    holdout = frame.loc[on_holdout]
    if holdout.empty or len(holdout) != split["rows"]:
        raise ValueError("Certified export does not match the saved holdout")
    scenarios = []
    for delay in (0, extra_delay_intervals):
        features = lagged_features(frame, task, delay)
        if not holdout.index.isin(features.index).all():
            raise ValueError("Insufficient observation history for the requested delay")
        features = features.loc[holdout.index, metrics["features"]]
        if task == ModelTask.DEMAND:
            predicted = model.predict(features)
            errors = np.abs(holdout["demand_mw"] - predicted)
            scores = {
                "mae_mw": float(errors.mean()),
                "interval_coverage": float((errors <= metrics["interval_half_width_mw"]).mean()),
                "persistence_mae_mw": float(
                    mean_absolute_error(holdout["demand_mw"], features["demand_mw_lag_1"])
                ),
            }
        else:
            scores = _price_scores(model, metrics, holdout, features)
        scenarios.append(
            {
                "extra_delay_intervals": delay,
                "latest_observation_minutes_before_target": (
                    (delay + 1) * metrics["horizon_minutes"]
                ),
                **scores,
            }
        )
    return {
        **lineage,
        "task": task.value,
        "model_version": metrics["model_version"],
        "holdout": split,
        "scenarios": scenarios,
    }


def _price_scores(model, metrics, holdout, features):
    actual = holdout["price_aud_mwh"].ge(metrics["spike_threshold_aud_mwh"])
    probability = model.predict_proba(features)[:, 1]
    alerts = probability >= metrics["decision_threshold"]
    caught = int((actual & alerts).sum())
    alert_count = int(alerts.sum())
    spikes = int(actual.sum())
    return {
        "spike_threshold_aud_mwh": metrics["spike_threshold_aud_mwh"],
        "decision_threshold": metrics["decision_threshold"],
        "average_precision": float(average_precision_score(actual, probability)),
        "alerts": alert_count,
        "spikes": spikes,
        "spikes_caught": caught,
        "precision": caught / alert_count if alert_count else None,
        "recall": caught / spikes if spikes else None,
    }
