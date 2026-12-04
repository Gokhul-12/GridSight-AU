from __future__ import annotations

import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from gridsight.certified_model import ModelTask, lagged_features
from gridsight.live import AEMO_TIME

_SILVER_QUERY = """
    SELECT interval_end_utc, demand_mw, rrp_aud_mwh AS price_aud_mwh,
           quality_status = 'pass' AND json_array_length(quality_flags_json) = 0 AS usable
    FROM silver_dispatch_5m
    WHERE region = ? AND interval_end_utc <= ? AND updated_at_utc <= ?
    ORDER BY interval_end_utc DESC LIMIT ?
"""
_GOLD_QUERY = """
    SELECT interval_end_utc, demand_mw_mean AS demand_mw,
           is_complete = 1 AND source_interval_count = 6
               AND json_array_length(quality_flags_json) = 0 AS usable
    FROM gold_demand_30m
    WHERE region = ? AND interval_end_utc <= ? AND created_at_utc <= ?
    ORDER BY interval_end_utc DESC LIMIT ?
"""


def score_live(
    database: Path,
    model_path: Path,
    task: ModelTask,
    region: str = "VIC1",
    *,
    now: datetime | None = None,
) -> dict:
    """Score the next endpoint only when its latest complete history is available."""
    now = datetime.now(UTC) if now is None else now
    if now.utcoffset() is None:
        raise ValueError("Scoring time must be timezone-aware")
    now = now.astimezone(UTC)
    minutes = 30 if task == ModelTask.DEMAND else 5
    frequency = f"{minutes}min"
    expected_latest = pd.Timestamp(now).floor(frequency)
    target = expected_latest + pd.Timedelta(minutes=minutes)
    required = 7 * 24 * 60 // minutes
    region = region.upper()
    result = {
        "task": task.value,
        "region": region,
        "as_of_utc": now.isoformat(),
        "expected_latest_utc": expected_latest.isoformat(),
        "target_utc": target.isoformat(),
        "target_aemo": target.tz_convert(AEMO_TIME).isoformat(),
        "prediction": None,
    }
    query = _GOLD_QUERY if task == ModelTask.DEMAND else _SILVER_QUERY
    with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        frame = pd.read_sql_query(
            query, db, params=(region, expected_latest.isoformat(), now.isoformat(), required)
        ).iloc[::-1].reset_index(drop=True)
        target_observed = task == ModelTask.PRICE_RISK and db.execute(
            """
            SELECT 1 FROM silver_dispatch_5m
            WHERE region = ? AND interval_end_utc = ? AND updated_at_utc <= ?
              AND quality_status = 'pass' AND json_array_length(quality_flags_json) = 0
            """,
            (region, target.isoformat(), now.isoformat()),
        ).fetchone() is not None
    result["history_rows"] = len(frame)
    result["required_history_rows"] = required
    if frame.empty:
        status = "target_already_observed" if target_observed else "missing_input"
        return {**result, "status": status, "latest_input_utc": None}

    endpoints = pd.DatetimeIndex(pd.to_datetime(frame["interval_end_utc"], utc=True))
    latest = endpoints[-1]
    result["latest_input_utc"] = latest.isoformat()
    result["latest_input_age_seconds"] = (now - latest).total_seconds()
    if target_observed:
        return {**result, "status": "target_already_observed"}
    if latest != expected_latest:
        return {**result, "status": "stale_input"}
    expected = pd.date_range(end=expected_latest, periods=required, freq=frequency)
    if not endpoints.equals(expected):
        return {**result, "status": "incomplete_history"}

    columns = ["demand_mw"] if task == ModelTask.DEMAND else ["demand_mw", "price_aud_mwh"]
    if not frame["usable"].eq(1).all() or (
        not np.isfinite(frame[columns]).all().all() or not frame["demand_mw"].gt(0).all()
    ):
        return {**result, "status": "invalid_history"}

    bundle = joblib.load(model_path)
    model, metrics = bundle["model"], bundle["metrics"]
    if (
        metrics.get("task") != task.value
        or metrics.get("region") != region
        or metrics.get("horizon_minutes") != minutes
        or metrics.get("model_version") != "certified-backtest-v1"
    ):
        raise ValueError("Saved model does not match the live scoring task, region or horizon")
    frame["timestamp"] = endpoints.tz_convert(AEMO_TIME).tz_localize(None)
    frame.loc[len(frame), "timestamp"] = target.tz_convert(AEMO_TIME).tz_localize(None)
    features = lagged_features(frame, task).loc[[required], metrics["features"]]
    if task == ModelTask.DEMAND:
        demand = float(model.predict(features)[0])
        width = metrics["interval_half_width_mw"]
        prediction = {"demand_mw": demand, "lower_mw": demand - width, "upper_mw": demand + width}
    else:
        probability = float(model.predict_proba(features)[0, 1])
        threshold = metrics["decision_threshold"]
        prediction = {
            "spike_probability": probability,
            "alert": probability >= threshold,
            "decision_threshold": threshold,
            "spike_threshold_aud_mwh": metrics["spike_threshold_aud_mwh"],
        }
    return {
        **result,
        "status": "scored",
        "model_version": metrics["model_version"],
        "export_id": metrics["export_id"],
        "prediction": prediction,
    }
