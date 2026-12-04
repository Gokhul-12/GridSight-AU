from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import numpy as np
import pytest

from gridsight.certified_model import ModelTask
from gridsight.lake import connect_lake
from gridsight.live_scoring import score_live

END = datetime(2025, 2, 1, 10, tzinfo=UTC)


@pytest.mark.parametrize("task", list(ModelTask))
def test_live_score_uses_only_available_history(tmp_path, monkeypatch, task):
    db = tmp_path / "lake.sqlite"
    demand = task == ModelTask.DEMAND
    minutes = 30 if demand else 5
    count = 7 * 24 * 60 // minutes
    endpoints = [END - timedelta(minutes=minutes * (count - i - 1)) for i in range(count)]
    with connect_lake(db) as connection:
        if demand:
            connection.executemany(
                """
                INSERT INTO gold_demand_30m VALUES
                ('VIC1', ?, ?, 5000, 4900, 5100, 5050, 6, 1, 1, '[]', 'fixture', ?)
                """,
                [(t.isoformat(), t.isoformat(), t.isoformat()) for t in endpoints],
            )
        else:
            stamp = END.isoformat()
            connection.execute(
                """
                INSERT INTO bronze_reports VALUES
                ('fixture', 'fixture', ?, ?, ?, ?, 1, 'fixture', 'parsed', NULL, ?, ?)
                """,
                ("a" * 64, stamp, stamp, stamp, stamp, stamp),
            )
            connection.executemany(
                """
                INSERT INTO silver_dispatch_5m VALUES
                ('VIC1', ?, ?, 5000, -12, ?, 'fixture', 'pass', '[]', 'silver-v1', ?, ?)
                """,
                [(t.isoformat(),) * 5 for t in endpoints],
            )

    def predict(features):
        assert features["demand_mw_lag_1"].tolist() == [5000]
        return [5100]

    def predict_proba(features):
        assert features["price_aud_mwh_lag_1"].tolist() == [-12]
        return np.array([[0.2, 0.8]])

    def load(_path):
        assert not inputs_blocked
        return {
            "model": SimpleNamespace(predict=predict, predict_proba=predict_proba),
            "metrics": {
                "region": "VIC1", "task": task.value, "horizon_minutes": minutes,
                "features": ["demand_mw_lag_1" if demand else "price_aud_mwh_lag_1"],
                "model_version": "certified-backtest-v1", "export_id": "test",
                "interval_half_width_mw": 200, "spike_threshold_aud_mwh": 300,
                "decision_threshold": 0.5,
            },
        }

    monkeypatch.setattr("gridsight.live_scoring.joblib.load", load)
    inputs_blocked = False
    model = tmp_path / "model.joblib"
    result = score_live(db, model, task, now=END + timedelta(seconds=10))
    assert result["status"] == "scored"
    assert result["latest_input_age_seconds"] == 10
    assert result["target_utc"] == (END + timedelta(minutes=minutes)).isoformat()
    if demand:
        assert result["prediction"] == {"demand_mw": 5100, "lower_mw": 4900, "upper_mw": 5300}
    else:
        assert result["prediction"]["alert"] is True

    inputs_blocked = True
    result = score_live(db, model, task, now=END + timedelta(minutes=minutes))
    assert result["status"] == "stale_input"
    assert result["prediction"] is None
    table = "gold_demand_30m" if demand else "silver_dispatch_5m"
    with connect_lake(db) as connection:
        connection.execute(
            f"UPDATE {table} SET quality_flags_json = '[1]' WHERE interval_end_utc = ?",
            (endpoints[-2].isoformat(),),
        )
    assert score_live(db, model, task, now=END)["status"] == "invalid_history"
    with connect_lake(db) as connection:
        connection.execute(
            f"DELETE FROM {table} WHERE interval_end_utc = ?", (endpoints[-2].isoformat(),)
        )
    assert score_live(db, model, task, now=END)["status"] == "incomplete_history"
    assert score_live(db, model, task, region="NSW1", now=END)["status"] == "missing_input"
    if not demand:
        target = (END + timedelta(minutes=5)).isoformat()
        with connect_lake(db) as connection:
            connection.execute(
                """
                INSERT INTO silver_dispatch_5m
                SELECT region, ?, ?, demand_mw, rrp_aud_mwh, report_created_at_utc,
                       source_file, quality_status, quality_flags_json, transformation_version,
                       inserted_at_utc, updated_at_utc
                FROM silver_dispatch_5m WHERE interval_end_utc = ?
                """,
                (target, target, END.isoformat()),
            )
        result = score_live(db, model, task, now=END)
        assert result["status"] == "target_already_observed"
        assert result["prediction"] is None
