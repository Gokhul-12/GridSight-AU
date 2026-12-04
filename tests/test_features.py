import pandas as pd

from gridsight.aemo import aggregate_dispatch_intervals
from gridsight.data import generate_demo_data, validate_market_data
from gridsight.features import build_features


def test_lag_features_do_not_use_current_target() -> None:
    raw = generate_demo_data(periods=1_000)
    featured = build_features(raw)
    first = featured.iloc[0]
    source = raw.set_index("timestamp")
    previous_timestamp = pd.Timestamp(first["timestamp"]) - pd.Timedelta(minutes=30)
    assert first["demand_lag_1"] == source.loc[previous_timestamp, "demand_mw"]


def test_validation_rejects_duplicate_intervals() -> None:
    raw = generate_demo_data(periods=500)
    duplicate = pd.concat([raw, raw.iloc[[0]]], ignore_index=True)
    try:
        validate_market_data(duplicate)
    except ValueError as exc:
        assert "Duplicate" in str(exc)
    else:
        raise AssertionError("Expected duplicate intervals to be rejected")


def test_dispatch_data_is_aggregated_to_half_hour_intervals() -> None:
    raw = pd.DataFrame(
        {
            "timestamp": pd.date_range("2026-01-01 00:05", periods=12, freq="5min"),
            "region": "VIC1",
            "demand_mw": range(1, 13),
            "price_aud_mwh": range(101, 113),
        }
    )
    result = aggregate_dispatch_intervals(raw)
    assert len(result) == 2
    assert list(result["timestamp"]) == [
        pd.Timestamp("2026-01-01 00:30"),
        pd.Timestamp("2026-01-01 01:00"),
    ]
    assert result.iloc[0]["demand_mw"] == 3.5
    assert result.iloc[1]["price_aud_mwh"] == 109.5
    assert (result["source_interval_count"] == 6).all()

