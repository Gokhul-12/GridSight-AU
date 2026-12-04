import pandas as pd
import pytest

from gridsight.aemo import aggregate_dispatch_intervals, merge_dispatch_tables


def raw_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    timestamps = pd.date_range("2025-01-01 00:05", periods=6, freq="5min")
    demand = pd.DataFrame(
        {
            "SETTLEMENTDATE": list(timestamps) * 2,
            "REGIONID": ["VIC1"] * 6 + ["NSW1"] * 6,
            "INTERVENTION": ["0"] * 12,
            "TOTALDEMAND": range(5000, 5012),
        }
    )
    price = pd.DataFrame(
        {
            "SETTLEMENTDATE": list(timestamps) * 2,
            "REGIONID": ["VIC1"] * 6 + ["NSW1"] * 6,
            "INTERVENTION": ["0"] * 12,
            "RRP": range(100, 112),
        }
    )
    return demand, price


def test_merge_filters_region_and_creates_canonical_times() -> None:
    demand, price = raw_tables()
    result = merge_dispatch_tables(demand, price, "vic1")

    assert len(result) == 6
    assert set(result["region"]) == {"VIC1"}
    assert result.iloc[0]["interval_end_aemo"] == "2025-01-01T00:05:00+10:00"
    assert result.iloc[0]["interval_end_utc"] == "2024-12-31T14:05:00+00:00"
    assert result.iloc[-1]["demand_mw"] == 5005
    assert result.iloc[-1]["price_aud_mwh"] == 105


def test_merge_rejects_unmatched_or_duplicate_source_keys() -> None:
    demand, price = raw_tables()
    with pytest.raises(ValueError, match="same five-minute"):
        merge_dispatch_tables(demand, price.iloc[:-1], "NSW1")

    duplicated = pd.concat([price, price.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate"):
        merge_dispatch_tables(demand, duplicated, "VIC1")


def test_aggregation_uses_interval_end_boundary_not_floor() -> None:
    demand, price = raw_tables()
    five_minute = merge_dispatch_tables(demand, price, "VIC1")
    result = aggregate_dispatch_intervals(five_minute)

    assert len(result) == 1
    assert result.iloc[0]["timestamp"] == pd.Timestamp("2025-01-01 00:30")
    assert result.iloc[0]["source_interval_count"] == 6
    assert result.iloc[0]["demand_mw"] == 5002.5


def test_aggregation_rejects_partial_half_hour() -> None:
    demand, price = raw_tables()
    five_minute = merge_dispatch_tables(demand, price, "VIC1").iloc[:-1]
    with pytest.raises(ValueError, match="Incomplete 30-minute"):
        aggregate_dispatch_intervals(five_minute)
