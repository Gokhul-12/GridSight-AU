from pathlib import Path

import pandas as pd
import pytest

from gridsight.historical_pipeline import (
    HistoricalPipelineStageError,
    run_historical_pipeline,
)
from gridsight.live import AEMO_TIME
from gridsight.quality import run_data_quality


def sources(tmp_path: Path, missing_index: int | None = None) -> tuple[Path, Path]:
    times = pd.date_range("2025-01-01 00:05", periods=12, freq="5min")
    keep = [index for index in range(12) if index != missing_index]
    demand = pd.DataFrame(
        {
            "SETTLEMENTDATE": [times[index].strftime("%Y/%m/%d %H:%M:%S") for index in keep],
            "REGIONID": "VIC1",
            "INTERVENTION": "0",
            "TOTALDEMAND": [5000 + index for index in keep],
        }
    )
    price = pd.DataFrame(
        {
            "SETTLEMENTDATE": [times[index].strftime("%Y/%m/%d %H:%M:%S") for index in keep],
            "REGIONID": "VIC1",
            "INTERVENTION": "0",
            "RRP": [100 + index for index in keep],
        }
    )
    demand_path = tmp_path / "demand.parquet"
    price_path = tmp_path / "price.parquet"
    demand.to_parquet(demand_path, index=False)
    price.to_parquet(price_path, index=False)
    return demand_path, price_path


def run(tmp_path: Path, demand: Path, price: Path):
    return run_historical_pipeline(
        tmp_path / "lake.sqlite",
        tmp_path / "bronze",
        demand,
        price,
        "2025-01-01 00:00:00",
        "2025-01-01 01:00:00",
    )


def test_pipeline_passes_and_replays_all_checkpoints(tmp_path: Path) -> None:
    demand, price = sources(tmp_path)
    first = run(tmp_path, demand, price)
    second = run(tmp_path, demand, price)

    assert first.status == second.status == "passed"
    assert first.historical_import.silver_inserted == 12
    assert first.gold.inserted == first.gold.complete == 2
    assert first.quality.status == "pass"
    assert second.historical_import.silver_inserted == 0
    assert second.historical_import.silver_unchanged == 12
    assert second.gold.unchanged == 2
    assert second.quality.action == "unchanged"


def test_pipeline_returns_failed_quality_for_shared_missing_interval(tmp_path: Path) -> None:
    demand, price = sources(tmp_path, missing_index=7)
    result = run(tmp_path, demand, price)

    assert result.status == "failed_quality"
    assert result.gold.incomplete == 1
    assert result.quality.status == "fail"
    assert result.quality.missing_intervals == 1


def test_pipeline_reports_import_stage_for_unmatched_sources(tmp_path: Path) -> None:
    demand, price = sources(tmp_path)
    frame = pd.read_parquet(price).iloc[:-1]
    frame.to_parquet(price, index=False)

    with pytest.raises(HistoricalPipelineStageError) as error:
        run(tmp_path, demand, price)

    assert error.value.stage == "historical_import"
    assert "same five-minute interval keys" in str(error.value.cause)


def test_pipeline_rejects_bad_window_at_validation_stage(tmp_path: Path) -> None:
    demand, price = sources(tmp_path)
    with pytest.raises(HistoricalPipelineStageError) as error:
        run_historical_pipeline(
            tmp_path / "lake.sqlite",
            tmp_path / "bronze",
            demand,
            price,
            "2025-01-01 00:01:00",
            "2025-01-01 01:00:00",
        )
    assert error.value.stage == "validate_window"


def test_adjacent_archives_form_one_certified_sequence(tmp_path: Path) -> None:
    database = tmp_path / "lake.sqlite"
    bronze = tmp_path / "bronze"

    def write_batch(prefix: str, start: str) -> tuple[Path, Path]:
        times = pd.date_range(start, periods=6, freq="5min")
        demand = pd.DataFrame(
            {
                "SETTLEMENTDATE": times.strftime("%Y/%m/%d %H:%M:%S"),
                "REGIONID": "VIC1",
                "INTERVENTION": "0",
                "TOTALDEMAND": range(5000, 5006),
            }
        )
        price = pd.DataFrame(
            {
                "SETTLEMENTDATE": times.strftime("%Y/%m/%d %H:%M:%S"),
                "REGIONID": "VIC1",
                "INTERVENTION": "0",
                "RRP": range(100, 106),
            }
        )
        demand_path = tmp_path / f"{prefix}_demand.parquet"
        price_path = tmp_path / f"{prefix}_price.parquet"
        demand.to_parquet(demand_path, index=False)
        price.to_parquet(price_path, index=False)
        return demand_path, price_path

    first_demand, first_price = write_batch("first", "2025-01-01 00:05")
    second_demand, second_price = write_batch("second", "2025-01-01 00:35")
    first = run_historical_pipeline(
        database,
        bronze,
        first_demand,
        first_price,
        "2025-01-01 00:00:00",
        "2025-01-01 00:30:00",
    )
    second = run_historical_pipeline(
        database,
        bronze,
        second_demand,
        second_price,
        "2025-01-01 00:30:00",
        "2025-01-01 01:00:00",
    )
    combined = run_data_quality(
        database,
        pd.Timestamp("2025-01-01 00:05", tz=AEMO_TIME).to_pydatetime(),
        pd.Timestamp("2025-01-01 01:00", tz=AEMO_TIME).to_pydatetime(),
    )

    assert first.status == second.status == "passed"
    assert combined.status == "pass"
    assert combined.expected_intervals == combined.actual_intervals == 12
    assert combined.missing_intervals == combined.duplicate_keys == 0
    assert combined.gold_windows_expected == combined.gold_windows_complete == 2
