from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from gridsight.live import AEMO_TIME, LiveObservation
from gridsight.storage import get_latest_observation, get_observation_count, store_observation


def observation() -> LiveObservation:
    return LiveObservation(
        market_time=datetime(2026, 11, 18, 17, 40, tzinfo=AEMO_TIME),
        report_created_at=datetime(2026, 11, 18, 17, 35, 12, tzinfo=AEMO_TIME),
        fetched_at=datetime(2026, 11, 18, 7, 40, 6, tzinfo=UTC),
        region="VIC1",
        demand_mw=5511.37,
        price_aud_mwh=120.50,
        source_file="PUBLIC_DISPATCHIS_202611181740_100.zip",
        source_url="https://nemweb.example/report-100.zip",
    )


def test_repeated_write_is_idempotent_and_persistent(tmp_path: Path) -> None:
    database = tmp_path / "live.sqlite"
    original = observation()
    first = store_observation(database, original)
    retries = [
        replace(original, fetched_at=original.fetched_at + timedelta(seconds=offset))
        for offset in range(1, 11)
    ]
    results = [store_observation(database, retry) for retry in retries]

    assert first.action == "inserted"
    assert all(result.action == "unchanged" for result in results)
    assert first.row_count == results[-1].row_count == 1
    assert get_observation_count(database) == 1
    assert get_latest_observation(database, "VIC1") == retries[-1]


def test_newer_correction_updates_instead_of_duplicating(tmp_path: Path) -> None:
    database = tmp_path / "live.sqlite"
    original = observation()
    store_observation(database, original)
    correction = replace(
        original,
        demand_mw=5525.0,
        report_created_at=original.report_created_at + timedelta(seconds=30),
        source_file="PUBLIC_DISPATCHIS_202611181740_200.zip",
        source_url="https://nemweb.example/report-200.zip",
    )
    result = store_observation(database, correction)

    assert result.action == "updated"
    assert result.row_count == 1
    assert get_latest_observation(database, "VIC1") == correction


def test_older_correction_cannot_overwrite_newer_data(tmp_path: Path) -> None:
    database = tmp_path / "live.sqlite"
    current = observation()
    store_observation(database, current)
    older = replace(
        current,
        demand_mw=1.0,
        report_created_at=current.report_created_at - timedelta(minutes=1),
        source_file="PUBLIC_DISPATCHIS_202611181740_001.zip",
    )
    result = store_observation(database, older)

    assert result.action == "stale_ignored"
    assert get_latest_observation(database, "VIC1") == current


def test_invalid_observation_is_rejected_before_database_write(tmp_path: Path) -> None:
    invalid = replace(observation(), demand_mw=float("nan"))
    with pytest.raises(ValueError, match="finite and positive"):
        store_observation(tmp_path / "live.sqlite", invalid)
