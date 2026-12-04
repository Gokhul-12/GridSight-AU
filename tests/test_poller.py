from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import pytest
import requests

from gridsight.live import AEMO_TIME, LiveObservation
from gridsight.poller import (
    CollectorAlreadyRunning,
    collector_lock,
    fetch_with_retry,
    run_polling,
)
from gridsight.storage import find_missing_intervals, get_observation_count, store_observation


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


def test_transient_failures_use_exponential_backoff() -> None:
    attempts = 0
    delays: list[float] = []

    def flaky():
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            raise requests.Timeout("temporary")
        return observation()

    result = fetch_with_retry(flaky, attempts=3, base_delay_seconds=0.25, sleeper=delays.append)
    assert result == observation()
    assert attempts == 3
    assert delays == [0.25, 0.5]


def test_permanent_validation_error_is_not_retried() -> None:
    attempts = 0

    def invalid():
        nonlocal attempts
        attempts += 1
        raise ValueError("bad report schema")

    with pytest.raises(ValueError, match="bad report schema"):
        fetch_with_retry(invalid, attempts=3, sleeper=lambda _: None)
    assert attempts == 1


def test_lock_prevents_overlapping_collectors(tmp_path: Path) -> None:
    lock_path = tmp_path / "collector.lock"
    with (
        collector_lock(lock_path),
        pytest.raises(CollectorAlreadyRunning),
        collector_lock(lock_path),
    ):
        raise AssertionError("second collector should never enter")


def test_gap_detection_identifies_missing_five_minute_interval(tmp_path: Path) -> None:
    database = tmp_path / "live.sqlite"
    first = observation()
    third = replace(
        first,
        market_time=first.market_time.replace(minute=50),
        report_created_at=first.report_created_at.replace(minute=45),
        source_file="PUBLIC_DISPATCHIS_202611181750_300.zip",
    )
    first = replace(
        first,
        market_time=first.market_time.replace(minute=40),
        report_created_at=first.report_created_at.replace(minute=35),
    )
    store_observation(database, first)
    store_observation(database, third)

    gaps = find_missing_intervals(database, "VIC1")
    assert len(gaps) == 1
    assert gaps[0].missing_count == 1
    assert gaps[0].previous_time.minute == 40
    assert gaps[0].next_time.minute == 50


def test_bounded_poller_repeats_safely_without_real_sleep(tmp_path: Path) -> None:
    database = tmp_path / "live.sqlite"
    sleeps: list[float] = []

    events = run_polling(
        database,
        max_cycles=3,
        poll_seconds=30,
        fetcher=lambda _: observation(),
        sleeper=sleeps.append,
    )

    assert [event["storage_action"] for event in events] == ["inserted", "unchanged", "unchanged"]
    assert all(event["status"] == "ok" for event in events)
    assert get_observation_count(database) == 1
    assert len(sleeps) == 2
