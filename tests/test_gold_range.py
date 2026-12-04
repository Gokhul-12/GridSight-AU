from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from gridsight.gold import aggregate_demand_range
from gridsight.lake import connect_lake
from gridsight.live import AEMO_TIME


def add_silver(database: Path, missing_index: int | None = None) -> None:
    start = datetime(2025, 1, 1, 0, 5, tzinfo=AEMO_TIME)
    with connect_lake(database) as connection:
        connection.execute(
            """
            INSERT INTO bronze_reports (
                source_file, source_url, sha256, report_created_at_utc,
                first_fetched_at_utc, last_fetched_at_utc, byte_count,
                raw_object_path, parse_status, inserted_at_utc, updated_at_utc
            ) VALUES ('source.zip', 'https://example.test/source.zip', ?, ?, ?, ?, 1,
                      '/tmp/source.zip', 'parsed', ?, ?)
            """,
            ("a" * 64, *("2025-01-01T00:00:00+00:00",) * 5),
        )
        for index in range(12):
            if index == missing_index:
                continue
            interval_aemo = start + timedelta(minutes=5 * index)
            interval_utc = interval_aemo.astimezone(UTC)
            connection.execute(
                """
                INSERT INTO silver_dispatch_5m (
                    region, interval_end_utc, interval_end_aemo, demand_mw,
                    rrp_aud_mwh, report_created_at_utc, source_file, quality_status,
                    quality_flags_json, transformation_version, inserted_at_utc,
                    updated_at_utc
                ) VALUES ('VIC1', ?, ?, ?, 100, ?, 'source.zip', 'pass', '[]',
                          'silver-v1', ?, ?)
                """,
                (
                    interval_utc.isoformat(),
                    interval_aemo.isoformat(),
                    5000 + index,
                    interval_utc.isoformat(),
                    interval_utc.isoformat(),
                    interval_utc.isoformat(),
                ),
            )


def range_times() -> tuple[datetime, datetime]:
    return (
        datetime(2025, 1, 1, 0, 5, tzinfo=AEMO_TIME),
        datetime(2025, 1, 1, 1, 0, tzinfo=AEMO_TIME),
    )


def test_batch_creates_two_complete_windows_and_replays(tmp_path: Path) -> None:
    database = tmp_path / "lake.sqlite"
    add_silver(database)

    first = aggregate_demand_range(database, *range_times())
    second = aggregate_demand_range(database, *range_times())

    assert first.eligible_windows == 2
    assert first.inserted == first.complete == 2
    assert first.updated == first.unchanged == first.incomplete == 0
    assert first.first_interval_end_aemo == "2025-01-01T00:30:00+10:00"
    assert first.last_interval_end_aemo == "2025-01-01T01:00:00+10:00"
    assert second.inserted == second.updated == 0
    assert second.unchanged == second.complete == 2


def test_batch_keeps_incomplete_window_visible(tmp_path: Path) -> None:
    database = tmp_path / "lake.sqlite"
    add_silver(database, missing_index=7)

    result = aggregate_demand_range(database, *range_times())

    assert result.eligible_windows == 2
    assert result.complete == 1
    assert result.incomplete == 1


@pytest.mark.parametrize(
    ("start", "end", "message"),
    [
        (
            datetime(2025, 1, 1, 0, 30, tzinfo=AEMO_TIME),
            datetime(2025, 1, 1, 0, 5, tzinfo=AEMO_TIME),
            "precede",
        ),
        (
            datetime(2025, 1, 1, 0, 5, tzinfo=AEMO_TIME),
            datetime(2025, 1, 1, 0, 25, tzinfo=AEMO_TIME),
            "no eligible",
        ),
    ],
)
def test_batch_rejects_invalid_or_too_short_range(
    tmp_path: Path, start: datetime, end: datetime, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        aggregate_demand_range(tmp_path / "lake.sqlite", start, end)
