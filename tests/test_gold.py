import json
import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from gridsight.gold import aggregate_demand_30m, parse_gold_interval_end
from gridsight.lake import connect_lake
from gridsight.live import AEMO_TIME


def add_silver_window(
    database: Path,
    *,
    missing_index: int | None = None,
    quality_status: str = "pass",
) -> None:
    end = datetime(2026, 11, 18, 10, 0, tzinfo=UTC)
    intervals = [end - timedelta(minutes=5 * offset) for offset in range(5, -1, -1)]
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
            ("a" * 64, *("2026-11-18T10:00:00+00:00",) * 5),
        )
        for index, interval in enumerate(intervals):
            if index == missing_index:
                continue
            connection.execute(
                """
                INSERT INTO silver_dispatch_5m (
                    region, interval_end_utc, interval_end_aemo, demand_mw, rrp_aud_mwh,
                    report_created_at_utc, source_file, quality_status, quality_flags_json,
                    transformation_version, inserted_at_utc, updated_at_utc
                ) VALUES ('VIC1', ?, ?, ?, 100, ?, 'source.zip', ?, '[]', 'silver-v1', ?, ?)
                """,
                (
                    interval.isoformat(),
                    interval.astimezone(AEMO_TIME).isoformat(),
                    1000.0 + index * 10,
                    interval.isoformat(),
                    quality_status if index == 0 else "pass",
                    interval.isoformat(),
                    interval.isoformat(),
                ),
            )


def gold_end() -> datetime:
    return datetime(2026, 11, 18, 20, 0, tzinfo=AEMO_TIME)


def test_complete_window_creates_expected_statistics_and_is_idempotent(tmp_path: Path) -> None:
    database = tmp_path / "lake.sqlite"
    add_silver_window(database)

    first = aggregate_demand_30m(database, gold_end(), "vic1")
    second = aggregate_demand_30m(database, gold_end(), "VIC1")

    assert first.action == "inserted"
    assert second.action == "unchanged"
    assert first.interval_end_utc == "2026-11-18T10:00:00+00:00"
    assert first.interval_end_aemo == "2026-11-18T20:00:00+10:00"
    assert first.demand_mw_mean == 1025.0
    assert first.demand_mw_min == 1000.0
    assert first.demand_mw_max == first.demand_mw_last == 1050.0
    assert first.source_interval_count == 6
    assert first.completeness_ratio == 1.0
    assert first.is_complete is True
    assert first.quality_flags == ()
    assert first.gold_row_count == 1


def test_incomplete_window_remains_visible_and_updates_when_completed(tmp_path: Path) -> None:
    database = tmp_path / "lake.sqlite"
    add_silver_window(database, missing_index=2)

    partial = aggregate_demand_30m(database, gold_end())
    assert partial.action == "inserted"
    assert partial.source_interval_count == 5
    assert partial.completeness_ratio == pytest.approx(5 / 6)
    assert partial.is_complete is False
    assert partial.quality_flags == ("missing_interval_utc:2026-11-18T09:45:00+00:00",)

    with connect_lake(database) as connection:
        interval = datetime(2026, 11, 18, 9, 45, tzinfo=UTC)
        connection.execute(
            """
            INSERT INTO silver_dispatch_5m VALUES (
                'VIC1', ?, ?, 1020, 100, ?, 'source.zip', 'pass', '[]',
                'silver-v1', ?, ?
            )
            """,
            (
                interval.isoformat(),
                interval.astimezone(AEMO_TIME).isoformat(),
                interval.isoformat(),
                interval.isoformat(),
                interval.isoformat(),
            ),
        )

    completed = aggregate_demand_30m(database, gold_end())
    assert completed.action == "updated"
    assert completed.source_interval_count == 6
    assert completed.completeness_ratio == 1.0
    assert completed.is_complete is True
    assert completed.quality_flags == ()


def test_non_pass_silver_quality_is_propagated(tmp_path: Path) -> None:
    database = tmp_path / "lake.sqlite"
    add_silver_window(database, quality_status="warn")
    result = aggregate_demand_30m(database, gold_end())
    assert result.is_complete is True
    assert result.quality_flags == (
        "source_quality_warn:2026-11-18T09:35:00+00:00",
    )


@pytest.mark.parametrize(
    "value",
    [
        "2026-11-18T20:05:00+10:00",
        "2026-11-18T20:00:01+10:00",
    ],
)
def test_rejects_misaligned_window_without_writing(tmp_path: Path, value: str) -> None:
    database = tmp_path / "lake.sqlite"
    add_silver_window(database)
    with pytest.raises(ValueError, match="align"):
        aggregate_demand_30m(database, parse_gold_interval_end(value))
    with sqlite3.connect(database) as connection:
        assert connection.execute("SELECT COUNT(*) FROM gold_demand_30m").fetchone()[0] == 0


def test_rejects_wrong_timezone_and_empty_window(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match=r"UTC\+10"):
        parse_gold_interval_end("2026-11-18T20:00:00+11:00")

    database = tmp_path / "lake.sqlite"
    with pytest.raises(ValueError, match="No Silver"):
        aggregate_demand_30m(database, gold_end())
    with sqlite3.connect(database) as connection:
        assert connection.execute("SELECT COUNT(*) FROM gold_demand_30m").fetchone()[0] == 0


def test_stored_quality_flags_are_valid_json(tmp_path: Path) -> None:
    database = tmp_path / "lake.sqlite"
    add_silver_window(database, missing_index=4)
    aggregate_demand_30m(database, gold_end())
    with sqlite3.connect(database) as connection:
        stored = connection.execute(
            "SELECT quality_flags_json FROM gold_demand_30m"
        ).fetchone()[0]
    assert json.loads(stored) == ["missing_interval_utc:2026-11-18T09:55:00+00:00"]
