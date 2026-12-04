import hashlib
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from gridsight.gold import aggregate_demand_30m
from gridsight.lake import connect_lake
from gridsight.live import AEMO_TIME
from gridsight.quality import parse_quality_aemo_time, run_data_quality


def prepare_window(database: Path, raw_file: Path, missing_index: int | None = None) -> None:
    content = b"immutable AEMO evidence"
    raw_file.write_bytes(content)
    end = datetime(2026, 11, 18, 10, 0, tzinfo=UTC)
    intervals = [end - timedelta(minutes=5 * offset) for offset in range(5, -1, -1)]
    with connect_lake(database) as connection:
        connection.execute(
            """
            INSERT INTO bronze_reports (
                source_file, source_url, sha256, report_created_at_utc,
                first_fetched_at_utc, last_fetched_at_utc, byte_count,
                raw_object_path, parse_status, inserted_at_utc, updated_at_utc
            ) VALUES ('source.zip', 'https://example.test/source.zip', ?, ?, ?, ?, ?, ?,
                      'parsed', ?, ?)
            """,
            (
                hashlib.sha256(content).hexdigest(),
                "2026-11-18T09:30:00+00:00",
                "2026-11-18T09:30:00+00:00",
                "2026-11-18T09:30:00+00:00",
                len(content),
                str(raw_file),
                "2026-11-18T09:30:00+00:00",
                "2026-11-18T09:30:00+00:00",
            ),
        )
        for index, interval in enumerate(intervals):
            if index == missing_index:
                continue
            connection.execute(
                """
                INSERT INTO silver_dispatch_5m VALUES (
                    'VIC1', ?, ?, ?, 100, ?, 'source.zip', 'pass', '[]',
                    'silver-v1', ?, ?
                )
                """,
                (
                    interval.isoformat(),
                    interval.astimezone(AEMO_TIME).isoformat(),
                    5000 + index,
                    interval.isoformat(),
                    interval.isoformat(),
                    interval.isoformat(),
                ),
            )


def window() -> tuple[datetime, datetime]:
    return (
        datetime(2026, 11, 18, 19, 35, tzinfo=AEMO_TIME),
        datetime(2026, 11, 18, 20, 0, tzinfo=AEMO_TIME),
    )


def test_complete_window_passes_and_replays_idempotently(tmp_path: Path) -> None:
    database = tmp_path / "lake.sqlite"
    prepare_window(database, tmp_path / "source.zip")
    aggregate_demand_30m(database, window()[1])

    first = run_data_quality(database, *window())
    second = run_data_quality(database, *window())

    assert first.action == "inserted"
    assert second.action == "unchanged"
    assert first.status == "pass"
    assert first.expected_intervals == first.actual_intervals == 6
    assert first.missing_intervals == first.duplicate_keys == first.rejected_records == 0
    assert first.lineage_coverage_ratio == 1.0
    assert first.gold_windows_expected == first.gold_windows_complete == 1
    assert first.report["findings"] == {
        "missing_interval_utc": [],
        "invalid_interval_utc": [],
        "non_pass_records": [],
        "lineage_issues": [],
        "gold_issues": [],
    }
    assert first.quality_run_id == second.quality_run_id


def test_missing_silver_and_gold_fail_with_exact_findings(tmp_path: Path) -> None:
    database = tmp_path / "lake.sqlite"
    prepare_window(database, tmp_path / "source.zip", missing_index=2)
    aggregate_demand_30m(database, window()[1])

    result = run_data_quality(database, *window())

    assert result.status == "fail"
    assert result.actual_intervals == 5
    assert result.missing_intervals == 1
    assert result.gold_windows_complete == 0
    assert result.report["findings"]["missing_interval_utc"] == [
        "2026-11-18T09:45:00+00:00"
    ]
    assert result.report["findings"]["gold_issues"] == [
        {"interval_end_utc": "2026-11-18T10:00:00+00:00", "reason": "incomplete"}
    ]


@pytest.mark.parametrize(
    ("damage", "reason"),
    [("missing", "bronze_file_missing"), ("tampered", "bronze_checksum_mismatch")],
)
def test_missing_or_tampered_bronze_fails_lineage(
    tmp_path: Path, damage: str, reason: str
) -> None:
    database = tmp_path / "lake.sqlite"
    raw_file = tmp_path / "source.zip"
    prepare_window(database, raw_file)
    aggregate_demand_30m(database, window()[1])
    if damage == "missing":
        raw_file.unlink()
    else:
        raw_file.write_bytes(b"changed")

    result = run_data_quality(database, *window())

    assert result.status == "fail"
    assert result.lineage_coverage_ratio == 0.0
    assert len(result.report["findings"]["lineage_issues"]) == 1
    assert {item["reason"] for item in result.report["findings"]["lineage_issues"]} == {
        reason
    }


def test_short_complete_window_warns_when_no_gold_window_is_in_scope(tmp_path: Path) -> None:
    database = tmp_path / "lake.sqlite"
    prepare_window(database, tmp_path / "source.zip")
    start = end = datetime(2026, 11, 18, 19, 35, tzinfo=AEMO_TIME)

    result = run_data_quality(database, start, end)

    assert result.status == "warn"
    assert result.expected_intervals == result.actual_intervals == 1
    assert result.gold_windows_expected == result.gold_windows_complete == 0


def test_quality_report_is_valid_json_and_parser_rejects_bad_times(tmp_path: Path) -> None:
    database = tmp_path / "lake.sqlite"
    prepare_window(database, tmp_path / "source.zip")
    aggregate_demand_30m(database, window()[1])
    result = run_data_quality(database, *window())
    with connect_lake(database) as connection:
        report_json = connection.execute(
            "SELECT report_json FROM data_quality_runs WHERE quality_run_id = ?",
            (result.quality_run_id,),
        ).fetchone()[0]
    assert json.loads(report_json) == result.report

    with pytest.raises(ValueError, match=r"UTC\+10"):
        parse_quality_aemo_time("2026-11-18T19:35:00+11:00")
    with pytest.raises(ValueError, match="five-minute"):
        parse_quality_aemo_time("2026-11-18T19:36:00+10:00")
