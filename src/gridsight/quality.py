from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

from gridsight.gold import VALID_REGIONS
from gridsight.lake import connect_lake
from gridsight.live import AEMO_TIME

CONTRACT_VERSION = "v1"
FIVE_MINUTES = timedelta(minutes=5)


@dataclass(frozen=True)
class QualityRunResult:
    action: str
    quality_run_id: str
    contract_version: str
    region: str
    window_start_utc: str
    window_end_utc: str
    expected_intervals: int
    actual_intervals: int
    duplicate_keys: int
    missing_intervals: int
    rejected_records: int
    lineage_coverage_ratio: float
    gold_windows_expected: int
    gold_windows_complete: int
    status: str
    report: dict[str, object]
    quality_run_count: int


def parse_quality_aemo_time(value: str) -> datetime:
    """Parse a five-minute-aligned ISO timestamp in fixed AEMO UTC+10 time."""
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(f"Invalid ISO AEMO time: {value!r}") from exc
    if parsed.tzinfo is None or parsed.utcoffset() != timedelta(hours=10):
        raise ValueError("Quality window times must include the fixed AEMO UTC+10 offset")
    parsed = parsed.astimezone(AEMO_TIME)
    if parsed.second != 0 or parsed.microsecond != 0 or parsed.minute % 5:
        raise ValueError("Quality window times must align to five-minute boundaries")
    return parsed


def _intervals_inclusive(start: datetime, end: datetime) -> list[datetime]:
    if end < start:
        raise ValueError("Quality window end must not precede its start")
    count = int((end - start) / FIVE_MINUTES) + 1
    return [start + index * FIVE_MINUTES for index in range(count)]


def _file_matches(path_value: str | None, expected_sha256: str | None) -> tuple[bool, str]:
    if not path_value or not expected_sha256:
        return False, "bronze_metadata_missing"
    path = Path(path_value)
    if not path.is_file():
        return False, "bronze_file_missing"
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != expected_sha256:
        return False, "bronze_checksum_mismatch"
    return True, ""


def _quality_run_id(region: str, start_utc: str, end_utc: str) -> str:
    identity = f"{CONTRACT_VERSION}|{region}|{start_utc}|{end_utc}"
    return hashlib.sha256(identity.encode()).hexdigest()[:32]


def run_data_quality(
    database_path: str | Path,
    window_start_aemo: datetime,
    window_end_aemo: datetime,
    region: str = "VIC1",
) -> QualityRunResult:
    """Evaluate and persist contract gates for one inclusive five-minute Silver window."""
    region = region.upper()
    if region not in VALID_REGIONS:
        raise ValueError(f"Unsupported NEM region: {region}")
    for label, value in (("start", window_start_aemo), ("end", window_end_aemo)):
        if value.tzinfo is None or value.utcoffset() != timedelta(hours=10):
            raise ValueError(f"Quality window {label} must use fixed AEMO UTC+10 time")
        if value.second != 0 or value.microsecond != 0 or value.minute % 5:
            raise ValueError(f"Quality window {label} must align to a five-minute boundary")

    start_utc = window_start_aemo.astimezone(UTC)
    end_utc = window_end_aemo.astimezone(UTC)
    expected = _intervals_inclusive(start_utc, end_utc)
    expected_text = [value.isoformat() for value in expected]
    start_text = expected_text[0]
    end_text = expected_text[-1]
    run_id = _quality_run_id(region, start_text, end_text)

    with connect_lake(database_path) as connection:
        rows = connection.execute(
            """
            SELECT s.*, b.sha256, b.raw_object_path
            FROM silver_dispatch_5m AS s
            LEFT JOIN bronze_reports AS b ON b.source_file = s.source_file
            WHERE s.region = ? AND s.interval_end_utc BETWEEN ? AND ?
            ORDER BY s.interval_end_utc
            """,
            (region, start_text, end_text),
        ).fetchall()
        duplicate_keys = int(
            connection.execute(
                """
                SELECT COALESCE(SUM(row_count - 1), 0) FROM (
                    SELECT COUNT(*) AS row_count
                    FROM silver_dispatch_5m
                    WHERE region = ? AND interval_end_utc BETWEEN ? AND ?
                    GROUP BY region, interval_end_utc HAVING COUNT(*) > 1
                )
                """,
                (region, start_text, end_text),
            ).fetchone()[0]
        )
        rejected_start = (start_utc - FIVE_MINUTES).isoformat()
        rejected_records = int(
            connection.execute(
                """
                SELECT COUNT(*) FROM bronze_reports
                WHERE parse_status = 'rejected'
                  AND report_created_at_utc >= ? AND report_created_at_utc < ?
                """,
                (rejected_start, end_text),
            ).fetchone()[0]
        )

        actual_by_time = {row["interval_end_utc"]: row for row in rows}
        missing = [value for value in expected_text if value not in actual_by_time]
        invalid_records = [
            row["interval_end_utc"]
            for row in rows
            if not math.isfinite(float(row["demand_mw"]))
            or float(row["demand_mw"]) <= 0
            or not math.isfinite(float(row["rrp_aud_mwh"]))
        ]
        non_pass_records = [
            {"interval_end_utc": row["interval_end_utc"], "status": row["quality_status"]}
            for row in rows
            if row["quality_status"] != "pass"
        ]

        lineage_issues: list[dict[str, str]] = []
        failed_sources: set[str] = set()
        sources = {row["source_file"]: row for row in rows}
        for source_file, source in sources.items():
            matches, reason = _file_matches(source["raw_object_path"], source["sha256"])
            if not matches:
                failed_sources.add(source_file)
                lineage_issues.append({"source_file": source_file, "reason": reason})
                continue
            components = connection.execute(
                """
                SELECT * FROM bronze_historical_sources
                WHERE manifest_source_file = ? ORDER BY source_role
                """,
                (source_file,),
            ).fetchall()
            for component in components:
                component_matches, component_reason = _file_matches(
                    component["raw_object_path"], component["sha256"]
                )
                if not component_matches:
                    failed_sources.add(source_file)
                    lineage_issues.append(
                        {
                            "source_file": source_file,
                            "reason": f"historical_{component['source_role']}_{component_reason}",
                        }
                    )
        lineage_matches = sum(row["source_file"] not in failed_sources for row in rows)
        actual_count = len(rows)
        lineage_ratio = lineage_matches / actual_count if actual_count else 0.0

        gold_endpoints = [
            value
            for value in expected
            if value >= start_utc + timedelta(minutes=25)
            and value.astimezone(AEMO_TIME).minute in {0, 30}
        ]
        gold_issues: list[dict[str, str]] = []
        gold_complete = 0
        for endpoint in gold_endpoints:
            gold = connection.execute(
                """
                SELECT * FROM gold_demand_30m
                WHERE region = ? AND interval_end_utc = ?
                """,
                (region, endpoint.isoformat()),
            ).fetchone()
            if (
                gold is not None
                and gold["is_complete"] == 1
                and gold["source_interval_count"] == 6
                and gold["completeness_ratio"] == 1.0
            ):
                gold_complete += 1
            else:
                gold_issues.append(
                    {
                        "interval_end_utc": endpoint.isoformat(),
                        "reason": "missing" if gold is None else "incomplete",
                    }
                )

        hard_failure = bool(
            missing
            or duplicate_keys
            or rejected_records
            or invalid_records
            or non_pass_records
            or lineage_issues
            or gold_issues
        )
        status = "fail" if hard_failure else ("warn" if not gold_endpoints else "pass")
        report: dict[str, object] = {
            "contract_version": CONTRACT_VERSION,
            "region": region,
            "window_start_utc": start_text,
            "window_end_utc": end_text,
            "status": status,
            "metrics": {
                "expected_intervals": len(expected),
                "actual_intervals": actual_count,
                "duplicate_keys": duplicate_keys,
                "missing_intervals": len(missing),
                "rejected_records": rejected_records,
                "lineage_coverage_ratio": lineage_ratio,
                "gold_windows_expected": len(gold_endpoints),
                "gold_windows_complete": gold_complete,
            },
            "findings": {
                "missing_interval_utc": missing,
                "invalid_interval_utc": invalid_records,
                "non_pass_records": non_pass_records,
                "lineage_issues": lineage_issues,
                "gold_issues": gold_issues,
            },
        }
        report_json = json.dumps(report, sort_keys=True, separators=(",", ":"))
        now = datetime.now(UTC).isoformat()
        stored = connection.execute(
            "SELECT * FROM data_quality_runs WHERE quality_run_id = ?", (run_id,)
        ).fetchone()
        stored_values = (
            CONTRACT_VERSION,
            region,
            start_text,
            end_text,
            len(expected),
            actual_count,
            duplicate_keys,
            len(missing),
            rejected_records,
            lineage_ratio,
            status,
            report_json,
        )
        if stored is None:
            connection.execute(
                """
                INSERT INTO data_quality_runs (
                    quality_run_id, contract_version, region, window_start_utc,
                    window_end_utc, expected_intervals, actual_intervals,
                    duplicate_keys, missing_intervals, rejected_records,
                    lineage_coverage_ratio, status, report_json, created_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (run_id, *stored_values, now),
            )
            action = "inserted"
        else:
            existing_values = tuple(
                stored[field]
                for field in (
                    "contract_version",
                    "region",
                    "window_start_utc",
                    "window_end_utc",
                    "expected_intervals",
                    "actual_intervals",
                    "duplicate_keys",
                    "missing_intervals",
                    "rejected_records",
                    "lineage_coverage_ratio",
                    "status",
                    "report_json",
                )
            )
            if existing_values == stored_values:
                action = "unchanged"
            else:
                connection.execute(
                    """
                    UPDATE data_quality_runs SET
                        contract_version = ?, region = ?, window_start_utc = ?,
                        window_end_utc = ?, expected_intervals = ?, actual_intervals = ?,
                        duplicate_keys = ?, missing_intervals = ?, rejected_records = ?,
                        lineage_coverage_ratio = ?, status = ?, report_json = ?,
                        created_at_utc = ?
                    WHERE quality_run_id = ?
                    """,
                    (*stored_values, now, run_id),
                )
                action = "updated"
        quality_run_count = int(
            connection.execute("SELECT COUNT(*) FROM data_quality_runs").fetchone()[0]
        )

    metrics = report["metrics"]
    assert isinstance(metrics, dict)
    return QualityRunResult(
        action=action,
        quality_run_id=run_id,
        contract_version=CONTRACT_VERSION,
        region=region,
        window_start_utc=start_text,
        window_end_utc=end_text,
        expected_intervals=len(expected),
        actual_intervals=actual_count,
        duplicate_keys=duplicate_keys,
        missing_intervals=len(missing),
        rejected_records=rejected_records,
        lineage_coverage_ratio=lineage_ratio,
        gold_windows_expected=len(gold_endpoints),
        gold_windows_complete=gold_complete,
        status=status,
        report=report,
        quality_run_count=quality_run_count,
    )
