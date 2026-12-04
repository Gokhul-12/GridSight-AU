from __future__ import annotations

import json
import math
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

from gridsight.lake import connect_lake
from gridsight.live import AEMO_TIME

EXPECTED_INTERVALS = 6
TRANSFORMATION_VERSION = "gold-demand-30m-v1"
VALID_REGIONS = {"NSW1", "QLD1", "SA1", "TAS1", "VIC1"}


class GoldSourceMissing(ValueError):
    """The requested half-hour has no Silver observations."""


@dataclass(frozen=True)
class GoldDemandResult:
    action: str
    region: str
    interval_end_utc: str
    interval_end_aemo: str
    demand_mw_mean: float
    demand_mw_min: float
    demand_mw_max: float
    demand_mw_last: float
    source_interval_count: int
    completeness_ratio: float
    is_complete: bool
    quality_flags: tuple[str, ...]
    transformation_version: str
    gold_row_count: int


@dataclass(frozen=True)
class GoldDemandRangeResult:
    region: str
    window_start_aemo: str
    window_end_aemo: str
    eligible_windows: int
    inserted: int
    updated: int
    unchanged: int
    complete: int
    incomplete: int
    first_interval_end_aemo: str
    last_interval_end_aemo: str


def parse_gold_interval_end(value: str) -> datetime:
    """Parse an ISO AEMO timestamp and require the market's fixed UTC+10 offset."""
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(f"Invalid ISO interval end: {value!r}") from exc
    if parsed.tzinfo is None or parsed.utcoffset() != timedelta(hours=10):
        raise ValueError("Gold interval end must include the fixed AEMO UTC+10 offset")
    return parsed.astimezone(AEMO_TIME)


def _expected_utc_intervals(interval_end_aemo: datetime) -> list[datetime]:
    if interval_end_aemo.tzinfo is None:
        raise ValueError("Gold interval end must be timezone-aware")
    if interval_end_aemo.utcoffset() != timedelta(hours=10):
        raise ValueError("Gold interval end must use the fixed AEMO UTC+10 offset")
    interval_end_aemo = interval_end_aemo.astimezone(AEMO_TIME)
    if (
        interval_end_aemo.second != 0
        or interval_end_aemo.microsecond != 0
        or interval_end_aemo.minute not in {0, 30}
    ):
        raise ValueError("Gold interval end must align to an AEMO :00 or :30 boundary")
    end_utc = interval_end_aemo.astimezone(UTC)
    return [end_utc - timedelta(minutes=5 * offset) for offset in range(5, -1, -1)]


def _validate_five_minute_aemo_time(value: datetime, label: str) -> datetime:
    if value.tzinfo is None or value.utcoffset() != timedelta(hours=10):
        raise ValueError(f"Gold range {label} must use fixed AEMO UTC+10 time")
    value = value.astimezone(AEMO_TIME)
    if value.second != 0 or value.microsecond != 0 or value.minute % 5:
        raise ValueError(f"Gold range {label} must align to a five-minute boundary")
    return value


def aggregate_demand_range(
    database_path: str | Path,
    window_start_aemo: datetime,
    window_end_aemo: datetime,
    region: str = "VIC1",
) -> GoldDemandRangeResult:
    """Create or refresh every eligible aligned Gold window in an inclusive Silver range."""
    start = _validate_five_minute_aemo_time(window_start_aemo, "start")
    end = _validate_five_minute_aemo_time(window_end_aemo, "end")
    if end < start:
        raise ValueError("Gold range end must not precede start")

    interval_count = int((end - start) / timedelta(minutes=5)) + 1
    silver_endpoints = [start + timedelta(minutes=5 * index) for index in range(interval_count)]
    eligible = [
        endpoint
        for endpoint in silver_endpoints
        if endpoint >= start + timedelta(minutes=25) and endpoint.minute in {0, 30}
    ]
    if not eligible:
        raise ValueError("Gold range contains no eligible complete 30-minute boundary")

    results = [
        aggregate_demand_30m(database_path, endpoint, region)
        for endpoint in eligible
    ]
    actions = {action: sum(result.action == action for result in results) for action in (
        "inserted",
        "updated",
        "unchanged",
    )}
    complete = sum(result.is_complete for result in results)
    return GoldDemandRangeResult(
        region=region.upper(),
        window_start_aemo=start.isoformat(),
        window_end_aemo=end.isoformat(),
        eligible_windows=len(results),
        inserted=actions["inserted"],
        updated=actions["updated"],
        unchanged=actions["unchanged"],
        complete=complete,
        incomplete=len(results) - complete,
        first_interval_end_aemo=results[0].interval_end_aemo,
        last_interval_end_aemo=results[-1].interval_end_aemo,
    )


def aggregate_demand_30m(
    database_path: str | Path,
    interval_end_aemo: datetime,
    region: str = "VIC1",
) -> GoldDemandResult:
    """Upsert one aligned 30-minute demand aggregate from its six expected Silver rows."""
    region = region.upper()
    if region not in VALID_REGIONS:
        raise ValueError(f"Unsupported NEM region: {region}")

    expected = _expected_utc_intervals(interval_end_aemo)
    interval_end_aemo = interval_end_aemo.astimezone(AEMO_TIME)
    expected_text = [value.isoformat() for value in expected]
    end_utc_text = expected_text[-1]
    end_aemo_text = interval_end_aemo.isoformat()
    now = datetime.now(UTC).isoformat()

    with connect_lake(database_path) as connection:
        connection.execute("BEGIN IMMEDIATE")
        placeholders = ",".join("?" for _ in expected_text)
        rows = connection.execute(
            f"""
            SELECT interval_end_utc, demand_mw, quality_status
            FROM silver_dispatch_5m
            WHERE region = ? AND interval_end_utc IN ({placeholders})
            ORDER BY interval_end_utc
            """,
            (region, *expected_text),
        ).fetchall()
        if not rows:
            raise GoldSourceMissing(
                f"No Silver observations exist for {region} in the requested Gold window"
            )

        by_interval = {row["interval_end_utc"]: row for row in rows}
        missing = [value for value in expected_text if value not in by_interval]
        demands = [float(row["demand_mw"]) for row in rows]
        if any(not math.isfinite(value) or value <= 0 for value in demands):
            raise ValueError("Gold source demand values must be finite and positive")

        flags = [f"missing_interval_utc:{value}" for value in missing]
        flags.extend(
            f"source_quality_{row['quality_status']}:{row['interval_end_utc']}"
            for row in rows
            if row["quality_status"] != "pass"
        )
        quality_flags = tuple(flags)
        interval_count = len(rows)
        completeness_ratio = interval_count / EXPECTED_INTERVALS
        is_complete = interval_count == EXPECTED_INTERVALS
        demand_mean = math.fsum(demands) / interval_count
        demand_min = min(demands)
        demand_max = max(demands)
        demand_last = float(rows[-1]["demand_mw"])
        flags_json = json.dumps(quality_flags)

        existing = connection.execute(
            """
            SELECT * FROM gold_demand_30m
            WHERE region = ? AND interval_end_utc = ?
            """,
            (region, end_utc_text),
        ).fetchone()
        incoming_values = (
            end_aemo_text,
            demand_mean,
            demand_min,
            demand_max,
            demand_last,
            interval_count,
            completeness_ratio,
            int(is_complete),
            flags_json,
            TRANSFORMATION_VERSION,
        )

        if existing is None:
            connection.execute(
                """
                INSERT INTO gold_demand_30m (
                    region, interval_end_utc, interval_end_aemo, demand_mw_mean,
                    demand_mw_min, demand_mw_max, demand_mw_last, source_interval_count,
                    completeness_ratio, is_complete, quality_flags_json,
                    transformation_version, created_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (region, end_utc_text, *incoming_values, now),
            )
            action = "inserted"
        else:
            existing_values = (
                existing["interval_end_aemo"],
                existing["demand_mw_mean"],
                existing["demand_mw_min"],
                existing["demand_mw_max"],
                existing["demand_mw_last"],
                existing["source_interval_count"],
                existing["completeness_ratio"],
                existing["is_complete"],
                existing["quality_flags_json"],
                existing["transformation_version"],
            )
            if existing_values == incoming_values:
                action = "unchanged"
            else:
                connection.execute(
                    """
                    UPDATE gold_demand_30m SET
                        interval_end_aemo = ?, demand_mw_mean = ?, demand_mw_min = ?,
                        demand_mw_max = ?, demand_mw_last = ?, source_interval_count = ?,
                        completeness_ratio = ?, is_complete = ?, quality_flags_json = ?,
                        transformation_version = ?, created_at_utc = ?
                    WHERE region = ? AND interval_end_utc = ?
                    """,
                    (*incoming_values, now, region, end_utc_text),
                )
                action = "updated"

        gold_row_count = connection.execute("SELECT COUNT(*) FROM gold_demand_30m").fetchone()[0]

    return GoldDemandResult(
        action=action,
        region=region,
        interval_end_utc=end_utc_text,
        interval_end_aemo=end_aemo_text,
        demand_mw_mean=demand_mean,
        demand_mw_min=demand_min,
        demand_mw_max=demand_max,
        demand_mw_last=demand_last,
        source_interval_count=interval_count,
        completeness_ratio=completeness_ratio,
        is_complete=is_complete,
        quality_flags=quality_flags,
        transformation_version=TRANSFORMATION_VERSION,
        gold_row_count=int(gold_row_count),
    )
