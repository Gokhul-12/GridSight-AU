from __future__ import annotations

import json
import math
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path

from gridsight.lake import connect_lake
from gridsight.live import parse_aemo_market_time

SUPPORTED_SCHEMAS = {"PRICE": "5", "REGIONSUM": "9"}
TRANSFORMATION_VERSION = "silver-v1"


class UnsupportedSchemaVersionError(ValueError):
    """Raised when source rows use an unimplemented AEMO schema version."""


class SilverConflictError(RuntimeError):
    """Raised when equally ranked sources disagree on a Silver observation."""


@dataclass(frozen=True)
class SilverResult:
    action: str
    region: str
    interval_end_utc: str
    interval_end_aemo: str
    demand_mw: float
    rrp_aud_mwh: float
    quality_status: str
    quality_flags: tuple[str, ...]
    source_file: str
    silver_row_count: int


def _parse_finite_number(value: str, field: str, positive: bool = False) -> float:
    try:
        parsed = Decimal(value)
    except InvalidOperation as exc:
        raise ValueError(f"{field} is not a valid number: {value!r}") from exc
    number = float(parsed)
    if not math.isfinite(number):
        raise ValueError(f"{field} must be finite")
    if positive and number <= 0:
        raise ValueError(f"{field} must be positive")
    return number


def _select_regional_row(rows: list[dict[str, object]], table: str, region: str) -> dict[str, str]:
    expected_version = SUPPORTED_SCHEMAS[table]
    table_rows = [row for row in rows if row["source_table"] == table]
    versions = {str(row["schema_version"]) for row in table_rows}
    if versions != {expected_version}:
        raise UnsupportedSchemaVersionError(
            f"Unsupported {table} schema versions: {sorted(versions)}; expected {expected_version}"
        )

    matches: list[dict[str, str]] = []
    for row in table_rows:
        record = json.loads(str(row["raw_record_json"]))
        if record.get("REGIONID") == region and record.get("INTERVENTION") == "0":
            matches.append(record)
    if len(matches) != 1:
        raise ValueError(
            f"Expected one non-intervention {table} row for {region}; found {len(matches)}"
        )
    return matches[0]


def transform_bronze_report_to_silver(
    database_path: str | Path,
    source_file: str,
    region: str = "VIC1",
) -> SilverResult:
    """Create or update one trusted five-minute Silver observation."""
    region = region.upper()
    with connect_lake(database_path) as connection:
        report = connection.execute(
            "SELECT * FROM bronze_reports WHERE source_file = ?", (source_file,)
        ).fetchone()
        source_rows = connection.execute(
            """
            SELECT source_table, schema_version, raw_record_json
            FROM bronze_rows WHERE source_file = ?
            """,
            (source_file,),
        ).fetchall()
    if report is None:
        raise ValueError(f"Bronze report is not registered: {source_file}")
    if report["parse_status"] != "parsed":
        raise ValueError(f"Bronze report must be parsed before Silver: {source_file}")

    rows = [dict(row) for row in source_rows]
    price = _select_regional_row(rows, "PRICE", region)
    demand = _select_regional_row(rows, "REGIONSUM", region)

    required_common = ("SETTLEMENTDATE", "RUNNO", "DISPATCHINTERVAL")
    for field in required_common:
        if price.get(field) != demand.get(field):
            raise ValueError(f"PRICE and REGIONSUM disagree on {field}")
    if "RRP" not in price or "TOTALDEMAND" not in demand:
        raise ValueError("Required RRP or TOTALDEMAND field is missing")

    interval_aemo = parse_aemo_market_time(price["SETTLEMENTDATE"])
    if interval_aemo.second != 0 or interval_aemo.microsecond != 0 or interval_aemo.minute % 5:
        raise ValueError("SETTLEMENTDATE is not aligned to a five-minute interval")
    interval_utc = interval_aemo.astimezone(UTC)
    demand_mw = _parse_finite_number(demand["TOTALDEMAND"], "TOTALDEMAND", positive=True)
    rrp = _parse_finite_number(price["RRP"], "RRP")
    flags: tuple[str, ...] = ()
    quality_status = "pass"
    now = datetime.now(UTC).isoformat()
    interval_utc_text = interval_utc.isoformat()
    interval_aemo_text = interval_aemo.isoformat()
    incoming_rank = (report["report_created_at_utc"], source_file)

    with connect_lake(database_path) as connection:
        connection.execute("BEGIN IMMEDIATE")
        existing = connection.execute(
            """
            SELECT s.*, b.report_created_at_utc AS current_report_created_at_utc
            FROM silver_dispatch_5m AS s
            JOIN bronze_reports AS b ON b.source_file = s.source_file
            WHERE s.region = ? AND s.interval_end_utc = ?
            """,
            (region, interval_utc_text),
        ).fetchone()

        if existing is None:
            connection.execute(
                """
                INSERT INTO silver_dispatch_5m (
                    region, interval_end_utc, interval_end_aemo, demand_mw, rrp_aud_mwh,
                    report_created_at_utc, source_file, quality_status, quality_flags_json,
                    transformation_version, inserted_at_utc, updated_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    region,
                    interval_utc_text,
                    interval_aemo_text,
                    demand_mw,
                    rrp,
                    report["report_created_at_utc"],
                    source_file,
                    quality_status,
                    json.dumps(flags),
                    TRANSFORMATION_VERSION,
                    now,
                    now,
                ),
            )
            action = "inserted"
        else:
            existing_rank = (existing["current_report_created_at_utc"], existing["source_file"])
            content_matches = (
                existing["demand_mw"] == demand_mw
                and existing["rrp_aud_mwh"] == rrp
                and existing["source_file"] == source_file
                and existing["transformation_version"] == TRANSFORMATION_VERSION
            )
            if content_matches:
                action = "unchanged"
            elif incoming_rank > existing_rank:
                connection.execute(
                    """
                    UPDATE silver_dispatch_5m SET
                        interval_end_aemo = ?, demand_mw = ?, rrp_aud_mwh = ?,
                        report_created_at_utc = ?, source_file = ?, quality_status = ?,
                        quality_flags_json = ?, transformation_version = ?, updated_at_utc = ?
                    WHERE region = ? AND interval_end_utc = ?
                    """,
                    (
                        interval_aemo_text,
                        demand_mw,
                        rrp,
                        report["report_created_at_utc"],
                        source_file,
                        quality_status,
                        json.dumps(flags),
                        TRANSFORMATION_VERSION,
                        now,
                        region,
                        interval_utc_text,
                    ),
                )
                action = "updated"
            elif incoming_rank < existing_rank:
                action = "stale_ignored"
            else:
                raise SilverConflictError(
                    f"Equally ranked Silver sources disagree for {region} {interval_utc_text}"
                )

        silver_row_count = connection.execute(
            "SELECT COUNT(*) FROM silver_dispatch_5m"
        ).fetchone()[0]

    return SilverResult(
        action=action,
        region=region,
        interval_end_utc=interval_utc_text,
        interval_end_aemo=interval_aemo_text,
        demand_mw=demand_mw,
        rrp_aud_mwh=rrp,
        quality_status=quality_status,
        quality_flags=flags,
        source_file=source_file,
        silver_row_count=int(silver_row_count),
    )

