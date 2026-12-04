from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from gridsight.aemo import load_cached_dispatch_sample
from gridsight.gold import VALID_REGIONS
from gridsight.lake import connect_lake
from gridsight.live import AEMO_TIME

MANIFEST_VERSION = "historical-manifest-v1"
SILVER_TRANSFORMATION_VERSION = "silver-historical-v1"
PROXY_FLAG = "report_created_at_proxy:historical_archive_coverage_end"


class HistoricalChecksumConflict(RuntimeError):
    """Raised when a previously registered historical source has different bytes."""


class HistoricalSilverConflict(RuntimeError):
    """Raised when historical data disagrees with an existing Silver observation."""


@dataclass(frozen=True)
class HistoricalImportResult:
    action: str
    manifest_source_file: str
    manifest_sha256: str
    region: str
    window_start_exclusive_aemo: str
    window_end_inclusive_aemo: str
    component_count: int
    bronze_source_row_count: int
    silver_inserted: int
    silver_unchanged: int
    silver_total_count: int
    manifest_path: str


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_write(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", dir=path.parent, prefix=f".{path.name}.", delete=False
        ) as temporary:
            temporary_name = temporary.name
            temporary.write(content)
            temporary.flush()
            os.fsync(temporary.fileno())
        os.replace(temporary_name, path)
    finally:
        if temporary_name is not None and Path(temporary_name).exists():
            Path(temporary_name).unlink()


def _aemo_time_text(value: pd.Timestamp) -> str:
    return value.to_pydatetime().replace(tzinfo=AEMO_TIME).isoformat()


def _source_rows(
    path: Path,
    role: str,
    region: str,
    start: pd.Timestamp,
    end: pd.Timestamp,
) -> list[dict[str, str]]:
    value_column = "TOTALDEMAND" if role == "demand" else "RRP"
    frame = pd.read_parquet(path)
    required = {"SETTLEMENTDATE", "REGIONID", "INTERVENTION", value_column}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Historical {role} source is missing columns: {sorted(missing)}")
    parsed_time = pd.to_datetime(frame["SETTLEMENTDATE"], errors="raise")
    intervention = pd.to_numeric(frame["INTERVENTION"], errors="raise")
    selected = frame[
        (frame["REGIONID"].astype(str).str.upper() == region)
        & (intervention == 0)
        & (parsed_time > start)
        & (parsed_time <= end)
    ].copy()
    selected["_parsed_time"] = pd.to_datetime(selected["SETTLEMENTDATE"])
    selected = selected.sort_values("_parsed_time")
    records: list[dict[str, str]] = []
    for source_index, row in selected.iterrows():
        records.append(
            {
                "SETTLEMENTDATE": str(row["SETTLEMENTDATE"]),
                "REGIONID": str(row["REGIONID"]),
                "INTERVENTION": str(row["INTERVENTION"]),
                value_column: str(row[value_column]),
                "SOURCE_ROW_NUMBER": str(int(source_index) + 1),
            }
        )
    return records


def import_cached_historical_window(
    database_path: str | Path,
    bronze_root: str | Path,
    demand_path: str | Path,
    price_path: str | Path,
    start: str,
    end: str,
    region: str = "VIC1",
) -> HistoricalImportResult:
    """Import one validated cached AEMO window through Bronze manifest and Silver."""
    region = region.upper()
    if region not in VALID_REGIONS:
        raise ValueError(f"Unsupported NEM region: {region}")
    demand_file = Path(demand_path)
    price_file = Path(price_path)
    start_time = pd.to_datetime(start, errors="raise")
    end_time = pd.to_datetime(end, errors="raise")
    if end_time <= start_time:
        raise ValueError("Historical import end must be later than start")

    sample = load_cached_dispatch_sample(
        demand_file, price_file, start, end, region
    )
    components = []
    for role, path in (("demand", demand_file), ("price", price_file)):
        components.append(
            {
                "source_role": role,
                "source_file": path.name,
                "sha256": _sha256(path),
                "byte_count": path.stat().st_size,
            }
        )
    start_aemo = _aemo_time_text(start_time)
    end_aemo = _aemo_time_text(end_time)
    manifest = {
        "manifest_version": MANIFEST_VERSION,
        "source": "AEMO_NEMWeb_MMS_archive_via_NEMOSIS_cache",
        "region": region,
        "window_start_exclusive_aemo": start_aemo,
        "window_end_inclusive_aemo": end_aemo,
        "filters": {"INTERVENTION": 0},
        "five_minute_row_count": len(sample),
        "components": components,
        "report_created_at_note": (
            "Historical archive does not expose the original live report creation time; "
            "coverage end is stored as an explicit proxy."
        ),
    }
    manifest_bytes = (json.dumps(manifest, sort_keys=True, indent=2) + "\n").encode()
    manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()
    compact_start = start_time.strftime("%Y%m%dT%H%M%S")
    compact_end = end_time.strftime("%Y%m%dT%H%M%S")
    manifest_source_file = (
        f"HISTORICAL_DISPATCH_{region}_{compact_start}_{compact_end}_{manifest_sha[:12]}.json"
    )
    manifest_path = (
        Path(bronze_root)
        / f"{end_time.year:04d}"
        / f"{end_time.month:02d}"
        / manifest_source_file
    )
    if manifest_path.exists() and _sha256(manifest_path) != manifest_sha:
        raise HistoricalChecksumConflict(f"Historical manifest changed: {manifest_path}")
    if not manifest_path.exists():
        _atomic_write(manifest_path, manifest_bytes)

    demand_rows = _source_rows(demand_file, "demand", region, start_time, end_time)
    price_rows = _source_rows(price_file, "price", region, start_time, end_time)
    if len(demand_rows) != len(sample) or len(price_rows) != len(sample):
        raise ValueError("Historical Bronze row counts disagree with validated Silver sample")
    bronze_rows: list[tuple[int, str, str]] = []
    for row_number, record in enumerate(price_rows, start=1):
        bronze_rows.append(
            (row_number, "PRICE", json.dumps(record, sort_keys=True, separators=(",", ":")))
        )
    offset = len(price_rows)
    for index, record in enumerate(demand_rows, start=1):
        bronze_rows.append(
            (
                offset + index,
                "REGIONSUM",
                json.dumps(record, sort_keys=True, separators=(",", ":")),
            )
        )

    now = datetime.now(UTC).isoformat()
    end_utc = end_time.to_pydatetime().replace(tzinfo=AEMO_TIME).astimezone(UTC).isoformat()
    with connect_lake(database_path) as connection:
        connection.execute("BEGIN IMMEDIATE")
        for component in components:
            conflicts = connection.execute(
                """
                SELECT source_file FROM bronze_historical_sources
                WHERE source_file = ? AND sha256 != ?
                """,
                (component["source_file"], component["sha256"]),
            ).fetchall()
            if conflicts:
                raise HistoricalChecksumConflict(
                    f"Historical source filename has changed bytes: {component['source_file']}"
                )

        existing_manifest = connection.execute(
            "SELECT * FROM bronze_reports WHERE source_file = ?", (manifest_source_file,)
        ).fetchone()
        if existing_manifest is not None and existing_manifest["sha256"] != manifest_sha:
            raise HistoricalChecksumConflict(
                f"Historical manifest checksum conflict: {manifest_source_file}"
            )
        if existing_manifest is None:
            connection.execute(
                """
                INSERT INTO bronze_reports (
                    source_file, source_url, sha256, report_created_at_utc,
                    first_fetched_at_utc, last_fetched_at_utc, byte_count,
                    raw_object_path, parse_status, parse_error, inserted_at_utc, updated_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'parsed', NULL, ?, ?)
                """,
                (
                    manifest_source_file,
                    "aemo-nemweb-mms://historical-manifest",
                    manifest_sha,
                    end_utc,
                    now,
                    now,
                    len(manifest_bytes),
                    str(manifest_path),
                    now,
                    now,
                ),
            )
            action = "inserted"
        else:
            connection.execute(
                """
                UPDATE bronze_reports SET last_fetched_at_utc = ?, updated_at_utc = ?
                WHERE source_file = ?
                """,
                (now, now, manifest_source_file),
            )
            action = "unchanged"

        for component, path in zip(components, (demand_file, price_file), strict=True):
            existing_component = connection.execute(
                """
                SELECT * FROM bronze_historical_sources
                WHERE manifest_source_file = ? AND source_role = ?
                """,
                (manifest_source_file, component["source_role"]),
            ).fetchone()
            incoming = (
                component["source_file"],
                component["sha256"],
                component["byte_count"],
                str(path),
            )
            if existing_component is None:
                connection.execute(
                    """
                    INSERT INTO bronze_historical_sources (
                        manifest_source_file, source_role, source_file, sha256,
                        byte_count, raw_object_path
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (manifest_source_file, component["source_role"], *incoming),
                )
            else:
                stored = tuple(
                    existing_component[field]
                    for field in ("source_file", "sha256", "byte_count", "raw_object_path")
                )
                if stored != incoming:
                    raise HistoricalChecksumConflict(
                        f"Historical component metadata conflict: {component['source_role']}"
                    )

        existing_rows = connection.execute(
            """
            SELECT row_number, source_table, raw_record_json FROM bronze_rows
            WHERE source_file = ? ORDER BY row_number
            """,
            (manifest_source_file,),
        ).fetchall()
        incoming_rows = [(number, table, raw_json) for number, table, raw_json in bronze_rows]
        stored_rows = [
            (row["row_number"], row["source_table"], row["raw_record_json"])
            for row in existing_rows
        ]
        if stored_rows and stored_rows != incoming_rows:
            raise HistoricalChecksumConflict("Historical Bronze source rows changed")
        if not stored_rows:
            connection.executemany(
                """
                INSERT INTO bronze_rows (
                    source_file, row_number, source_table, schema_version,
                    raw_record_json, inserted_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                [
                    (manifest_source_file, number, table, "MMS-archive", raw_json, now)
                    for number, table, raw_json in bronze_rows
                ],
            )

        silver_inserted = 0
        silver_unchanged = 0
        flags_json = json.dumps((PROXY_FLAG,))
        for row in sample.itertuples(index=False):
            demand_mw = float(row.demand_mw)
            price_value = float(row.price_aud_mwh)
            if not math.isfinite(demand_mw) or demand_mw <= 0 or not math.isfinite(price_value):
                raise ValueError("Historical Silver values must be finite with positive demand")
            existing = connection.execute(
                """
                SELECT * FROM silver_dispatch_5m
                WHERE region = ? AND interval_end_utc = ?
                """,
                (region, row.interval_end_utc),
            ).fetchone()
            incoming = (
                row.interval_end_aemo,
                demand_mw,
                price_value,
                end_utc,
                manifest_source_file,
                "pass",
                flags_json,
                SILVER_TRANSFORMATION_VERSION,
            )
            if existing is None:
                connection.execute(
                    """
                    INSERT INTO silver_dispatch_5m (
                        region, interval_end_utc, interval_end_aemo, demand_mw,
                        rrp_aud_mwh, report_created_at_utc, source_file, quality_status,
                        quality_flags_json, transformation_version, inserted_at_utc,
                        updated_at_utc
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (region, row.interval_end_utc, *incoming, now, now),
                )
                silver_inserted += 1
            else:
                content_matches = (
                    existing["interval_end_aemo"] == row.interval_end_aemo
                    and existing["demand_mw"] == demand_mw
                    and existing["rrp_aud_mwh"] == price_value
                )
                if not content_matches:
                    raise HistoricalSilverConflict(
                        f"Historical data conflicts with Silver {region} {row.interval_end_utc}"
                    )
                silver_unchanged += 1
        silver_total = int(
            connection.execute("SELECT COUNT(*) FROM silver_dispatch_5m").fetchone()[0]
        )

    return HistoricalImportResult(
        action=action,
        manifest_source_file=manifest_source_file,
        manifest_sha256=manifest_sha,
        region=region,
        window_start_exclusive_aemo=start_aemo,
        window_end_inclusive_aemo=end_aemo,
        component_count=len(components),
        bronze_source_row_count=len(bronze_rows),
        silver_inserted=silver_inserted,
        silver_unchanged=silver_unchanged,
        silver_total_count=silver_total,
        manifest_path=str(manifest_path),
    )
