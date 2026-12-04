from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import tempfile
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from gridsight.lake import connect_lake
from gridsight.live import (
    REPORT_PATTERN,
    DownloadedReport,
    extract_dispatch_csv,
    parse_report_created_at,
)


class ChecksumConflictError(RuntimeError):
    """Raised when one source filename is observed with different content."""


class BronzeRowConflictError(RuntimeError):
    """Raised when a preserved report parses differently from its registered rows."""


@dataclass(frozen=True)
class BronzeResult:
    action: str
    source_file: str
    sha256: str
    byte_count: int
    raw_object_path: str
    report_count: int


@dataclass(frozen=True)
class BronzeSourceRow:
    row_number: int
    source_table: str
    schema_version: str
    raw_record_json: str


@dataclass(frozen=True)
class BronzeParseResult:
    action: str
    source_file: str
    source_row_count: int
    price_row_count: int
    regionsum_row_count: int
    report_status: str


def _sha256(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def _atomic_write(destination: Path, content: bytes) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", dir=destination.parent, prefix=f".{destination.name}.", delete=False
        ) as temporary:
            temporary_name = temporary.name
            temporary.write(content)
            temporary.flush()
            os.fsync(temporary.fileno())
        os.replace(temporary_name, destination)
    finally:
        if temporary_name is not None:
            temporary_path = Path(temporary_name)
            if temporary_path.exists():
                temporary_path.unlink()


def preserve_bronze_report(
    database_path: str | Path,
    raw_root: str | Path,
    report: DownloadedReport,
) -> BronzeResult:
    """Validate and idempotently preserve one immutable AEMO report."""
    if REPORT_PATTERN.fullmatch(report.source_file) is None:
        raise ValueError(f"Invalid AEMO report filename: {report.source_file}")
    if report.fetched_at.tzinfo is None:
        raise ValueError("fetched_at must be timezone-aware")

    csv_text = extract_dispatch_csv(report.content)
    report_created_at = parse_report_created_at(csv_text)
    checksum = _sha256(report.content)
    destination = (
        Path(raw_root)
        / f"{report_created_at.year:04d}"
        / f"{report_created_at.month:02d}"
        / f"{report_created_at.day:02d}"
        / report.source_file
    )
    fetched_utc = report.fetched_at.astimezone(UTC).isoformat()
    created_utc = report_created_at.astimezone(UTC).isoformat()

    with connect_lake(database_path) as connection:
        connection.execute("BEGIN IMMEDIATE")
        existing = connection.execute(
            "SELECT * FROM bronze_reports WHERE source_file = ?", (report.source_file,)
        ).fetchone()

        if existing is not None and existing["sha256"] != checksum:
            raise ChecksumConflictError(
                f"Checksum conflict for preserved report {report.source_file}"
            )
        if destination.exists() and _sha256(destination.read_bytes()) != checksum:
            raise ChecksumConflictError(f"On-disk Bronze file has changed: {destination}")

        if existing is None:
            if not destination.exists():
                _atomic_write(destination, report.content)
            now = report.fetched_at.astimezone(UTC).isoformat()
            connection.execute(
                """
                INSERT INTO bronze_reports (
                    source_file, source_url, sha256, report_created_at_utc,
                    first_fetched_at_utc, last_fetched_at_utc, byte_count,
                    raw_object_path, parse_status, parse_error, inserted_at_utc, updated_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'downloaded', NULL, ?, ?)
                """,
                (
                    report.source_file,
                    report.source_url,
                    checksum,
                    created_utc,
                    fetched_utc,
                    fetched_utc,
                    len(report.content),
                    str(destination),
                    now,
                    now,
                ),
            )
            action = "inserted"
        else:
            if not destination.exists():
                _atomic_write(destination, report.content)
                action = "repaired"
            else:
                action = "unchanged"
            connection.execute(
                """
                UPDATE bronze_reports
                SET last_fetched_at_utc = ?, updated_at_utc = ?
                WHERE source_file = ?
                """,
                (fetched_utc, fetched_utc, report.source_file),
            )

        report_count = connection.execute("SELECT COUNT(*) FROM bronze_reports").fetchone()[0]

    return BronzeResult(
        action=action,
        source_file=report.source_file,
        sha256=checksum,
        byte_count=len(report.content),
        raw_object_path=str(destination),
        report_count=int(report_count),
    )


def extract_bronze_source_rows(csv_text: str) -> list[BronzeSourceRow]:
    """Extract original-string PRICE and REGIONSUM records with source line numbers."""
    selected_tables = {("DISPATCH", "PRICE"), ("DISPATCH", "REGIONSUM")}
    headers: dict[tuple[str, str], tuple[str, list[str]]] = {}
    extracted: list[BronzeSourceRow] = []

    for row_number, row in enumerate(csv.reader(io.StringIO(csv_text)), start=1):
        if not row:
            continue
        key = (row[1], row[2]) if len(row) >= 3 else ("", "")
        if row[0] == "I" and key in selected_tables:
            if len(row) < 5:
                raise ValueError(f"Malformed schema row at CSV line {row_number}")
            headers[key] = (row[3], row[4:])
        elif row[0] == "D" and key in selected_tables:
            if key not in headers:
                raise ValueError(f"Data row precedes schema at CSV line {row_number}")
            schema_version, columns = headers[key]
            values = row[4:]
            if len(values) != len(columns):
                raise ValueError(
                    f"Column/value mismatch at CSV line {row_number}: "
                    f"expected {len(columns)}, found {len(values)}"
                )
            raw_record = dict(zip(columns, values, strict=True))
            extracted.append(
                BronzeSourceRow(
                    row_number=row_number,
                    source_table=key[1],
                    schema_version=schema_version,
                    raw_record_json=json.dumps(raw_record, separators=(",", ":")),
                )
            )

    tables_found = {row.source_table for row in extracted}
    missing = {"PRICE", "REGIONSUM"}.difference(tables_found)
    if missing:
        raise ValueError(f"Required AEMO source tables contain no data rows: {sorted(missing)}")
    return extracted


def latest_bronze_source_file(database_path: str | Path) -> str:
    with connect_lake(database_path) as connection:
        row = connection.execute(
            """
            SELECT source_file FROM bronze_reports
            ORDER BY report_created_at_utc DESC, source_file DESC LIMIT 1
            """
        ).fetchone()
    if row is None:
        raise ValueError("No Bronze reports are registered")
    return str(row["source_file"])


def parse_preserved_bronze_report(
    database_path: str | Path,
    source_file: str,
) -> BronzeParseResult:
    """Parse relevant immutable source rows from one checksum-verified Bronze ZIP."""
    with connect_lake(database_path) as connection:
        report = connection.execute(
            "SELECT * FROM bronze_reports WHERE source_file = ?", (source_file,)
        ).fetchone()
    if report is None:
        raise ValueError(f"Bronze report is not registered: {source_file}")

    raw_path = Path(report["raw_object_path"])
    if not raw_path.exists():
        raise FileNotFoundError(f"Registered Bronze ZIP is missing: {raw_path}")
    content = raw_path.read_bytes()
    if _sha256(content) != report["sha256"]:
        raise ChecksumConflictError(f"On-disk Bronze file has changed: {raw_path}")

    try:
        rows = extract_bronze_source_rows(extract_dispatch_csv(content))
    except (UnicodeError, csv.Error, ValueError) as exc:
        with connect_lake(database_path) as connection:
            connection.execute(
                """
                UPDATE bronze_reports
                SET parse_status = 'rejected', parse_error = ?, updated_at_utc = ?
                WHERE source_file = ?
                """,
                (str(exc), datetime.now(UTC).isoformat(), source_file),
            )
        raise

    incoming = {
        row.row_number: (row.source_table, row.schema_version, row.raw_record_json) for row in rows
    }
    with connect_lake(database_path) as connection:
        connection.execute("BEGIN IMMEDIATE")
        existing_rows = connection.execute(
            """
            SELECT row_number, source_table, schema_version, raw_record_json
            FROM bronze_rows WHERE source_file = ? ORDER BY row_number
            """,
            (source_file,),
        ).fetchall()
        existing = {
            row["row_number"]: (
                row["source_table"],
                row["schema_version"],
                row["raw_record_json"],
            )
            for row in existing_rows
        }

        if existing and existing != incoming:
            raise BronzeRowConflictError(
                f"Parsed Bronze rows conflict with registered rows for {source_file}"
            )
        if not existing:
            inserted_at = datetime.now(UTC).isoformat()
            connection.executemany(
                """
                INSERT INTO bronze_rows (
                    source_file, row_number, source_table, schema_version,
                    raw_record_json, inserted_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        source_file,
                        row.row_number,
                        row.source_table,
                        row.schema_version,
                        row.raw_record_json,
                        inserted_at,
                    )
                    for row in rows
                ],
            )
            action = "parsed"
        else:
            action = "unchanged"

        connection.execute(
            """
            UPDATE bronze_reports
            SET parse_status = 'parsed', parse_error = NULL, updated_at_utc = ?
            WHERE source_file = ?
            """,
            (datetime.now(UTC).isoformat(), source_file),
        )

    price_count = sum(row.source_table == "PRICE" for row in rows)
    regionsum_count = sum(row.source_table == "REGIONSUM" for row in rows)
    return BronzeParseResult(
        action=action,
        source_file=source_file,
        source_row_count=len(rows),
        price_row_count=price_count,
        regionsum_row_count=regionsum_count,
        report_status="parsed",
    )

