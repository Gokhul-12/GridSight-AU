import io
import json
import sqlite3
import zipfile
from datetime import UTC, datetime
from pathlib import Path

import pytest

from gridsight.bronze import (
    BronzeRowConflictError,
    ChecksumConflictError,
    extract_bronze_source_rows,
    parse_preserved_bronze_report,
    preserve_bronze_report,
)
from gridsight.live import DownloadedReport

SAMPLE_CSV = """C,NEMP.WORLD,DISPATCHIS,AEMO,PUBLIC,2026/11/18,17:50:13,123
I,DISPATCH,PRICE,5,SETTLEMENTDATE,RUNNO,REGIONID,DISPATCHINTERVAL,INTERVENTION,RRP
D,DISPATCH,PRICE,5,"2026/11/18 17:55:00",1,NSW1,20261118175,0,75.81
D,DISPATCH,PRICE,5,"2026/11/18 17:55:00",1,VIC1,20261118175,0,-0.56
I,DISPATCH,REGIONSUM,9,SETTLEMENTDATE,RUNNO,REGIONID,DISPATCHINTERVAL,INTERVENTION,TOTALDEMAND
D,DISPATCH,REGIONSUM,9,"2026/11/18 17:55:00",1,NSW1,20261118175,0,5963.48
D,DISPATCH,REGIONSUM,9,"2026/11/18 17:55:00",1,VIC1,20261118175,0,4190.12
C,"END OF REPORT",8
"""


def zipped(csv_text: str = SAMPLE_CSV) -> bytes:
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("PUBLIC_DISPATCHIS_202611181755_123.CSV", csv_text)
    return output.getvalue()


def report(csv_text: str = SAMPLE_CSV) -> DownloadedReport:
    return DownloadedReport(
        source_file="PUBLIC_DISPATCHIS_202611181755_123.zip",
        source_url="https://nemweb.example/PUBLIC_DISPATCHIS_202611181755_123.zip",
        content=zipped(csv_text),
        fetched_at=datetime(2026, 11, 18, 7, 50, 20, tzinfo=UTC),
    )


def test_extracts_original_strings_versions_and_line_numbers() -> None:
    rows = extract_bronze_source_rows(SAMPLE_CSV)
    vic_price = next(
        row
        for row in rows
        if row.source_table == "PRICE" and json.loads(row.raw_record_json)["REGIONID"] == "VIC1"
    )
    assert len(rows) == 4
    assert vic_price.row_number == 4
    assert vic_price.schema_version == "5"
    assert json.loads(vic_price.raw_record_json)["RRP"] == "-0.56"


def test_parse_is_idempotent_and_marks_report_parsed(tmp_path: Path) -> None:
    database = tmp_path / "lake.sqlite"
    preserved_report = report()
    preserve_bronze_report(database, tmp_path / "raw", preserved_report)
    first = parse_preserved_bronze_report(database, preserved_report.source_file)
    second = parse_preserved_bronze_report(database, preserved_report.source_file)

    assert first.action == "parsed"
    assert second.action == "unchanged"
    assert first.source_row_count == second.source_row_count == 4
    assert first.price_row_count == first.regionsum_row_count == 2
    with sqlite3.connect(database) as connection:
        status, row_count, silver_count = connection.execute(
            """
            SELECT
                (SELECT parse_status FROM bronze_reports),
                (SELECT COUNT(*) FROM bronze_rows),
                (SELECT COUNT(*) FROM silver_dispatch_5m)
            """
        ).fetchone()
    assert (status, row_count, silver_count) == ("parsed", 4, 0)


def test_tampered_zip_is_rejected_before_parsing(tmp_path: Path) -> None:
    database = tmp_path / "lake.sqlite"
    preserved_report = report()
    preserved = preserve_bronze_report(database, tmp_path / "raw", preserved_report)
    Path(preserved.raw_object_path).write_bytes(zipped(SAMPLE_CSV + "C,TAMPERED\n"))
    with pytest.raises(ChecksumConflictError, match="changed"):
        parse_preserved_bronze_report(database, preserved_report.source_file)
    with sqlite3.connect(database) as connection:
        assert connection.execute("SELECT COUNT(*) FROM bronze_rows").fetchone()[0] == 0


def test_malformed_row_is_rejected_and_error_is_recorded(tmp_path: Path) -> None:
    malformed = SAMPLE_CSV.replace(
        'D,DISPATCH,PRICE,5,"2026/11/18 17:55:00",1,VIC1,20261118175,0,-0.56',
        'D,DISPATCH,PRICE,5,"2026/11/18 17:55:00",1,VIC1',
    )
    database = tmp_path / "lake.sqlite"
    malformed_report = report(malformed)
    preserve_bronze_report(database, tmp_path / "raw", malformed_report)
    with pytest.raises(ValueError, match="Column/value mismatch"):
        parse_preserved_bronze_report(database, malformed_report.source_file)
    with sqlite3.connect(database) as connection:
        status, error = connection.execute(
            "SELECT parse_status, parse_error FROM bronze_reports"
        ).fetchone()
    assert status == "rejected"
    assert "Column/value mismatch" in error


def test_existing_parsed_rows_are_never_silently_replaced(tmp_path: Path) -> None:
    database = tmp_path / "lake.sqlite"
    preserved_report = report()
    preserve_bronze_report(database, tmp_path / "raw", preserved_report)
    parse_preserved_bronze_report(database, preserved_report.source_file)
    with sqlite3.connect(database) as connection:
        connection.execute(
            "UPDATE bronze_rows SET raw_record_json = '{}' WHERE row_number = 4"
        )

    with pytest.raises(BronzeRowConflictError, match="conflict"):
        parse_preserved_bronze_report(database, preserved_report.source_file)
    with sqlite3.connect(database) as connection:
        stored = connection.execute(
            "SELECT raw_record_json FROM bronze_rows WHERE row_number = 4"
        ).fetchone()[0]
    assert stored == "{}"

