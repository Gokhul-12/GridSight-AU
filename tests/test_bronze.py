import hashlib
import io
import sqlite3
import zipfile
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from gridsight.bronze import ChecksumConflictError, preserve_bronze_report
from gridsight.live import DownloadedReport


def zip_content(extra: str = "") -> bytes:
    csv_text = (
        "C,NEMP.WORLD,DISPATCHIS,AEMO,PUBLIC,2026/11/18,17:50:13,123\n"
        f"C,TEST,{extra}\n"
    )
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("PUBLIC_DISPATCHIS_202611181755_123.CSV", csv_text)
    return output.getvalue()


def downloaded(content: bytes | None = None) -> DownloadedReport:
    return DownloadedReport(
        source_file="PUBLIC_DISPATCHIS_202611181755_123.zip",
        source_url="https://nemweb.example/PUBLIC_DISPATCHIS_202611181755_123.zip",
        content=content if content is not None else zip_content(),
        fetched_at=datetime(2026, 11, 18, 7, 50, 20, tzinfo=UTC),
    )


def test_preserves_exact_zip_checksum_and_metadata(tmp_path: Path) -> None:
    database = tmp_path / "lake.sqlite"
    raw_root = tmp_path / "bronze"
    report = downloaded()
    result = preserve_bronze_report(database, raw_root, report)
    raw_path = Path(result.raw_object_path)

    assert result.action == "inserted"
    assert result.report_count == 1
    assert raw_path.read_bytes() == report.content
    assert result.sha256 == hashlib.sha256(report.content).hexdigest()
    with sqlite3.connect(database) as connection:
        row = connection.execute(
            "SELECT sha256, byte_count, parse_status FROM bronze_reports"
        ).fetchone()
    assert row == (result.sha256, len(report.content), "downloaded")


def test_repeated_report_is_idempotent_and_updates_last_fetch(tmp_path: Path) -> None:
    database = tmp_path / "lake.sqlite"
    raw_root = tmp_path / "bronze"
    report = downloaded()
    first = preserve_bronze_report(database, raw_root, report)
    retry = replace(report, fetched_at=report.fetched_at + timedelta(seconds=30))
    second = preserve_bronze_report(database, raw_root, retry)

    assert first.action == "inserted"
    assert second.action == "unchanged"
    assert second.report_count == 1
    assert len(list(raw_root.rglob("*.zip"))) == 1
    assert not list(raw_root.rglob(f".{report.source_file}.*"))
    with sqlite3.connect(database) as connection:
        first_fetch, last_fetch = connection.execute(
            "SELECT first_fetched_at_utc, last_fetched_at_utc FROM bronze_reports"
        ).fetchone()
    assert first_fetch == report.fetched_at.isoformat()
    assert last_fetch == retry.fetched_at.isoformat()


def test_same_filename_with_different_bytes_is_never_overwritten(tmp_path: Path) -> None:
    database = tmp_path / "lake.sqlite"
    raw_root = tmp_path / "bronze"
    report = downloaded()
    preserve_bronze_report(database, raw_root, report)
    original_path = next(raw_root.rglob("*.zip"))

    with pytest.raises(ChecksumConflictError, match="Checksum conflict"):
        preserve_bronze_report(database, raw_root, downloaded(zip_content("changed")))
    assert original_path.read_bytes() == report.content


def test_invalid_archive_is_rejected_before_writing(tmp_path: Path) -> None:
    database = tmp_path / "lake.sqlite"
    raw_root = tmp_path / "bronze"
    with pytest.raises(zipfile.BadZipFile):
        preserve_bronze_report(database, raw_root, downloaded(b"not a zip"))
    assert not database.exists()
    assert not raw_root.exists()

