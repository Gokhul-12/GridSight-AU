import io
import sqlite3
import zipfile
from datetime import UTC, datetime
from pathlib import Path

import pytest

from gridsight.bronze import parse_preserved_bronze_report, preserve_bronze_report
from gridsight.live import DownloadedReport
from gridsight.silver import UnsupportedSchemaVersionError, transform_bronze_report_to_silver


def source_report(
    *,
    sequence: int = 100,
    created_time: str = "17:50:13",
    settlement_price: str = "2026/11/18 17:55:00",
    settlement_demand: str = "2026/11/18 17:55:00",
    price: str = "-0.56",
    demand: str = "4190.12",
    price_schema: str = "5",
    duplicate_price: bool = False,
) -> DownloadedReport:
    duplicate = (
        f'D,DISPATCH,PRICE,{price_schema},"{settlement_price}",1,VIC1,20261118175,0,{price}\n'
        if duplicate_price
        else ""
    )
    csv_text = f"""C,NEMP.WORLD,DISPATCHIS,AEMO,PUBLIC,2026/11/18,{created_time},123
I,DISPATCH,PRICE,{price_schema},SETTLEMENTDATE,RUNNO,REGIONID,DISPATCHINTERVAL,INTERVENTION,RRP
D,DISPATCH,PRICE,{price_schema},"{settlement_price}",1,VIC1,20261118175,1,999
D,DISPATCH,PRICE,{price_schema},"{settlement_price}",1,VIC1,20261118175,0,{price}
{duplicate}I,DISPATCH,REGIONSUM,9,SETTLEMENTDATE,RUNNO,REGIONID,DISPATCHINTERVAL,INTERVENTION,TOTALDEMAND
D,DISPATCH,REGIONSUM,9,"{settlement_demand}",1,VIC1,20261118175,0,{demand}
C,"END OF REPORT",8
"""
    content = io.BytesIO()
    with zipfile.ZipFile(content, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(f"PUBLIC_DISPATCHIS_202611181755_{sequence}.CSV", csv_text)
    return DownloadedReport(
        source_file=f"PUBLIC_DISPATCHIS_202611181755_{sequence}.zip",
        source_url=f"https://nemweb.example/report-{sequence}.zip",
        content=content.getvalue(),
        fetched_at=datetime(2026, 11, 18, 7, 51, tzinfo=UTC),
    )


def prepare(database: Path, raw_root: Path, report: DownloadedReport) -> None:
    preserve_bronze_report(database, raw_root, report)
    parse_preserved_bronze_report(database, report.source_file)


def test_creates_typed_lineaged_silver_row_and_accepts_negative_price(tmp_path: Path) -> None:
    database = tmp_path / "lake.sqlite"
    report = source_report()
    prepare(database, tmp_path / "raw", report)
    result = transform_bronze_report_to_silver(database, report.source_file, "vic1")

    assert result.action == "inserted"
    assert result.interval_end_aemo == "2026-11-18T17:55:00+10:00"
    assert result.interval_end_utc == "2026-11-18T07:55:00+00:00"
    assert result.demand_mw == 4190.12
    assert result.rrp_aud_mwh == -0.56
    assert result.quality_status == "pass"
    with sqlite3.connect(database) as connection:
        source_file, gold_count = connection.execute(
            """
            SELECT
                (SELECT source_file FROM silver_dispatch_5m),
                (SELECT COUNT(*) FROM gold_demand_30m)
            """
        ).fetchone()
    assert source_file == report.source_file
    assert gold_count == 0


def test_silver_transformation_is_idempotent(tmp_path: Path) -> None:
    database = tmp_path / "lake.sqlite"
    report = source_report()
    prepare(database, tmp_path / "raw", report)
    first = transform_bronze_report_to_silver(database, report.source_file)
    second = transform_bronze_report_to_silver(database, report.source_file)
    assert first.action == "inserted"
    assert second.action == "unchanged"
    assert second.silver_row_count == 1


def test_newer_correction_updates_and_older_source_becomes_stale(tmp_path: Path) -> None:
    database = tmp_path / "lake.sqlite"
    older = source_report(sequence=100, created_time="17:50:13", price="100", demand="4200")
    newer = source_report(sequence=200, created_time="17:51:13", price="120", demand="4300")
    prepare(database, tmp_path / "raw", older)
    prepare(database, tmp_path / "raw", newer)

    assert transform_bronze_report_to_silver(database, older.source_file).action == "inserted"
    updated = transform_bronze_report_to_silver(database, newer.source_file)
    stale = transform_bronze_report_to_silver(database, older.source_file)
    assert updated.action == "updated"
    assert updated.demand_mw == 4300
    assert updated.rrp_aud_mwh == 120
    assert stale.action == "stale_ignored"
    with sqlite3.connect(database) as connection:
        stored = connection.execute(
            "SELECT source_file, demand_mw, rrp_aud_mwh FROM silver_dispatch_5m"
        ).fetchone()
    assert stored == (newer.source_file, 4300, 120)


def test_rejects_unknown_schema_without_creating_silver(tmp_path: Path) -> None:
    database = tmp_path / "lake.sqlite"
    report = source_report(price_schema="99")
    prepare(database, tmp_path / "raw", report)
    with pytest.raises(UnsupportedSchemaVersionError, match="Unsupported PRICE"):
        transform_bronze_report_to_silver(database, report.source_file)
    with sqlite3.connect(database) as connection:
        assert connection.execute("SELECT COUNT(*) FROM silver_dispatch_5m").fetchone()[0] == 0


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"settlement_demand": "2026/11/18 18:00:00"}, "SETTLEMENTDATE"),
        ({"demand": "NaN"}, "finite"),
        ({"demand": "0"}, "positive"),
        ({"duplicate_price": True}, "found 2"),
    ],
)
def test_rejects_inconsistent_or_invalid_source_rows(
    tmp_path: Path, changes: dict[str, object], message: str
) -> None:
    database = tmp_path / "lake.sqlite"
    report = source_report(**changes)
    prepare(database, tmp_path / "raw", report)
    with pytest.raises(ValueError, match=message):
        transform_bronze_report_to_silver(database, report.source_file)

