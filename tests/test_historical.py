import hashlib
import json
import sqlite3
from datetime import datetime
from pathlib import Path

import pandas as pd

from gridsight.gold import aggregate_demand_30m
from gridsight.historical import PROXY_FLAG, import_cached_historical_window
from gridsight.live import AEMO_TIME
from gridsight.quality import run_data_quality


def source_files(tmp_path: Path) -> tuple[Path, Path]:
    times = pd.date_range("2025-01-01 00:05", periods=6, freq="5min")
    demand = pd.DataFrame(
        {
            "SETTLEMENTDATE": times.strftime("%Y/%m/%d %H:%M:%S"),
            "REGIONID": "VIC1",
            "INTERVENTION": "0",
            "TOTALDEMAND": ["5000.10", "5010.20", "5020.30", "5030.40", "5040.50", "5050.60"],
        }
    )
    price = pd.DataFrame(
        {
            "SETTLEMENTDATE": times.strftime("%Y/%m/%d %H:%M:%S"),
            "REGIONID": "VIC1",
            "INTERVENTION": "0",
            "RRP": ["100.12345", "101", "102", "103", "104", "105"],
        }
    )
    demand_path = tmp_path / "DISPATCHREGIONSUM.parquet"
    price_path = tmp_path / "DISPATCHPRICE.parquet"
    demand.to_parquet(demand_path, index=False)
    price.to_parquet(price_path, index=False)
    return demand_path, price_path


def import_window(database: Path, bronze_root: Path, demand: Path, price: Path):
    return import_cached_historical_window(
        database,
        bronze_root,
        demand,
        price,
        "2025-01-01 00:00:00",
        "2025-01-01 00:30:00",
        "VIC1",
    )


def test_import_creates_manifest_components_original_rows_and_silver(tmp_path: Path) -> None:
    database = tmp_path / "lake.sqlite"
    demand, price = source_files(tmp_path)
    result = import_window(database, tmp_path / "bronze", demand, price)

    assert result.action == "inserted"
    assert result.component_count == 2
    assert result.bronze_source_row_count == 12
    assert result.silver_inserted == 6
    assert result.silver_unchanged == 0
    manifest_path = Path(result.manifest_path)
    assert manifest_path.is_file()
    assert hashlib.sha256(manifest_path.read_bytes()).hexdigest() == result.manifest_sha256

    with sqlite3.connect(database) as connection:
        components = connection.execute(
            """
            SELECT source_role, source_file, sha256 FROM bronze_historical_sources
            ORDER BY source_role
            """
        ).fetchall()
        raw_price = connection.execute(
            """
            SELECT raw_record_json FROM bronze_rows
            WHERE source_table = 'PRICE' ORDER BY row_number LIMIT 1
            """
        ).fetchone()[0]
        silver = connection.execute(
            """
            SELECT COUNT(*), MIN(interval_end_aemo), MAX(interval_end_aemo),
                   MIN(quality_flags_json), MIN(transformation_version)
            FROM silver_dispatch_5m
            """
        ).fetchone()
    assert [item[0] for item in components] == ["demand", "price"]
    assert all(len(item[2]) == 64 for item in components)
    assert json.loads(raw_price)["RRP"] == "100.12345"
    assert silver == (
        6,
        "2025-01-01T00:05:00+10:00",
        "2025-01-01T00:30:00+10:00",
        json.dumps([PROXY_FLAG]),
        "silver-historical-v1",
    )


def test_historical_import_is_idempotent(tmp_path: Path) -> None:
    database = tmp_path / "lake.sqlite"
    demand, price = source_files(tmp_path)
    first = import_window(database, tmp_path / "bronze", demand, price)
    second = import_window(database, tmp_path / "bronze", demand, price)

    assert first.action == "inserted"
    assert second.action == "unchanged"
    assert second.silver_inserted == 0
    assert second.silver_unchanged == 6
    with sqlite3.connect(database) as connection:
        counts = connection.execute(
            """
            SELECT
                (SELECT COUNT(*) FROM bronze_reports),
                (SELECT COUNT(*) FROM bronze_historical_sources),
                (SELECT COUNT(*) FROM bronze_rows),
                (SELECT COUNT(*) FROM silver_dispatch_5m)
            """
        ).fetchone()
    assert counts == (1, 2, 12, 6)


def test_quality_audit_verifies_historical_component_checksums(tmp_path: Path) -> None:
    database = tmp_path / "lake.sqlite"
    demand, price = source_files(tmp_path)
    import_window(database, tmp_path / "bronze", demand, price)
    gold_end = datetime(2025, 1, 1, 0, 30, tzinfo=AEMO_TIME)
    aggregate_demand_30m(database, gold_end)
    start = datetime(2025, 1, 1, 0, 5, tzinfo=AEMO_TIME)

    passed = run_data_quality(database, start, gold_end)
    assert passed.status == "pass"
    assert passed.lineage_coverage_ratio == 1.0

    price.write_bytes(b"tampered")
    failed = run_data_quality(database, start, gold_end)
    assert failed.status == "fail"
    assert failed.action == "updated"
    assert failed.lineage_coverage_ratio == 0.0
    issues = failed.report["findings"]["lineage_issues"]
    assert len(issues) == 1
    assert issues[0]["source_file"].startswith("HISTORICAL_DISPATCH_VIC1_")
    assert issues[0]["reason"] == "historical_price_bronze_checksum_mismatch"
