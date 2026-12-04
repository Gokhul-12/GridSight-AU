import sqlite3
from pathlib import Path

import pytest


def schema_sql() -> str:
    return Path("schemas/v2_data_layers.sql").read_text()


def connection() -> sqlite3.Connection:
    database = sqlite3.connect(":memory:")
    database.executescript(schema_sql())
    return database


def insert_report(database: sqlite3.Connection) -> None:
    database.execute(
        """
        INSERT INTO bronze_reports VALUES (
            'report.zip', 'https://nemweb.example/report.zip',
            'aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa',
            '2026-11-18T07:50:13+00:00', '2026-11-18T07:50:20+00:00',
            '2026-11-18T07:50:20+00:00', 20000,
            'data/bronze/2026/11/18/report.zip', 'parsed', NULL,
            '2026-11-18T07:50:20+00:00', '2026-11-18T07:50:20+00:00'
        )
        """
    )


def test_schema_accepts_lineaged_bronze_silver_and_gold_records() -> None:
    with connection() as database:
        insert_report(database)
        database.execute(
            """
            INSERT INTO bronze_rows VALUES (
                'report.zip', 1, 'PRICE', '5', '{"REGIONID":"VIC1","RRP":"114.06"}',
                '2026-11-18T07:50:20+00:00'
            )
            """
        )
        database.execute(
            """
            INSERT INTO silver_dispatch_5m VALUES (
                'VIC1', '2026-11-18T07:55:00+00:00', '2026-11-18T17:55:00+10:00',
                5607.79, 114.06, '2026-11-18T07:50:13+00:00', 'report.zip',
                'pass', '[]', 'silver-v1',
                '2026-11-18T07:50:20+00:00', '2026-11-18T07:50:20+00:00'
            )
            """
        )
        database.execute(
            """
            INSERT INTO gold_demand_30m VALUES (
                'VIC1', '2026-11-18T08:00:00+00:00', '2026-11-18T18:00:00+10:00',
                5600, 5500, 5700, 5650, 6, 1.0, 1, '[]', 'gold-demand-v1',
                '2026-11-18T08:01:00+00:00'
            )
            """
        )
        assert database.execute("SELECT COUNT(*) FROM silver_dispatch_5m").fetchone()[0] == 1


def test_silver_requires_bronze_lineage_and_unique_interval() -> None:
    with connection() as database:
        values = (
            "VIC1",
            "2026-11-18T07:55:00+00:00",
            "2026-11-18T17:55:00+10:00",
            5607.79,
            114.06,
            "2026-11-18T07:50:13+00:00",
            "missing.zip",
            "pass",
            "[]",
            "silver-v1",
            "2026-11-18T07:50:20+00:00",
            "2026-11-18T07:50:20+00:00",
        )
        placeholders = ",".join("?" for _ in values)
        with pytest.raises(sqlite3.IntegrityError, match="FOREIGN KEY"):
            database.execute(f"INSERT INTO silver_dispatch_5m VALUES ({placeholders})", values)

        insert_report(database)
        lineaged_values = (*values[:6], "report.zip", *values[7:])
        database.execute(
            f"INSERT INTO silver_dispatch_5m VALUES ({placeholders})", lineaged_values
        )
        with pytest.raises(sqlite3.IntegrityError, match="UNIQUE"):
            database.execute(
                f"INSERT INTO silver_dispatch_5m VALUES ({placeholders})", lineaged_values
            )


@pytest.mark.parametrize("invalid_region", ["VIC", "MEL1", "vic1"])
def test_silver_rejects_invalid_region_identifiers(invalid_region: str) -> None:
    with connection() as database:
        insert_report(database)
        with pytest.raises(sqlite3.IntegrityError, match="CHECK"):
            database.execute(
                """
                INSERT INTO silver_dispatch_5m VALUES (
                    ?, '2026-11-18T07:55:00+00:00', '2026-11-18T17:55:00+10:00',
                    5607.79, 114.06, '2026-11-18T07:50:13+00:00', 'report.zip',
                    'pass', '[]', 'silver-v1',
                    '2026-11-18T07:50:20+00:00', '2026-11-18T07:50:20+00:00'
                )
                """,
                (invalid_region,),
            )


def test_gold_complete_interval_requires_all_six_source_intervals() -> None:
    with connection() as database, pytest.raises(sqlite3.IntegrityError, match="CHECK"):
        database.execute(
            """
            INSERT INTO gold_demand_30m VALUES (
                'VIC1', '2026-11-18T08:00:00+00:00', '2026-11-18T18:00:00+10:00',
                5600, 5500, 5700, 5650, 5, 1.0, 1, '[]', 'gold-demand-v1',
                '2026-11-18T08:01:00+00:00'
            )
            """
        )

