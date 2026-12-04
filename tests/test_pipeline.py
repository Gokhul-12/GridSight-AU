import io
import sqlite3
import zipfile
from datetime import UTC, datetime
from functools import partial
from pathlib import Path

import pytest

from gridsight.live import DownloadedReport
from gridsight.live_cycle import run_live_cycle
from gridsight.pipeline import PipelineStageError, run_latest_pipeline

SAMPLE_CSV = """C,NEMP.WORLD,DISPATCHIS,AEMO,PUBLIC,2026/11/18,17:50:13,123
I,DISPATCH,PRICE,5,SETTLEMENTDATE,RUNNO,REGIONID,DISPATCHINTERVAL,INTERVENTION,RRP
D,DISPATCH,PRICE,5,"2026/11/18 17:55:00",1,VIC1,20261118175,0,-0.56
I,DISPATCH,REGIONSUM,9,SETTLEMENTDATE,RUNNO,REGIONID,DISPATCHINTERVAL,INTERVENTION,TOTALDEMAND
D,DISPATCH,REGIONSUM,9,"2026/11/18 17:55:00",1,VIC1,20261118175,0,4190.12
C,"END OF REPORT",6
"""


def _zipped(csv_text: str) -> bytes:
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("PUBLIC_DISPATCHIS_202611181755_123.CSV", csv_text)
    return output.getvalue()


def _report(csv_text: str = SAMPLE_CSV) -> DownloadedReport:
    return DownloadedReport(
        source_file="PUBLIC_DISPATCHIS_202611181755_123.zip",
        source_url="https://nemweb.example/PUBLIC_DISPATCHIS_202611181755_123.zip",
        content=_zipped(csv_text),
        fetched_at=datetime(2026, 11, 18, 7, 50, 20, tzinfo=UTC),
    )


def test_pipeline_completes_all_stages_and_is_idempotent(tmp_path: Path) -> None:
    database = tmp_path / "lake.sqlite"
    raw_root = tmp_path / "raw"

    first = run_latest_pipeline(database, raw_root, fetcher=_report)
    second = run_latest_pipeline(database, raw_root, fetcher=_report)

    assert first.status == second.status == "completed"
    assert (first.bronze.action, first.bronze_parse.action, first.silver.action) == (
        "inserted",
        "parsed",
        "inserted",
    )
    assert (second.bronze.action, second.bronze_parse.action, second.silver.action) == (
        "unchanged",
        "unchanged",
        "unchanged",
    )
    with sqlite3.connect(database) as connection:
        counts = connection.execute(
            """
            SELECT
                (SELECT COUNT(*) FROM bronze_reports),
                (SELECT COUNT(*) FROM bronze_rows),
                (SELECT COUNT(*) FROM silver_dispatch_5m),
                (SELECT COUNT(*) FROM gold_demand_30m)
            """
        ).fetchone()
    assert counts == (1, 2, 1, 0)


def test_live_cycle_refreshes_elapsed_gold_and_withholds_unready_scores(
    tmp_path: Path, monkeypatch
) -> None:
    class FixedClock(datetime):
        @classmethod
        def now(cls, tz):
            return datetime(2099, 11, 18, 8, 1, tzinfo=UTC).astimezone(tz)

    def future_report():
        from dataclasses import replace

        report = _report(SAMPLE_CSV.replace("2026", "2099"))
        return replace(report, source_file=report.source_file.replace("2026", "2099"))

    monkeypatch.setattr("gridsight.live_cycle.datetime", FixedClock)
    monkeypatch.setattr(
        "gridsight.live_cycle.run_latest_pipeline",
        partial(run_latest_pipeline, fetcher=future_report),
    )
    args = (tmp_path / "lake.sqlite", tmp_path / "raw", tmp_path / "d", tmp_path / "p")
    first = run_live_cycle(*args)
    second = run_live_cycle(*args)

    assert first["status"] == second["status"] == "gated"
    assert first["gold"][0]["action"] == "inserted"
    assert not first["gold"][0]["is_complete"]
    assert second["gold"][0]["action"] == "unchanged"
    assert second["ingestion"]["silver"]["action"] == "unchanged"
    assert first["scores"]["demand"]["status"] == "incomplete_history"
    assert first["scores"]["price-risk"]["status"] == "stale_input"
    assert all(score["prediction"] is None for score in first["scores"].values())


def test_fetch_failure_is_stage_aware_and_creates_no_database(tmp_path: Path) -> None:
    def fail_fetch() -> DownloadedReport:
        raise TimeoutError("AEMO timed out")

    database = tmp_path / "lake.sqlite"
    with pytest.raises(PipelineStageError, match="failed at fetch") as error:
        run_latest_pipeline(database, tmp_path / "raw", fetcher=fail_fetch)

    assert error.value.stage == "fetch"
    assert error.value.source_file is None
    assert isinstance(error.value.__cause__, TimeoutError)
    assert not database.exists()


def test_parse_failure_preserves_report_and_records_rejection(tmp_path: Path) -> None:
    malformed = SAMPLE_CSV.replace(
        'D,DISPATCH,PRICE,5,"2026/11/18 17:55:00",1,VIC1,20261118175,0,-0.56',
        'D,DISPATCH,PRICE,5,"2026/11/18 17:55:00",1,VIC1',
    )
    database = tmp_path / "lake.sqlite"

    with pytest.raises(PipelineStageError, match="failed at bronze_parse") as error:
        run_latest_pipeline(database, tmp_path / "raw", fetcher=lambda: _report(malformed))

    assert error.value.source_file == _report().source_file
    with sqlite3.connect(database) as connection:
        status, raw_path, bronze_rows, silver_rows = connection.execute(
            """
            SELECT
                (SELECT parse_status FROM bronze_reports),
                (SELECT raw_object_path FROM bronze_reports),
                (SELECT COUNT(*) FROM bronze_rows),
                (SELECT COUNT(*) FROM silver_dispatch_5m)
            """
        ).fetchone()
    assert status == "rejected"
    assert Path(raw_path).exists()
    assert bronze_rows == silver_rows == 0


def test_silver_failure_keeps_parsed_bronze_checkpoint(tmp_path: Path) -> None:
    unsupported = SAMPLE_CSV.replace("I,DISPATCH,PRICE,5,", "I,DISPATCH,PRICE,6,").replace(
        "D,DISPATCH,PRICE,5,", "D,DISPATCH,PRICE,6,"
    )
    database = tmp_path / "lake.sqlite"

    with pytest.raises(PipelineStageError, match="failed at silver_transform") as error:
        run_latest_pipeline(database, tmp_path / "raw", fetcher=lambda: _report(unsupported))

    assert error.value.cause.__class__.__name__ == "UnsupportedSchemaVersionError"
    with sqlite3.connect(database) as connection:
        status, bronze_rows, silver_rows = connection.execute(
            """
            SELECT
                (SELECT parse_status FROM bronze_reports),
                (SELECT COUNT(*) FROM bronze_rows),
                (SELECT COUNT(*) FROM silver_dispatch_5m)
            """
        ).fetchone()
    assert status == "parsed"
    assert bronze_rows == 2
    assert silver_rows == 0
