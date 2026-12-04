import hashlib
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from gridsight.gold import aggregate_demand_30m
from gridsight.lake import connect_lake
from gridsight.live import AEMO_TIME
from gridsight.model_export import export_model_datasets
from gridsight.quality import run_data_quality


def certified_database(tmp_path: Path) -> tuple[Path, str]:
    database = tmp_path / "lake.sqlite"
    raw_file = tmp_path / "source.zip"
    content = b"certified source"
    raw_file.write_bytes(content)
    end = datetime(2025, 1, 1, 10, 0, tzinfo=UTC)
    intervals = [end - timedelta(minutes=5 * offset) for offset in range(5, -1, -1)]
    with connect_lake(database) as connection:
        connection.execute(
            """
            INSERT INTO bronze_reports (
                source_file, source_url, sha256, report_created_at_utc,
                first_fetched_at_utc, last_fetched_at_utc, byte_count,
                raw_object_path, parse_status, inserted_at_utc, updated_at_utc
            ) VALUES ('source.zip', 'https://example.test/source.zip', ?, ?, ?, ?, ?, ?,
                      'parsed', ?, ?)
            """,
            (
                hashlib.sha256(content).hexdigest(),
                end.isoformat(),
                end.isoformat(),
                end.isoformat(),
                len(content),
                str(raw_file),
                end.isoformat(),
                end.isoformat(),
            ),
        )
        for index, interval in enumerate(intervals):
            connection.execute(
                """
                INSERT INTO silver_dispatch_5m (
                    region, interval_end_utc, interval_end_aemo, demand_mw,
                    rrp_aud_mwh, report_created_at_utc, source_file, quality_status,
                    quality_flags_json, transformation_version, inserted_at_utc,
                    updated_at_utc
                ) VALUES ('VIC1', ?, ?, ?, ?, ?, 'source.zip', 'pass', '[]',
                          'silver-historical-v1', ?, ?)
                """,
                (
                    interval.isoformat(),
                    interval.astimezone(AEMO_TIME).isoformat(),
                    5000 + index,
                    100 + index,
                    interval.isoformat(),
                    interval.isoformat(),
                    interval.isoformat(),
                ),
            )
    gold_end = end.astimezone(AEMO_TIME)
    aggregate_demand_30m(database, gold_end)
    quality = run_data_quality(database, intervals[0].astimezone(AEMO_TIME), gold_end)
    assert quality.status == "pass"
    return database, quality.quality_run_id


def test_export_is_deterministic_and_bound_to_quality_run(tmp_path: Path) -> None:
    database, quality_run_id = certified_database(tmp_path)
    output = tmp_path / "model"

    first = export_model_datasets(database, quality_run_id, "test-v1", output)
    second = export_model_datasets(database, quality_run_id, "test-v1", output)

    assert first.action == "inserted"
    assert second.action == "unchanged"
    assert first.export_id == second.export_id
    assert first.demand_rows == 1
    assert first.price_risk_rows == 6
    assert Path(first.demand_path).read_bytes() == Path(second.demand_path).read_bytes()
    metadata = json.loads(Path(first.metadata_path).read_text())
    assert metadata["quality_run_id"] == quality_run_id
    assert metadata["datasets"]["demand_30m"]["rows"] == 1
    assert metadata["datasets"]["price_risk_5m"]["rows"] == 6
    assert metadata["datasets"]["demand_30m"]["sha256"] == first.demand_sha256
    assert metadata["datasets"]["price_risk_5m"]["sha256"] == first.price_risk_sha256


def test_export_rejects_failed_or_stale_certification(tmp_path: Path) -> None:
    database, quality_run_id = certified_database(tmp_path)
    with connect_lake(database) as connection:
        connection.execute(
            "UPDATE data_quality_runs SET status = 'fail' WHERE quality_run_id = ?",
            (quality_run_id,),
        )
    with pytest.raises(ValueError, match="must pass"):
        export_model_datasets(database, quality_run_id, "test-v1", tmp_path / "model")

    with connect_lake(database) as connection:
        connection.execute(
            "UPDATE data_quality_runs SET status = 'pass' WHERE quality_run_id = ?",
            (quality_run_id,),
        )
        connection.execute("DELETE FROM silver_dispatch_5m WHERE interval_end_utc = (SELECT MIN(interval_end_utc) FROM silver_dispatch_5m)")
    with pytest.raises(ValueError, match="row count changed"):
        export_model_datasets(database, quality_run_id, "test-v1", tmp_path / "model")


@pytest.mark.parametrize("version", ["../escape", "bad version", ""])
def test_export_rejects_unsafe_dataset_version(tmp_path: Path, version: str) -> None:
    database, quality_run_id = certified_database(tmp_path)
    with pytest.raises(ValueError, match="dataset_version"):
        export_model_datasets(database, quality_run_id, version, tmp_path / "model")
