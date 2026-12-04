from pathlib import Path
from types import SimpleNamespace

import pytest

from gridsight.backfill import BackfillPlanError, build_backfill_plan, run_backfill


def create_pair(cache: Path, month: str) -> None:
    stamp = month.replace("-", "") + "010000"
    (cache / f"PUBLIC_ARCHIVE#DISPATCHREGIONSUM#FILE01#{stamp}.parquet").write_bytes(b"d")
    (cache / f"PUBLIC_ARCHIVE#DISPATCHPRICE#FILE01#{stamp}.parquet").write_bytes(b"p")


def pipeline_result(status: str = "passed"):
    return SimpleNamespace(
        status=status,
        historical_import=SimpleNamespace(action="inserted", silver_inserted=10, silver_unchanged=0),
        gold=SimpleNamespace(inserted=2, updated=0, unchanged=0),
        quality=SimpleNamespace(action="inserted", status="pass" if status == "passed" else "fail"),
    )


def quality_result(status: str = "pass"):
    return SimpleNamespace(
        status=status,
        quality_run_id="quality-id",
        expected_intervals=20,
        actual_intervals=20,
        gold_windows_complete=4,
    )


def test_dry_run_plans_pairs_without_creating_database(tmp_path: Path) -> None:
    cache = tmp_path / "cache"
    cache.mkdir()
    create_pair(cache, "2025-03")
    create_pair(cache, "2025-04")
    database = tmp_path / "lake.sqlite"

    result = run_backfill(
        database,
        tmp_path / "bronze",
        cache,
        "2025-03",
        "2025-04",
        dry_run=True,
    )

    assert result.status == "planned"
    assert result.months_planned == 2
    assert [item.month for item in result.plan] == ["2025-03", "2025-04"]
    assert all(item.ready for item in result.plan)
    assert not database.exists()


def test_incomplete_plan_is_reported_and_execution_refuses_writes(tmp_path: Path) -> None:
    cache = tmp_path / "cache"
    cache.mkdir()
    create_pair(cache, "2025-03")
    price = cache / "PUBLIC_ARCHIVE#DISPATCHPRICE#FILE01#202503010000.parquet"
    price.unlink()

    plan = build_backfill_plan(cache, "2025-03", "2025-04")
    assert [item.ready for item in plan] == [False, False]
    with pytest.raises(BackfillPlanError, match="2025-03.*2025-04"):
        run_backfill(
            tmp_path / "lake.sqlite",
            tmp_path / "bronze",
            cache,
            "2025-03",
            "2025-04",
        )
    assert not (tmp_path / "lake.sqlite").exists()


def test_runner_processes_in_order_and_certifies_combined_range(tmp_path: Path) -> None:
    cache = tmp_path / "cache"
    cache.mkdir()
    create_pair(cache, "2025-03")
    create_pair(cache, "2025-04")
    months: list[str] = []
    quality_windows: list[tuple[object, object]] = []

    def month_runner(*args):
        months.append(args[4][:7])
        return pipeline_result()

    def combined_quality(_database, start, end, _region):
        quality_windows.append((start, end))
        return quality_result()

    result = run_backfill(
        tmp_path / "lake.sqlite",
        tmp_path / "bronze",
        cache,
        "2025-03",
        "2025-04",
        month_runner=month_runner,
        quality_runner=combined_quality,
    )

    assert result.status == "passed"
    assert result.months_processed == result.months_passed == 2
    assert months == ["2025-03", "2025-04"]
    assert len(quality_windows) == 1
    assert quality_windows[0][0].isoformat() == "2025-03-01T00:05:00+10:00"
    assert quality_windows[0][1].isoformat() == "2025-05-01T00:00:00+10:00"


def test_runner_stops_before_later_month_after_quality_failure(tmp_path: Path) -> None:
    cache = tmp_path / "cache"
    cache.mkdir()
    for month in ("2025-03", "2025-04", "2025-05"):
        create_pair(cache, month)
    calls = 0

    def month_runner(*_args):
        nonlocal calls
        calls += 1
        return pipeline_result("passed" if calls == 1 else "failed_quality")

    result = run_backfill(
        tmp_path / "lake.sqlite",
        tmp_path / "bronze",
        cache,
        "2025-03",
        "2025-05",
        month_runner=month_runner,
    )

    assert result.status == "stopped_quality_failure"
    assert result.months_processed == 2
    assert result.months_passed == 1
    assert calls == 2
