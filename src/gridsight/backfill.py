from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from gridsight.historical_pipeline import (
    HistoricalPipelineResult,
    HistoricalPipelineStageError,
    run_historical_pipeline,
)
from gridsight.live import AEMO_TIME
from gridsight.quality import QualityRunResult, run_data_quality

DEMAND_PREFIX = "PUBLIC_ARCHIVE#DISPATCHREGIONSUM#FILE01#"
PRICE_PREFIX = "PUBLIC_ARCHIVE#DISPATCHPRICE#FILE01#"


class BackfillPlanError(ValueError):
    """Raised when a requested backfill cannot be mapped to complete cache pairs."""


class BackfillMonthError(RuntimeError):
    """Identify the month and checkpoint that failed during a backfill."""

    def __init__(self, month: str, stage: str, cause: Exception) -> None:
        self.month = month
        self.stage = stage
        self.cause = cause
        super().__init__(f"Backfill failed for {month} at {stage}: {cause}")


@dataclass(frozen=True)
class BackfillPlanItem:
    month: str
    start_exclusive_aemo: str
    end_inclusive_aemo: str
    demand_path: str
    price_path: str
    demand_exists: bool
    price_exists: bool
    ready: bool


@dataclass(frozen=True)
class BackfillMonthResult:
    month: str
    status: str
    manifest_action: str
    silver_inserted: int
    silver_unchanged: int
    gold_inserted: int
    gold_updated: int
    gold_unchanged: int
    quality_action: str
    quality_status: str


@dataclass(frozen=True)
class BackfillResult:
    status: str
    dry_run: bool
    start_month: str
    end_month: str
    plan: tuple[BackfillPlanItem, ...]
    month_results: tuple[BackfillMonthResult, ...]
    months_planned: int
    months_processed: int
    months_passed: int
    final_quality_run_id: str | None
    final_quality_status: str | None
    final_expected_intervals: int | None
    final_actual_intervals: int | None
    final_gold_windows: int | None


def _parse_month(value: str) -> datetime:
    try:
        parsed = datetime.strptime(value, "%Y-%m")
    except ValueError as exc:
        raise BackfillPlanError(f"Month must use YYYY-MM format: {value!r}") from exc
    return parsed.replace(tzinfo=AEMO_TIME)


def _next_month(value: datetime) -> datetime:
    if value.month == 12:
        return value.replace(year=value.year + 1, month=1)
    return value.replace(month=value.month + 1)


def build_backfill_plan(
    cache_dir: str | Path,
    start_month: str,
    end_month: str,
) -> tuple[BackfillPlanItem, ...]:
    """Build an inclusive chronological plan of cached monthly AEMO source pairs."""
    start = _parse_month(start_month)
    end = _parse_month(end_month)
    if end < start:
        raise BackfillPlanError("Backfill end month must not precede start month")
    cache = Path(cache_dir)
    items: list[BackfillPlanItem] = []
    current = start
    while current <= end:
        following = _next_month(current)
        stamp = current.strftime("%Y%m010000")
        demand = cache / f"{DEMAND_PREFIX}{stamp}.parquet"
        price = cache / f"{PRICE_PREFIX}{stamp}.parquet"
        demand_exists = demand.is_file()
        price_exists = price.is_file()
        items.append(
            BackfillPlanItem(
                month=current.strftime("%Y-%m"),
                start_exclusive_aemo=current.strftime("%Y-%m-%d %H:%M:%S"),
                end_inclusive_aemo=following.strftime("%Y-%m-%d %H:%M:%S"),
                demand_path=str(demand),
                price_path=str(price),
                demand_exists=demand_exists,
                price_exists=price_exists,
                ready=demand_exists and price_exists,
            )
        )
        current = following
    return tuple(items)


def run_backfill(
    database_path: str | Path,
    bronze_root: str | Path,
    cache_dir: str | Path,
    start_month: str,
    end_month: str,
    region: str = "VIC1",
    dry_run: bool = False,
    month_runner: Callable[..., HistoricalPipelineResult] = run_historical_pipeline,
    quality_runner: Callable[..., QualityRunResult] = run_data_quality,
) -> BackfillResult:
    """Run or plan sequential monthly pipelines with stop-on-failure semantics."""
    plan = build_backfill_plan(cache_dir, start_month, end_month)
    if dry_run:
        return BackfillResult(
            status="planned" if all(item.ready for item in plan) else "plan_incomplete",
            dry_run=True,
            start_month=start_month,
            end_month=end_month,
            plan=plan,
            month_results=(),
            months_planned=len(plan),
            months_processed=0,
            months_passed=0,
            final_quality_run_id=None,
            final_quality_status=None,
            final_expected_intervals=None,
            final_actual_intervals=None,
            final_gold_windows=None,
        )
    missing = [item.month for item in plan if not item.ready]
    if missing:
        raise BackfillPlanError(f"Missing demand or price cache files for months: {missing}")

    month_results: list[BackfillMonthResult] = []
    for item in plan:
        try:
            result = month_runner(
                database_path,
                bronze_root,
                item.demand_path,
                item.price_path,
                item.start_exclusive_aemo,
                item.end_inclusive_aemo,
                region,
            )
        except HistoricalPipelineStageError as exc:
            raise BackfillMonthError(item.month, exc.stage, exc.cause) from exc
        summary = BackfillMonthResult(
            month=item.month,
            status=result.status,
            manifest_action=result.historical_import.action,
            silver_inserted=result.historical_import.silver_inserted,
            silver_unchanged=result.historical_import.silver_unchanged,
            gold_inserted=result.gold.inserted,
            gold_updated=result.gold.updated,
            gold_unchanged=result.gold.unchanged,
            quality_action=result.quality.action,
            quality_status=result.quality.status,
        )
        month_results.append(summary)
        if result.status != "passed":
            return BackfillResult(
                status="stopped_quality_failure",
                dry_run=False,
                start_month=start_month,
                end_month=end_month,
                plan=plan,
                month_results=tuple(month_results),
                months_planned=len(plan),
                months_processed=len(month_results),
                months_passed=sum(item.status == "passed" for item in month_results),
                final_quality_run_id=None,
                final_quality_status=None,
                final_expected_intervals=None,
                final_actual_intervals=None,
                final_gold_windows=None,
            )

    first = _parse_month(start_month)
    final_end = _next_month(_parse_month(end_month))
    first_silver = first.replace(minute=5)
    try:
        final_quality = quality_runner(database_path, first_silver, final_end, region)
    except Exception as exc:
        raise BackfillMonthError("combined", "quality_run", exc) from exc
    return BackfillResult(
        status="passed" if final_quality.status == "pass" else "failed_combined_quality",
        dry_run=False,
        start_month=start_month,
        end_month=end_month,
        plan=plan,
        month_results=tuple(month_results),
        months_planned=len(plan),
        months_processed=len(month_results),
        months_passed=sum(item.status == "passed" for item in month_results),
        final_quality_run_id=final_quality.quality_run_id,
        final_quality_status=final_quality.status,
        final_expected_intervals=final_quality.expected_intervals,
        final_actual_intervals=final_quality.actual_intervals,
        final_gold_windows=final_quality.gold_windows_complete,
    )
