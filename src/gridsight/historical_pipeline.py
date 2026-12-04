from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

from gridsight.gold import GoldDemandRangeResult, aggregate_demand_range
from gridsight.historical import HistoricalImportResult, import_cached_historical_window
from gridsight.live import AEMO_TIME
from gridsight.quality import QualityRunResult, parse_quality_aemo_time, run_data_quality


class HistoricalPipelineStageError(RuntimeError):
    """Identify the failed historical checkpoint while preserving its cause."""

    def __init__(self, stage: str, cause: Exception) -> None:
        self.stage = stage
        self.cause = cause
        super().__init__(f"Historical pipeline failed at {stage}: {cause}")


@dataclass(frozen=True)
class HistoricalPipelineResult:
    status: str
    region: str
    window_start_aemo: str
    window_end_aemo: str
    historical_import: HistoricalImportResult
    gold: GoldDemandRangeResult
    quality: QualityRunResult


def _parse_window_value(value: str) -> datetime:
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=AEMO_TIME)
    return parse_quality_aemo_time(parsed.isoformat())


def run_historical_pipeline(
    database_path: str | Path,
    bronze_root: str | Path,
    demand_path: str | Path,
    price_path: str | Path,
    start: str,
    end: str,
    region: str = "VIC1",
) -> HistoricalPipelineResult:
    """Run restartable historical import, Gold aggregation and quality certification."""
    try:
        start_aemo = _parse_window_value(start)
        end_aemo = _parse_window_value(end)
    except Exception as exc:
        raise HistoricalPipelineStageError("validate_window", exc) from exc

    try:
        imported = import_cached_historical_window(
            database_path,
            bronze_root,
            demand_path,
            price_path,
            start,
            end,
            region,
        )
    except Exception as exc:
        raise HistoricalPipelineStageError("historical_import", exc) from exc

    # Historical extraction uses `(start, end]`, so the first expected endpoint is start + 5m.
    first_silver_endpoint = start_aemo + timedelta(minutes=5)
    try:
        gold = aggregate_demand_range(database_path, first_silver_endpoint, end_aemo, region)
    except Exception as exc:
        raise HistoricalPipelineStageError("gold_aggregation", exc) from exc

    try:
        quality = run_data_quality(database_path, first_silver_endpoint, end_aemo, region)
    except Exception as exc:
        raise HistoricalPipelineStageError("quality_run", exc) from exc

    return HistoricalPipelineResult(
        status="passed" if quality.status == "pass" else "failed_quality",
        region=region.upper(),
        window_start_aemo=first_silver_endpoint.isoformat(),
        window_end_aemo=end_aemo.isoformat(),
        historical_import=imported,
        gold=gold,
        quality=quality,
    )
