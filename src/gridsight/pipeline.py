from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from gridsight.bronze import (
    BronzeParseResult,
    BronzeResult,
    parse_preserved_bronze_report,
    preserve_bronze_report,
)
from gridsight.live import DownloadedReport, fetch_latest_report
from gridsight.silver import SilverResult, transform_bronze_report_to_silver


class PipelineStageError(RuntimeError):
    """Identify the failed checkpoint while preserving the original exception."""

    def __init__(self, stage: str, source_file: str | None, cause: Exception) -> None:
        self.stage = stage
        self.source_file = source_file
        self.cause = cause
        source = f" for {source_file}" if source_file else ""
        super().__init__(f"Pipeline failed at {stage}{source}: {cause}")


@dataclass(frozen=True)
class PipelineResult:
    status: str
    source_file: str
    region: str
    bronze: BronzeResult
    bronze_parse: BronzeParseResult
    silver: SilverResult
    completed_at_utc: str


def run_latest_pipeline(
    database_path: str | Path,
    raw_root: str | Path,
    region: str = "VIC1",
    fetcher: Callable[[], DownloadedReport] = fetch_latest_report,
) -> PipelineResult:
    """Run one latest AEMO report through restartable Bronze and Silver checkpoints."""
    source_file: str | None = None
    try:
        report = fetcher()
        source_file = report.source_file
    except Exception as exc:
        raise PipelineStageError("fetch", source_file, exc) from exc

    try:
        bronze = preserve_bronze_report(database_path, raw_root, report)
    except Exception as exc:
        raise PipelineStageError("bronze_preserve", source_file, exc) from exc

    try:
        bronze_parse = parse_preserved_bronze_report(database_path, source_file)
    except Exception as exc:
        raise PipelineStageError("bronze_parse", source_file, exc) from exc

    try:
        silver = transform_bronze_report_to_silver(database_path, source_file, region)
    except Exception as exc:
        raise PipelineStageError("silver_transform", source_file, exc) from exc

    return PipelineResult(
        status="completed",
        source_file=source_file,
        region=region.upper(),
        bronze=bronze,
        bronze_parse=bronze_parse,
        silver=silver,
        completed_at_utc=datetime.now(UTC).isoformat(),
    )
