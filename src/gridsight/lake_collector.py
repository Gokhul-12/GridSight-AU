from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import datetime
from itertools import pairwise
from pathlib import Path
from typing import Any

from gridsight.lake import connect_lake
from gridsight.live import DownloadedReport, fetch_latest_report
from gridsight.pipeline import PipelineStageError, run_latest_pipeline
from gridsight.poller import collector_lock

FIVE_MINUTES_SECONDS = 300


@dataclass(frozen=True)
class SequenceStatus:
    observation_count: int
    consecutive_count: int
    gap_count: int
    missing_interval_count: int
    latest_interval_utc: str | None


@dataclass(frozen=True)
class CollectionResult:
    status: str
    region: str
    target_consecutive: int
    cycles: int
    sequence: SequenceStatus
    events: tuple[dict[str, Any], ...]


def get_silver_sequence_status(
    database_path: str | Path, region: str = "VIC1"
) -> SequenceStatus:
    """Measure gaps and the trailing run of distinct five-minute Silver observations."""
    region = region.upper()
    with connect_lake(database_path) as connection:
        rows = connection.execute(
            """
            SELECT interval_end_utc FROM silver_dispatch_5m
            WHERE region = ? ORDER BY interval_end_utc
            """,
            (region,),
        ).fetchall()
    intervals = [datetime.fromisoformat(row["interval_end_utc"]) for row in rows]
    if not intervals:
        return SequenceStatus(0, 0, 0, 0, None)

    gap_count = 0
    missing_count = 0
    trailing_count = 1
    for previous, current in pairwise(intervals):
        delta_seconds = int((current - previous).total_seconds())
        if delta_seconds == FIVE_MINUTES_SECONDS:
            trailing_count += 1
        else:
            trailing_count = 1
            if delta_seconds > FIVE_MINUTES_SECONDS:
                gap_count += 1
                missing_count += delta_seconds // FIVE_MINUTES_SECONDS - 1

    return SequenceStatus(
        observation_count=len(intervals),
        consecutive_count=trailing_count,
        gap_count=gap_count,
        missing_interval_count=missing_count,
        latest_interval_utc=intervals[-1].isoformat(),
    )


def run_lake_collection(
    database_path: str | Path,
    raw_root: str | Path,
    region: str = "VIC1",
    target_consecutive: int = 6,
    max_cycles: int = 120,
    poll_seconds: float = 30.0,
    fetcher: Callable[[], DownloadedReport] = fetch_latest_report,
    sleeper: Callable[[float], None] = time.sleep,
    event_sink: Callable[[dict[str, Any]], None] | None = None,
) -> CollectionResult:
    """Collect until Silver has a target trailing sequence or the cycle bound is reached."""
    if target_consecutive < 1:
        raise ValueError("target_consecutive must be at least 1")
    if max_cycles < 1:
        raise ValueError("max_cycles must be at least 1")
    if poll_seconds <= 0:
        raise ValueError("poll_seconds must be positive")

    region = region.upper()
    database = Path(database_path)
    lock_path = Path(f"{database}.lake-collector.lock")
    events: list[dict[str, Any]] = []
    sequence = get_silver_sequence_status(database, region)
    if sequence.consecutive_count >= target_consecutive:
        return CollectionResult(
            "completed", region, target_consecutive, 0, sequence, tuple(events)
        )

    with collector_lock(lock_path):
        for cycle in range(1, max_cycles + 1):
            started = time.monotonic()
            try:
                pipeline = run_latest_pipeline(
                    database,
                    raw_root,
                    region,
                    fetcher=fetcher,
                )
                sequence = get_silver_sequence_status(database, region)
                event: dict[str, Any] = {
                    "cycle": cycle,
                    "status": "ok",
                    "source_file": pipeline.source_file,
                    "bronze_action": pipeline.bronze.action,
                    "parse_action": pipeline.bronze_parse.action,
                    "silver_action": pipeline.silver.action,
                    "interval_end_utc": pipeline.silver.interval_end_utc,
                    "consecutive_count": sequence.consecutive_count,
                    "target_consecutive": target_consecutive,
                    "gap_count": sequence.gap_count,
                    "missing_interval_count": sequence.missing_interval_count,
                }
            except PipelineStageError as exc:
                event = {
                    "cycle": cycle,
                    "status": "error",
                    "stage": exc.stage,
                    "source_file": exc.source_file,
                    "error_type": type(exc.cause).__name__,
                    "error": str(exc.cause),
                    "consecutive_count": sequence.consecutive_count,
                    "target_consecutive": target_consecutive,
                }

            events.append(event)
            if event_sink is not None:
                event_sink(event)
            if sequence.consecutive_count >= target_consecutive:
                return CollectionResult(
                    "completed", region, target_consecutive, cycle, sequence, tuple(events)
                )
            if cycle < max_cycles:
                elapsed = time.monotonic() - started
                sleeper(max(0.0, poll_seconds - elapsed))

    return CollectionResult(
        "exhausted", region, target_consecutive, max_cycles, sequence, tuple(events)
    )


def collection_summary(result: CollectionResult) -> dict[str, Any]:
    """Return the final result without duplicating the streamed cycle events."""
    return {
        "status": result.status,
        "region": result.region,
        "target_consecutive": result.target_consecutive,
        "cycles": result.cycles,
        "sequence": asdict(result.sequence),
    }
