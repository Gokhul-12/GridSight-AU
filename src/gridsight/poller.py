from __future__ import annotations

import fcntl
import json
import sqlite3
import time
import zipfile
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import requests

from gridsight.live import LiveObservation, fetch_latest_observation
from gridsight.storage import find_missing_intervals, store_observation


class CollectorAlreadyRunning(RuntimeError):
    """Raised when another process owns the collector lock."""


TRANSIENT_ERRORS = (requests.RequestException, TimeoutError, zipfile.BadZipFile)
COLLECTOR_CYCLE_ERRORS = (*TRANSIENT_ERRORS, ValueError, sqlite3.Error, OSError)


@contextmanager
def collector_lock(lock_path: str | Path) -> Iterator[None]:
    """Hold a non-blocking process lock; the OS releases it on process exit."""
    path = Path(lock_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open("a+")
    try:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise CollectorAlreadyRunning(f"Collector lock is already held: {path}") from exc
        handle.seek(0)
        handle.truncate()
        handle.write(str(Path.cwd()))
        handle.flush()
        yield
    finally:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        finally:
            handle.close()


def fetch_with_retry(
    operation: Callable[[], LiveObservation],
    attempts: int = 3,
    base_delay_seconds: float = 1.0,
    sleeper: Callable[[float], None] = time.sleep,
) -> LiveObservation:
    """Retry transient fetch failures with bounded exponential backoff."""
    if attempts < 1:
        raise ValueError("attempts must be at least 1")
    for attempt in range(attempts):
        try:
            return operation()
        except TRANSIENT_ERRORS:
            if attempt == attempts - 1:
                raise
            sleeper(base_delay_seconds * (2**attempt))
    raise AssertionError("Retry loop ended unexpectedly")


def run_polling(
    database_path: str | Path,
    region: str = "VIC1",
    poll_seconds: float = 30.0,
    max_cycles: int | None = None,
    retry_attempts: int = 3,
    retry_base_delay_seconds: float = 1.0,
    fetcher: Callable[[str], LiveObservation] = fetch_latest_observation,
    sleeper: Callable[[float], None] = time.sleep,
    event_sink: Callable[[dict[str, Any]], None] | None = None,
) -> list[dict[str, Any]]:
    """Poll AEMO, store observations, and emit explicit cycle outcomes."""
    if poll_seconds <= 0:
        raise ValueError("poll_seconds must be positive")
    if max_cycles is not None and max_cycles < 1:
        raise ValueError("max_cycles must be at least 1 when provided")

    database = Path(database_path)
    lock_path = Path(f"{database}.collector.lock")
    events: list[dict[str, Any]] = []
    cycle = 0

    with collector_lock(lock_path):
        while max_cycles is None or cycle < max_cycles:
            cycle += 1
            started = time.monotonic()
            try:
                observation = fetch_with_retry(
                    lambda: fetcher(region),
                    attempts=retry_attempts,
                    base_delay_seconds=retry_base_delay_seconds,
                    sleeper=sleeper,
                )
                stored = store_observation(database, observation)
                gaps = find_missing_intervals(database, region)
                event: dict[str, Any] = {
                    "cycle": cycle,
                    "status": "ok",
                    "storage_action": stored.action,
                    "database_row_count": stored.row_count,
                    "market_time": observation.market_time.isoformat(),
                    "report_age_seconds": round(observation.report_age_seconds, 1),
                    "gap_count": len(gaps),
                    "missing_intervals": [gap.to_dict() for gap in gaps],
                }
            except COLLECTOR_CYCLE_ERRORS as exc:
                event = {
                    "cycle": cycle,
                    "status": "error",
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                }

            events.append(event)
            if event_sink is not None:
                event_sink(event)
            if max_cycles is not None and cycle >= max_cycles:
                break
            elapsed = time.monotonic() - started
            sleeper(max(0.0, poll_seconds - elapsed))

    return events


def print_json_event(event: dict[str, Any]) -> None:
    print(json.dumps(event, sort_keys=True), flush=True)

