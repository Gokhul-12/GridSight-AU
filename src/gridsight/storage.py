from __future__ import annotations

import math
import re
import sqlite3
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from itertools import pairwise
from pathlib import Path

from gridsight.live import LiveObservation

REGION_PATTERN = re.compile(r"^[A-Z]{2,4}1$")

SCHEMA = """
CREATE TABLE IF NOT EXISTS dispatch_observations (
    region TEXT NOT NULL,
    market_time TEXT NOT NULL,
    demand_mw REAL NOT NULL CHECK (demand_mw > 0),
    price_aud_mwh REAL NOT NULL,
    report_created_at TEXT NOT NULL,
    first_fetched_at TEXT NOT NULL,
    last_fetched_at TEXT NOT NULL,
    source_file TEXT NOT NULL,
    source_url TEXT NOT NULL,
    inserted_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (region, market_time)
);

CREATE INDEX IF NOT EXISTS idx_dispatch_market_time
ON dispatch_observations (market_time);
"""


@dataclass(frozen=True)
class StoreResult:
    action: str
    row_count: int
    observation: LiveObservation


@dataclass(frozen=True)
class MissingInterval:
    previous_time: datetime
    next_time: datetime
    missing_count: int

    def to_dict(self) -> dict[str, str | int]:
        return {
            "previous_time": self.previous_time.isoformat(),
            "next_time": self.next_time.isoformat(),
            "missing_count": self.missing_count,
        }


def _connect(database_path: str | Path) -> sqlite3.Connection:
    path = Path(database_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, timeout=10)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("PRAGMA busy_timeout=10000")
    connection.executescript(SCHEMA)
    return connection


def _validate_observation(observation: LiveObservation) -> None:
    if not REGION_PATTERN.fullmatch(observation.region):
        raise ValueError(f"Invalid NEM region: {observation.region}")
    if observation.market_time.tzinfo is None:
        raise ValueError("market_time must be timezone-aware")
    if observation.report_created_at.tzinfo is None or observation.fetched_at.tzinfo is None:
        raise ValueError("report and fetch timestamps must be timezone-aware")
    if not math.isfinite(observation.demand_mw) or observation.demand_mw <= 0:
        raise ValueError("demand_mw must be finite and positive")
    if not math.isfinite(observation.price_aud_mwh):
        raise ValueError("price_aud_mwh must be finite")


def store_observation(
    database_path: str | Path,
    observation: LiveObservation,
) -> StoreResult:
    """Insert, update, or safely ignore one regional dispatch observation."""
    _validate_observation(observation)
    now = datetime.now(UTC).isoformat()
    key = (observation.region, observation.market_time.isoformat())

    with _connect(database_path) as connection:
        connection.execute("BEGIN IMMEDIATE")
        existing = connection.execute(
            """
            SELECT * FROM dispatch_observations
            WHERE region = ? AND market_time = ?
            """,
            key,
        ).fetchone()

        if existing is None:
            connection.execute(
                """
                INSERT INTO dispatch_observations (
                    region, market_time, demand_mw, price_aud_mwh,
                    report_created_at, first_fetched_at, last_fetched_at,
                    source_file, source_url, inserted_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    observation.region,
                    observation.market_time.isoformat(),
                    observation.demand_mw,
                    observation.price_aud_mwh,
                    observation.report_created_at.isoformat(),
                    observation.fetched_at.isoformat(),
                    observation.fetched_at.isoformat(),
                    observation.source_file,
                    observation.source_url,
                    now,
                    now,
                ),
            )
            action = "inserted"
        else:
            content_matches = (
                existing["demand_mw"] == observation.demand_mw
                and existing["price_aud_mwh"] == observation.price_aud_mwh
                and existing["source_file"] == observation.source_file
                and existing["report_created_at"] == observation.report_created_at.isoformat()
            )
            existing_rank = (existing["report_created_at"], existing["source_file"])
            incoming_rank = (observation.report_created_at.isoformat(), observation.source_file)

            if content_matches:
                connection.execute(
                    """
                    UPDATE dispatch_observations SET last_fetched_at = ?
                    WHERE region = ? AND market_time = ?
                    """,
                    (observation.fetched_at.isoformat(), *key),
                )
                action = "unchanged"
            elif incoming_rank > existing_rank:
                connection.execute(
                    """
                    UPDATE dispatch_observations SET
                        demand_mw = ?, price_aud_mwh = ?, report_created_at = ?,
                        last_fetched_at = ?, source_file = ?, source_url = ?, updated_at = ?
                    WHERE region = ? AND market_time = ?
                    """,
                    (
                        observation.demand_mw,
                        observation.price_aud_mwh,
                        observation.report_created_at.isoformat(),
                        observation.fetched_at.isoformat(),
                        observation.source_file,
                        observation.source_url,
                        now,
                        *key,
                    ),
                )
                action = "updated"
            else:
                action = "stale_ignored"

        row_count = connection.execute(
            "SELECT COUNT(*) FROM dispatch_observations"
        ).fetchone()[0]

    return StoreResult(action=action, row_count=row_count, observation=observation)


def get_observation_count(database_path: str | Path) -> int:
    with _connect(database_path) as connection:
        return int(connection.execute("SELECT COUNT(*) FROM dispatch_observations").fetchone()[0])


def get_latest_observation(
    database_path: str | Path,
    region: str,
) -> LiveObservation | None:
    with _connect(database_path) as connection:
        row = connection.execute(
            """
            SELECT * FROM dispatch_observations
            WHERE region = ? ORDER BY market_time DESC LIMIT 1
            """,
            (region.upper(),),
        ).fetchone()
    if row is None:
        return None
    return LiveObservation(
        market_time=datetime.fromisoformat(row["market_time"]),
        report_created_at=datetime.fromisoformat(row["report_created_at"]),
        fetched_at=datetime.fromisoformat(row["last_fetched_at"]),
        region=row["region"],
        demand_mw=row["demand_mw"],
        price_aud_mwh=row["price_aud_mwh"],
        source_file=row["source_file"],
        source_url=row["source_url"],
    )


def find_missing_intervals(
    database_path: str | Path,
    region: str,
    expected_interval: timedelta = timedelta(minutes=5),
    recent_limit: int = 2_000,
) -> list[MissingInterval]:
    """Find gaps between recent stored market intervals for one region."""
    with _connect(database_path) as connection:
        rows = connection.execute(
            """
            SELECT market_time FROM dispatch_observations
            WHERE region = ? ORDER BY market_time DESC LIMIT ?
            """,
            (region.upper(), recent_limit),
        ).fetchall()

    timestamps = sorted(datetime.fromisoformat(row["market_time"]) for row in rows)
    expected_seconds = expected_interval.total_seconds()
    gaps: list[MissingInterval] = []
    for previous, following in pairwise(timestamps):
        difference_seconds = (following - previous).total_seconds()
        if difference_seconds > expected_seconds:
            missing_count = max(1, round(difference_seconds / expected_seconds) - 1)
            gaps.append(MissingInterval(previous, following, missing_count))
    return gaps

