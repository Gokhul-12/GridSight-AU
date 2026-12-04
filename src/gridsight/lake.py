from __future__ import annotations

import sqlite3
from pathlib import Path


def schema_path() -> Path:
    return Path(__file__).resolve().parents[2] / "schemas" / "v2_data_layers.sql"


def connect_lake(database_path: str | Path) -> sqlite3.Connection:
    """Open a configured data-layer database and apply idempotent schema DDL."""
    path = Path(database_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, timeout=10)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys=ON")
    connection.execute("PRAGMA busy_timeout=10000")
    connection.executescript(schema_path().read_text())
    return connection

