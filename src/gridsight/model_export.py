from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import pandas as pd

from gridsight.lake import connect_lake

EXPORT_VERSION = "model-export-v1"
VERSION_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")


@dataclass(frozen=True)
class ModelExportResult:
    action: str
    export_id: str
    dataset_version: str
    quality_run_id: str
    region: str
    demand_rows: int
    price_risk_rows: int
    demand_path: str
    price_risk_path: str
    metadata_path: str
    demand_sha256: str
    price_risk_sha256: str
    metadata_sha256: str


def _sha256(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def _atomic_write(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", dir=path.parent, prefix=f".{path.name}.", delete=False
        ) as temporary:
            temporary_name = temporary.name
            temporary.write(content)
            temporary.flush()
            os.fsync(temporary.fileno())
        os.replace(temporary_name, path)
    finally:
        if temporary_name is not None and Path(temporary_name).exists():
            Path(temporary_name).unlink()


def _csv_bytes(frame: pd.DataFrame) -> bytes:
    return frame.to_csv(index=False, lineterminator="\n", float_format="%.10g").encode()


def _aemo_model_timestamp(value: str) -> str:
    return datetime.fromisoformat(value).replace(tzinfo=None).isoformat(sep=" ")


def export_model_datasets(
    database_path: str | Path,
    quality_run_id: str,
    dataset_version: str,
    output_root: str | Path = "data/model",
) -> ModelExportResult:
    """Export certified demand and price-risk datasets with deterministic metadata."""
    if VERSION_PATTERN.fullmatch(dataset_version) is None:
        raise ValueError("dataset_version may contain only letters, numbers, dot, underscore and dash")

    with connect_lake(database_path) as connection:
        quality = connection.execute(
            "SELECT * FROM data_quality_runs WHERE quality_run_id = ?", (quality_run_id,)
        ).fetchone()
        if quality is None:
            raise ValueError(f"Unknown quality run: {quality_run_id}")
        if quality["status"] != "pass":
            raise ValueError(f"Quality run must pass before export: {quality_run_id}")
        report = json.loads(quality["report_json"])
        metrics = report["metrics"]
        if quality["expected_intervals"] != quality["actual_intervals"]:
            raise ValueError("Quality run does not certify complete Silver coverage")
        if quality["lineage_coverage_ratio"] != 1.0:
            raise ValueError("Quality run does not certify complete lineage")

        silver_rows = connection.execute(
            """
            SELECT interval_end_utc, interval_end_aemo, region, demand_mw,
                   rrp_aud_mwh, source_file, quality_status,
                   quality_flags_json, transformation_version
            FROM silver_dispatch_5m
            WHERE region = ? AND interval_end_utc BETWEEN ? AND ?
            ORDER BY interval_end_utc
            """,
            (quality["region"], quality["window_start_utc"], quality["window_end_utc"]),
        ).fetchall()
        gold_rows = connection.execute(
            """
            SELECT interval_end_utc, interval_end_aemo, region, demand_mw_mean,
                   demand_mw_min, demand_mw_max, demand_mw_last,
                   source_interval_count, completeness_ratio, is_complete,
                   quality_flags_json, transformation_version
            FROM gold_demand_30m
            WHERE region = ? AND interval_end_utc BETWEEN ? AND ?
            ORDER BY interval_end_utc
            """,
            (quality["region"], quality["window_start_utc"], quality["window_end_utc"]),
        ).fetchall()

    expected_silver = int(metrics["actual_intervals"])
    expected_gold = int(metrics["gold_windows_complete"])
    if len(silver_rows) != expected_silver:
        raise ValueError(
            f"Silver export row count changed after certification: {len(silver_rows)} != {expected_silver}"
        )
    if len(gold_rows) != expected_gold:
        raise ValueError(
            f"Gold export row count changed after certification: {len(gold_rows)} != {expected_gold}"
        )
    if any(row["quality_status"] != "pass" for row in silver_rows):
        raise ValueError("Silver export contains non-pass observations")
    if any(
        row["is_complete"] != 1
        or row["source_interval_count"] != 6
        or row["completeness_ratio"] != 1.0
        or json.loads(row["quality_flags_json"])
        for row in gold_rows
    ):
        raise ValueError("Gold export contains incomplete or flagged windows")

    demand = pd.DataFrame(
        [
            {
                "timestamp": _aemo_model_timestamp(row["interval_end_aemo"]),
                "interval_end_utc": row["interval_end_utc"],
                "interval_end_aemo": row["interval_end_aemo"],
                "region": row["region"],
                "demand_mw": row["demand_mw_mean"],
                "demand_mw_min": row["demand_mw_min"],
                "demand_mw_max": row["demand_mw_max"],
                "demand_mw_last": row["demand_mw_last"],
                "source_interval_count": row["source_interval_count"],
            }
            for row in gold_rows
        ]
    )
    price_risk = pd.DataFrame(
        [
            {
                "timestamp": _aemo_model_timestamp(row["interval_end_aemo"]),
                "interval_end_utc": row["interval_end_utc"],
                "interval_end_aemo": row["interval_end_aemo"],
                "region": row["region"],
                "demand_mw": row["demand_mw"],
                "price_aud_mwh": row["rrp_aud_mwh"],
                "source_file": row["source_file"],
            }
            for row in silver_rows
        ]
    )
    if demand.duplicated(["region", "interval_end_utc"]).any():
        raise ValueError("Demand export contains duplicate keys")
    if price_risk.duplicated(["region", "interval_end_utc"]).any():
        raise ValueError("Price-risk export contains duplicate keys")

    demand_bytes = _csv_bytes(demand)
    price_bytes = _csv_bytes(price_risk)
    demand_sha = _sha256(demand_bytes)
    price_sha = _sha256(price_bytes)
    metadata = {
        "export_version": EXPORT_VERSION,
        "dataset_version": dataset_version,
        "quality_run_id": quality_run_id,
        "quality_status": quality["status"],
        "contract_version": quality["contract_version"],
        "certified_at_utc": quality["created_at_utc"],
        "region": quality["region"],
        "window_start_utc": quality["window_start_utc"],
        "window_end_utc": quality["window_end_utc"],
        "datasets": {
            "demand_30m": {
                "file": "demand_30m.csv",
                "sha256": demand_sha,
                "rows": len(demand),
                "columns": list(demand.columns),
                "target": "demand_mw",
                "source_transformation_versions": sorted(
                    {row["transformation_version"] for row in gold_rows}
                ),
            },
            "price_risk_5m": {
                "file": "price_risk_5m.csv",
                "sha256": price_sha,
                "rows": len(price_risk),
                "columns": list(price_risk.columns),
                "target": "price_aud_mwh",
                "source_transformation_versions": sorted(
                    {row["transformation_version"] for row in silver_rows}
                ),
            },
        },
        "quality_metrics": metrics,
    }
    metadata_bytes = (json.dumps(metadata, sort_keys=True, indent=2) + "\n").encode()
    export_id = _sha256(metadata_bytes)[:32]

    destination = Path(output_root) / dataset_version
    demand_path = destination / "demand_30m.csv"
    price_path = destination / "price_risk_5m.csv"
    metadata_path = destination / "metadata.json"
    incoming = {
        demand_path: demand_bytes,
        price_path: price_bytes,
        metadata_path: metadata_bytes,
    }
    existing = {path: path.read_bytes() if path.exists() else None for path in incoming}
    if all(existing[path] == content for path, content in incoming.items()):
        action = "unchanged"
    else:
        action = "inserted" if all(value is None for value in existing.values()) else "updated"
        for path, content in incoming.items():
            _atomic_write(path, content)

    return ModelExportResult(
        action=action,
        export_id=export_id,
        dataset_version=dataset_version,
        quality_run_id=quality_run_id,
        region=quality["region"],
        demand_rows=len(demand),
        price_risk_rows=len(price_risk),
        demand_path=str(demand_path),
        price_risk_path=str(price_path),
        metadata_path=str(metadata_path),
        demand_sha256=demand_sha,
        price_risk_sha256=price_sha,
        metadata_sha256=_sha256(metadata_bytes),
    )
