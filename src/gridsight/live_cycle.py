from __future__ import annotations

from dataclasses import asdict
from datetime import UTC, datetime, timedelta
from pathlib import Path

from gridsight.certified_model import ModelTask
from gridsight.gold import GoldSourceMissing, aggregate_demand_30m
from gridsight.live import AEMO_TIME
from gridsight.live_scoring import score_live
from gridsight.pipeline import run_latest_pipeline

HALF_HOUR = timedelta(minutes=30)


def run_live_cycle(
    database: Path,
    raw_root: Path,
    demand_model: Path,
    price_model: Path,
    region: str = "VIC1",
) -> dict:
    """Fetch one report, refresh elapsed Gold buckets, and evaluate both scoring gates."""
    ingestion = run_latest_pipeline(database, raw_root, region)
    now = datetime.now(UTC).astimezone(AEMO_TIME)
    elapsed = now.replace(minute=now.minute // 30 * 30, second=0, microsecond=0)
    observed = datetime.fromisoformat(ingestion.silver.interval_end_aemo).astimezone(AEMO_TIME)
    observed_floor = observed.replace(minute=observed.minute // 30 * 30)
    observed_bucket = observed_floor if observed == observed_floor else observed_floor + HALF_HOUR
    # The latest Gold endpoint may become eligible between fetches. A late correction
    # can also affect a different, already elapsed bucket.
    endpoints = {elapsed}
    if observed_bucket <= elapsed:
        endpoints.add(observed_bucket)
    gold = []
    for endpoint in sorted(endpoints):
        try:
            aggregate = aggregate_demand_30m(database, endpoint, region)
        except GoldSourceMissing:
            gold.append({"interval_end_aemo": endpoint.isoformat(), "action": "missing_input"})
        else:
            gold.append(asdict(aggregate))

    scoring_time = datetime.now(UTC)
    scores = {
        task.value: score_live(database, model, task, region, now=scoring_time)
        for task, model in ((ModelTask.DEMAND, demand_model), (ModelTask.PRICE_RISK, price_model))
    }
    return {
        "status": "scored" if all(s["status"] == "scored" for s in scores.values()) else "gated",
        "ingestion": asdict(ingestion),
        "gold": gold,
        "scores": scores,
    }
