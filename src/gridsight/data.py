from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = {"timestamp", "region", "demand_mw", "price_aud_mwh"}


def validate_market_data(frame: pd.DataFrame) -> pd.DataFrame:
    """Validate and normalise the common market-data contract."""
    missing = REQUIRED_COLUMNS.difference(frame.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    clean = frame.copy()
    clean["timestamp"] = pd.to_datetime(clean["timestamp"], errors="raise")
    clean["region"] = clean["region"].astype(str)
    for column in ("demand_mw", "price_aud_mwh"):
        clean[column] = pd.to_numeric(clean[column], errors="raise")

    if clean[list(REQUIRED_COLUMNS)].isna().any().any():
        raise ValueError("Required market data contains null values")
    if (clean["demand_mw"] <= 0).any():
        raise ValueError("demand_mw must be positive")
    if clean.duplicated(["region", "timestamp"]).any():
        raise ValueError("Duplicate region/timestamp intervals found")

    return clean.sort_values(["region", "timestamp"]).reset_index(drop=True)


def generate_demo_data(periods: int = 5_760, seed: int = 42) -> pd.DataFrame:
    """Create clearly synthetic 30-minute VIC-like data for offline development."""
    if periods < 500:
        raise ValueError("At least 500 periods are required for lag features and evaluation")

    rng = np.random.default_rng(seed)
    timestamp = pd.date_range("2025-01-01", periods=periods, freq="30min")
    hour = timestamp.hour.to_numpy() + timestamp.minute.to_numpy() / 60
    day = np.arange(periods) / 48
    weekday = timestamp.day_of_week.to_numpy()

    evening_peak = 1_350 * np.exp(-0.5 * ((hour - 18.5) / 2.2) ** 2)
    morning_peak = 600 * np.exp(-0.5 * ((hour - 8.0) / 2.0) ** 2)
    solar_suppression = 700 * np.exp(-0.5 * ((hour - 13.0) / 2.8) ** 2)
    seasonal = 500 * np.cos(2 * np.pi * (day - 25) / 365.25)
    weekend = np.where(weekday >= 5, -350, 0)
    noise = rng.normal(0, 125, periods)
    demand = 5_050 + evening_peak + morning_peak - solar_suppression + seasonal + weekend + noise

    price = 48 + 0.015 * (demand - 5_000) + rng.normal(0, 18, periods)
    # Spikes remain uncommon but occur across the full date range so a chronological
    # holdout can exercise rare-event metrics. Higher-demand intervals are more exposed.
    scarcity_score = 1 / (1 + np.exp(-(demand - np.quantile(demand, 0.70)) / 225))
    spike_probability = 0.003 + 0.025 * scarcity_score
    spike_candidates = np.flatnonzero(rng.random(periods) < spike_probability)
    price[spike_candidates] += rng.uniform(300, 1_600, len(spike_candidates))
    price = np.maximum(price, -100)

    return pd.DataFrame(
        {
            "timestamp": timestamp,
            "region": "VIC1",
            "demand_mw": demand.round(2),
            "price_aud_mwh": price.round(2),
            "data_source": "synthetic_demo",
        }
    )


def load_csv(path: str | Path) -> pd.DataFrame:
    return validate_market_data(pd.read_csv(path))

