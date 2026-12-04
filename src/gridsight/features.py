from __future__ import annotations

import numpy as np
import pandas as pd

DEMAND_FEATURES = [
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
    "demand_lag_1",
    "demand_lag_2",
    "demand_lag_48",
    "demand_lag_336",
    "demand_roll_48",
    "price_lag_1",
    "price_roll_48",
]


def build_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Build features using only information available before each target interval."""
    data = frame.sort_values("timestamp").copy()
    timestamp = pd.to_datetime(data["timestamp"])
    half_hour = timestamp.dt.hour + timestamp.dt.minute / 60
    day_of_week = timestamp.dt.day_of_week

    data["hour_sin"] = np.sin(2 * np.pi * half_hour / 24)
    data["hour_cos"] = np.cos(2 * np.pi * half_hour / 24)
    data["dow_sin"] = np.sin(2 * np.pi * day_of_week / 7)
    data["dow_cos"] = np.cos(2 * np.pi * day_of_week / 7)

    data["demand_lag_1"] = data["demand_mw"].shift(1)
    data["demand_lag_2"] = data["demand_mw"].shift(2)
    data["demand_lag_48"] = data["demand_mw"].shift(48)
    data["demand_lag_336"] = data["demand_mw"].shift(336)
    data["demand_roll_48"] = data["demand_mw"].shift(1).rolling(48).mean()
    data["price_lag_1"] = data["price_aud_mwh"].shift(1)
    data["price_roll_48"] = data["price_aud_mwh"].shift(1).rolling(48).median()
    return data.dropna(subset=DEMAND_FEATURES).reset_index(drop=True)

