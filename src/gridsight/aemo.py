from __future__ import annotations

from pathlib import Path

import pandas as pd

from gridsight.data import validate_market_data
from gridsight.live import AEMO_TIME

FIVE_MINUTE_SOURCE = "AEMO_NEMWeb_MMS_DISPATCH_5min"
THIRTY_MINUTE_SOURCE = "AEMO_NEMWeb_MMS_5min_aggregated_30min_end_aligned_v2"


def merge_dispatch_tables(
    demand: pd.DataFrame,
    price: pd.DataFrame,
    region: str,
) -> pd.DataFrame:
    """Create typed, matched five-minute observations from AEMO MMS dispatch tables."""
    region = region.upper()
    demand_required = {"SETTLEMENTDATE", "REGIONID", "INTERVENTION", "TOTALDEMAND"}
    price_required = {"SETTLEMENTDATE", "REGIONID", "INTERVENTION", "RRP"}
    for label, frame, required in (
        ("DISPATCHREGIONSUM", demand, demand_required),
        ("DISPATCHPRICE", price, price_required),
    ):
        missing = required.difference(frame.columns)
        if missing:
            raise ValueError(f"{label} is missing required columns: {sorted(missing)}")

    demand_data = demand.loc[:, sorted(demand_required)].copy()
    price_data = price.loc[:, sorted(price_required)].copy()
    for frame in (demand_data, price_data):
        frame["REGIONID"] = frame["REGIONID"].astype(str).str.upper()
        frame["INTERVENTION"] = pd.to_numeric(frame["INTERVENTION"], errors="raise")
        frame["SETTLEMENTDATE"] = pd.to_datetime(frame["SETTLEMENTDATE"], errors="raise")
    demand_data = demand_data[
        (demand_data["REGIONID"] == region) & (demand_data["INTERVENTION"] == 0)
    ]
    price_data = price_data[
        (price_data["REGIONID"] == region) & (price_data["INTERVENTION"] == 0)
    ]
    keys = ["SETTLEMENTDATE", "REGIONID", "INTERVENTION"]
    for label, frame in (("DISPATCHREGIONSUM", demand_data), ("DISPATCHPRICE", price_data)):
        if frame.duplicated(keys).any():
            raise ValueError(f"{label} contains duplicate non-intervention regional intervals")

    merged = demand_data.merge(
        price_data,
        on=keys,
        how="outer",
        validate="one_to_one",
        indicator=True,
    )
    unmatched = merged[merged["_merge"] != "both"]
    if not unmatched.empty:
        raise ValueError(
            "Demand and price tables do not contain the same five-minute interval keys"
        )
    result = merged.rename(
        columns={
            "SETTLEMENTDATE": "timestamp",
            "REGIONID": "region",
            "TOTALDEMAND": "demand_mw",
            "RRP": "price_aud_mwh",
        }
    )[["timestamp", "region", "demand_mw", "price_aud_mwh"]]
    result = validate_market_data(result)
    aemo_times = result["timestamp"].dt.tz_localize(AEMO_TIME)
    result["interval_end_aemo"] = aemo_times.map(lambda value: value.isoformat())
    result["interval_end_utc"] = aemo_times.dt.tz_convert("UTC").map(
        lambda value: value.isoformat()
    )
    result["data_source"] = FIVE_MINUTE_SOURCE
    return result


def aggregate_dispatch_intervals(frame: pd.DataFrame) -> pd.DataFrame:
    """Aggregate six interval-ending observations to the half-hour ending boundary."""
    data = validate_market_data(frame)
    data["timestamp"] = data["timestamp"].dt.ceil("30min")
    aggregated = (
        data.groupby(["timestamp", "region"], as_index=False)
        .agg(
            demand_mw=("demand_mw", "mean"),
            price_aud_mwh=("price_aud_mwh", "mean"),
            source_interval_count=("demand_mw", "size"),
        )
        .sort_values("timestamp")
    )
    incomplete = aggregated[aggregated["source_interval_count"] != 6]
    if not incomplete.empty:
        details = incomplete[["region", "timestamp", "source_interval_count"]].to_dict(
            orient="records"
        )
        raise ValueError(f"Incomplete 30-minute dispatch groups: {details}")
    aggregated["data_source"] = THIRTY_MINUTE_SOURCE
    return validate_market_data(aggregated)


def load_cached_dispatch_sample(
    demand_path: str | Path,
    price_path: str | Path,
    start: str,
    end: str,
    region: str,
) -> pd.DataFrame:
    """Load a bounded `(start, end]` five-minute sample from cached NEMOSIS parquet files."""
    start_time = pd.to_datetime(start, errors="raise")
    end_time = pd.to_datetime(end, errors="raise")
    if end_time <= start_time:
        raise ValueError("Historical sample end must be later than start")
    merged = merge_dispatch_tables(pd.read_parquet(demand_path), pd.read_parquet(price_path), region)
    sample = merged[(merged["timestamp"] > start_time) & (merged["timestamp"] <= end_time)]
    if sample.empty:
        raise ValueError("Historical sample contains no matching dispatch intervals")
    return sample.reset_index(drop=True)


def fetch_dispatch_data(
    start: str,
    end: str,
    region: str,
    cache_dir: str | Path = "data/raw/aemo",
) -> pd.DataFrame:
    """Download public AEMO dispatch data and return complete end-aligned half-hours."""
    return aggregate_dispatch_intervals(fetch_dispatch_data_5m(start, end, region, cache_dir))


def fetch_dispatch_data_5m(
    start: str,
    end: str,
    region: str,
    cache_dir: str | Path = "data/raw/aemo",
) -> pd.DataFrame:
    """Download and merge public five-minute AEMO dispatch data through NEMOSIS."""
    try:
        from nemosis import dynamic_data_compiler
    except ImportError as exc:  # pragma: no cover - depends on optional package
        raise RuntimeError("Install AEMO support with: pip install -e '.[aemo]'") from exc

    cache = str(Path(cache_dir))
    Path(cache).mkdir(parents=True, exist_ok=True)
    region = region.upper()

    common_filters = {
        "filter_cols": ["REGIONID", "INTERVENTION"],
        "filter_values": ([region], [0]),
        "fformat": "parquet",
        "keep_csv": False,
    }
    demand = dynamic_data_compiler(
        start,
        end,
        "DISPATCHREGIONSUM",
        cache,
        select_columns=["SETTLEMENTDATE", "REGIONID", "INTERVENTION", "TOTALDEMAND"],
        **common_filters,
    )
    price = dynamic_data_compiler(
        start,
        end,
        "DISPATCHPRICE",
        cache,
        select_columns=["SETTLEMENTDATE", "REGIONID", "INTERVENTION", "RRP"],
        **common_filters,
    )

    return merge_dispatch_tables(demand, price, region)

