from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Annotated

import typer

from gridsight.aemo import (
    aggregate_dispatch_intervals,
    fetch_dispatch_data,
    load_cached_dispatch_sample,
)
from gridsight.availability_replay import replay_availability
from gridsight.backfill import BackfillMonthError, BackfillPlanError, run_backfill
from gridsight.bronze import (
    latest_bronze_source_file,
    parse_preserved_bronze_report,
    preserve_bronze_report,
)
from gridsight.certified_model import ModelTask, train_certified
from gridsight.data import generate_demo_data, load_csv
from gridsight.gold import (
    aggregate_demand_30m,
    aggregate_demand_range,
    parse_gold_interval_end,
)
from gridsight.historical import import_cached_historical_window
from gridsight.historical_pipeline import HistoricalPipelineStageError, run_historical_pipeline
from gridsight.lake_collector import collection_summary, run_lake_collection
from gridsight.live import fetch_latest_observation, fetch_latest_report
from gridsight.live_cycle import run_live_cycle
from gridsight.live_scoring import score_live
from gridsight.model import train_and_evaluate
from gridsight.model_export import export_model_datasets
from gridsight.pipeline import PipelineStageError, run_latest_pipeline
from gridsight.poller import CollectorAlreadyRunning, print_json_event, run_polling
from gridsight.quality import parse_quality_aemo_time, run_data_quality
from gridsight.silver import transform_bronze_report_to_silver
from gridsight.storage import store_observation

app = typer.Typer(no_args_is_help=True, help="GridSight AU data and modelling commands")


@app.command("demo-data")
def demo_data(
    output: Annotated[Path, typer.Option()] = Path("data/processed/demo.csv"),
    periods: Annotated[int, typer.Option(min=1_000)] = 5_760,
) -> None:
    """Generate deterministic synthetic data for offline development."""
    output.parent.mkdir(parents=True, exist_ok=True)
    generate_demo_data(periods=periods).to_csv(output, index=False)
    typer.echo(f"Wrote synthetic demo data to {output}")


@app.command("ingest-aemo")
def ingest_aemo(
    start: Annotated[str, typer.Option(help="AEMO time, e.g. 2026/01/01 00:00:00")],
    end: Annotated[str, typer.Option(help="AEMO time, e.g. 2026/02/01 00:00:00")],
    region: Annotated[str, typer.Option()] = "VIC1",
    output: Annotated[Path, typer.Option()] = Path("data/processed/aemo.csv"),
) -> None:
    """Download public AEMO dispatch demand and price data."""
    output.parent.mkdir(parents=True, exist_ok=True)
    fetch_dispatch_data(start, end, region).to_csv(output, index=False)
    typer.echo(f"Wrote AEMO data to {output}")


@app.command()
def historical_sample(
    demand_cache: Annotated[Path, typer.Option(exists=True, readable=True)],
    price_cache: Annotated[Path, typer.Option(exists=True, readable=True)],
    start: Annotated[str, typer.Option(help="Exclusive AEMO market-time start")],
    end: Annotated[str, typer.Option(help="Inclusive AEMO market-time end")],
    region: Annotated[str, typer.Option()] = "VIC1",
    output_5m: Annotated[Path, typer.Option()] = Path("data/processed/historical_sample_5m.csv"),
    output_30m: Annotated[Path, typer.Option()] = Path(
        "data/processed/historical_sample_30m.csv"
    ),
) -> None:
    """Validate cached AEMO tables and write bounded five- and 30-minute samples."""
    five_minute = load_cached_dispatch_sample(demand_cache, price_cache, start, end, region)
    thirty_minute = aggregate_dispatch_intervals(five_minute)
    output_5m.parent.mkdir(parents=True, exist_ok=True)
    output_30m.parent.mkdir(parents=True, exist_ok=True)
    five_minute.to_csv(output_5m, index=False)
    thirty_minute.to_csv(output_30m, index=False)
    typer.echo(
        json.dumps(
            {
                "region": region.upper(),
                "start_exclusive": start,
                "end_inclusive": end,
                "five_minute_rows": len(five_minute),
                "thirty_minute_rows": len(thirty_minute),
                "first_interval_end": five_minute.iloc[0]["interval_end_aemo"],
                "last_interval_end": five_minute.iloc[-1]["interval_end_aemo"],
                "output_5m": str(output_5m),
                "output_30m": str(output_30m),
            },
            indent=2,
        )
    )


@app.command()
def historical_import(
    demand_cache: Annotated[Path, typer.Option(exists=True, readable=True)],
    price_cache: Annotated[Path, typer.Option(exists=True, readable=True)],
    start: Annotated[str, typer.Option(help="Exclusive AEMO market-time start")],
    end: Annotated[str, typer.Option(help="Inclusive AEMO market-time end")],
    database: Annotated[Path, typer.Option()] = Path("data/lake/gridsight_v2.sqlite"),
    bronze_root: Annotated[Path, typer.Option()] = Path(
        "data/bronze/aemo/historical-manifests"
    ),
    region: Annotated[str, typer.Option()] = "VIC1",
) -> None:
    """Import a bounded cached AEMO window with manifest and component lineage."""
    result = import_cached_historical_window(
        database, bronze_root, demand_cache, price_cache, start, end, region
    )
    typer.echo(json.dumps(asdict(result), indent=2))


@app.command()
def historical_pipeline(
    demand_cache: Annotated[Path, typer.Option(exists=True, readable=True)],
    price_cache: Annotated[Path, typer.Option(exists=True, readable=True)],
    start: Annotated[str, typer.Option(help="Exclusive AEMO market-time start")],
    end: Annotated[str, typer.Option(help="Inclusive AEMO market-time end")],
    database: Annotated[Path, typer.Option()] = Path("data/lake/gridsight_v2.sqlite"),
    bronze_root: Annotated[Path, typer.Option()] = Path(
        "data/bronze/aemo/historical-manifests"
    ),
    region: Annotated[str, typer.Option()] = "VIC1",
) -> None:
    """Run historical import, Gold aggregation and quality certification."""
    try:
        result = run_historical_pipeline(
            database, bronze_root, demand_cache, price_cache, start, end, region
        )
    except HistoricalPipelineStageError as exc:
        typer.echo(
            json.dumps(
                {
                    "status": "failed",
                    "stage": exc.stage,
                    "error_type": type(exc.cause).__name__,
                    "error": str(exc.cause),
                },
                indent=2,
            ),
            err=True,
        )
        raise typer.Exit(code=1) from exc
    typer.echo(json.dumps(asdict(result), indent=2))
    if result.status != "passed":
        raise typer.Exit(code=3)


@app.command()
def historical_backfill(
    start_month: Annotated[str, typer.Option(help="First month in YYYY-MM format")],
    end_month: Annotated[str, typer.Option(help="Last month in YYYY-MM format")],
    cache_dir: Annotated[Path, typer.Option()] = Path("data/raw/aemo"),
    database: Annotated[Path, typer.Option()] = Path("data/lake/gridsight_v2.sqlite"),
    bronze_root: Annotated[Path, typer.Option()] = Path(
        "data/bronze/aemo/historical-manifests"
    ),
    region: Annotated[str, typer.Option()] = "VIC1",
    dry_run: Annotated[bool, typer.Option(help="Plan and validate cache pairs without writes")] = False,
) -> None:
    """Plan or run resumable monthly historical pipelines and combined certification."""
    try:
        result = run_backfill(
            database,
            bronze_root,
            cache_dir,
            start_month,
            end_month,
            region=region,
            dry_run=dry_run,
        )
    except (BackfillPlanError, BackfillMonthError) as exc:
        output = {
            "status": "failed",
            "error_type": type(exc).__name__,
            "error": str(exc),
        }
        if isinstance(exc, BackfillMonthError):
            output.update({"month": exc.month, "stage": exc.stage})
        typer.echo(json.dumps(output, indent=2), err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(json.dumps(asdict(result), indent=2))
    if result.status not in {"planned", "passed"}:
        raise typer.Exit(code=3)


@app.command()
def bronze_latest(
    database: Annotated[Path, typer.Option()] = Path("data/lake/gridsight_v2.sqlite"),
    raw_root: Annotated[Path, typer.Option()] = Path("data/bronze/aemo/dispatch"),
) -> None:
    """Preserve the newest immutable AEMO ZIP and its Bronze metadata."""
    result = preserve_bronze_report(database, raw_root, fetch_latest_report())
    typer.echo(json.dumps(asdict(result), indent=2))


@app.command()
def bronze_parse_latest(
    database: Annotated[Path, typer.Option(exists=True, readable=True)] = Path(
        "data/lake/gridsight_v2.sqlite"
    ),
) -> None:
    """Parse relevant source rows from the newest checksum-verified Bronze report."""
    source_file = latest_bronze_source_file(database)
    result = parse_preserved_bronze_report(database, source_file)
    typer.echo(json.dumps(asdict(result), indent=2))


@app.command()
def silver_latest(
    database: Annotated[Path, typer.Option(exists=True, readable=True)] = Path(
        "data/lake/gridsight_v2.sqlite"
    ),
    region: Annotated[str, typer.Option(help="NEM region, for example VIC1")] = "VIC1",
) -> None:
    """Transform the newest parsed Bronze report into one typed Silver observation."""
    source_file = latest_bronze_source_file(database)
    result = transform_bronze_report_to_silver(database, source_file, region)
    typer.echo(json.dumps(asdict(result), indent=2))


@app.command()
def pipeline_latest(
    database: Annotated[Path, typer.Option()] = Path("data/lake/gridsight_v2.sqlite"),
    raw_root: Annotated[Path, typer.Option()] = Path("data/bronze/aemo/dispatch"),
    region: Annotated[str, typer.Option(help="NEM region, for example VIC1")] = "VIC1",
) -> None:
    """Run the newest AEMO report through Bronze preservation, parsing and Silver."""
    try:
        result = run_latest_pipeline(database, raw_root, region)
    except PipelineStageError as exc:
        typer.echo(
            json.dumps(
                {
                    "status": "failed",
                    "stage": exc.stage,
                    "source_file": exc.source_file,
                    "error_type": type(exc.cause).__name__,
                    "error": str(exc.cause),
                },
                indent=2,
            ),
            err=True,
        )
        raise typer.Exit(code=1) from exc
    typer.echo(json.dumps(asdict(result), indent=2))


@app.command()
def lake_collect(
    database: Annotated[Path, typer.Option()] = Path("data/lake/gridsight_v2.sqlite"),
    raw_root: Annotated[Path, typer.Option()] = Path("data/bronze/aemo/dispatch"),
    region: Annotated[str, typer.Option(help="NEM region, for example VIC1")] = "VIC1",
    target_consecutive: Annotated[int, typer.Option(min=1)] = 6,
    max_cycles: Annotated[int, typer.Option(min=1)] = 120,
    poll_seconds: Annotated[float, typer.Option(min=0.1)] = 30.0,
) -> None:
    """Collect distinct reports until a bounded consecutive Silver target is reached."""
    try:
        result = run_lake_collection(
            database,
            raw_root,
            region=region,
            target_consecutive=target_consecutive,
            max_cycles=max_cycles,
            poll_seconds=poll_seconds,
            event_sink=print_json_event,
        )
    except CollectorAlreadyRunning as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=2) from exc
    typer.echo(json.dumps(collection_summary(result), indent=2))


@app.command()
def gold_demand_30m(
    interval_end_aemo: Annotated[
        str,
        typer.Option(help="Aligned AEMO ISO time, for example 2026-11-18T20:00:00+10:00"),
    ],
    database: Annotated[Path, typer.Option(exists=True, readable=True)] = Path(
        "data/lake/gridsight_v2.sqlite"
    ),
    region: Annotated[str, typer.Option(help="NEM region, for example VIC1")] = "VIC1",
) -> None:
    """Create or refresh one aligned 30-minute Gold demand aggregate."""
    result = aggregate_demand_30m(database, parse_gold_interval_end(interval_end_aemo), region)
    typer.echo(json.dumps(asdict(result), indent=2))


@app.command()
def gold_demand_range(
    window_start_aemo: Annotated[
        str, typer.Option(help="Inclusive first Silver endpoint in fixed AEMO +10:00 time")
    ],
    window_end_aemo: Annotated[
        str, typer.Option(help="Inclusive last Silver endpoint in fixed AEMO +10:00 time")
    ],
    database: Annotated[Path, typer.Option(exists=True, readable=True)] = Path(
        "data/lake/gridsight_v2.sqlite"
    ),
    region: Annotated[str, typer.Option(help="NEM region, for example VIC1")] = "VIC1",
) -> None:
    """Create or refresh all eligible aligned Gold demand windows in a Silver range."""
    result = aggregate_demand_range(
        database,
        parse_quality_aemo_time(window_start_aemo),
        parse_quality_aemo_time(window_end_aemo),
        region,
    )
    typer.echo(json.dumps(asdict(result), indent=2))


@app.command()
def quality_run(
    window_start_aemo: Annotated[
        str, typer.Option(help="Inclusive AEMO ISO start with fixed +10:00 offset")
    ],
    window_end_aemo: Annotated[
        str, typer.Option(help="Inclusive AEMO ISO end with fixed +10:00 offset")
    ],
    database: Annotated[Path, typer.Option(exists=True, readable=True)] = Path(
        "data/lake/gridsight_v2.sqlite"
    ),
    region: Annotated[str, typer.Option(help="NEM region, for example VIC1")] = "VIC1",
) -> None:
    """Evaluate and persist data-contract gates for one Silver/Gold window."""
    result = run_data_quality(
        database,
        parse_quality_aemo_time(window_start_aemo),
        parse_quality_aemo_time(window_end_aemo),
        region,
    )
    typer.echo(json.dumps(asdict(result), indent=2))


@app.command()
def model_export(
    quality_run_id: Annotated[str, typer.Option(help="Persisted passing data-quality run ID")],
    dataset_version: Annotated[str, typer.Option(help="Version label, for example vic1-2025-v1")],
    database: Annotated[Path, typer.Option(exists=True, readable=True)] = Path(
        "data/lake/gridsight_v2.sqlite"
    ),
    output_root: Annotated[Path, typer.Option()] = Path("data/model"),
) -> None:
    """Export certified demand and price-risk datasets with checksummed metadata."""
    result = export_model_datasets(database, quality_run_id, dataset_version, output_root)
    typer.echo(json.dumps(asdict(result), indent=2))


@app.command()
def live_latest(
    region: Annotated[str, typer.Option(help="NEM region, for example VIC1")] = "VIC1",
) -> None:
    """Print the newest public AEMO dispatch demand and price observation."""
    observation = fetch_latest_observation(region)
    typer.echo(json.dumps(observation.to_dict(), indent=2))


@app.command()
def live_store(
    region: Annotated[str, typer.Option(help="NEM region, for example VIC1")] = "VIC1",
    database: Annotated[Path, typer.Option()] = Path("data/live/gridsight.sqlite"),
) -> None:
    """Fetch and idempotently store the newest public AEMO observation."""
    observation = fetch_latest_observation(region)
    result = store_observation(database, observation)
    output = observation.to_dict()
    output.update(
        {
            "storage_action": result.action,
            "database_row_count": result.row_count,
            "database": str(database),
        }
    )
    typer.echo(json.dumps(output, indent=2))


@app.command()
def live_poll(
    region: Annotated[str, typer.Option(help="NEM region, for example VIC1")] = "VIC1",
    database: Annotated[Path, typer.Option()] = Path("data/live/gridsight.sqlite"),
    poll_seconds: Annotated[float, typer.Option(min=0.1)] = 30.0,
    max_cycles: Annotated[int | None, typer.Option(min=1)] = None,
) -> None:
    """Continuously collect AEMO observations with retries and gap detection."""
    try:
        run_polling(
            database,
            region=region,
            poll_seconds=poll_seconds,
            max_cycles=max_cycles,
            event_sink=print_json_event,
        )
    except CollectorAlreadyRunning as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=2) from exc
    except KeyboardInterrupt:
        typer.echo("Collector stopped cleanly.")


@app.command()
def train(
    input: Annotated[Path, typer.Option(exists=True, readable=True)],
    region: Annotated[str, typer.Option()] = "VIC1",
    output_dir: Annotated[Path, typer.Option()] = Path("artifacts"),
    spike_threshold: Annotated[float, typer.Option()] = 300.0,
) -> None:
    """Train models and create chronological backtest artefacts."""
    metrics = train_and_evaluate(
        load_csv(input), region, output_dir=output_dir, spike_threshold=spike_threshold
    )
    typer.echo(json.dumps(asdict(metrics), indent=2))


@app.command("train-certified")
def train_certified_command(
    task: ModelTask,
    dataset_dir: Annotated[Path, typer.Option(exists=True, file_okay=False)],
    output_dir: Annotated[Path, typer.Option()],
    calibration_after: Annotated[str, typer.Option()] = "2025-07-01",
    test_after: Annotated[str, typer.Option()] = "2025-10-01",
    spike_threshold: Annotated[float, typer.Option()] = 300.0,
) -> None:
    """Train one model using a certified export and chronological backtest."""
    result = train_certified(
        dataset_dir, output_dir, task, calibration_after, test_after, spike_threshold
    )
    typer.echo(json.dumps(result, indent=2))


@app.command("replay-availability")
def replay_availability_command(
    task: ModelTask,
    dataset_dir: Annotated[Path, typer.Option(exists=True, file_okay=False)],
    model_path: Annotated[
        Path, typer.Option(exists=True, dir_okay=False, help="Local model from train-certified")
    ],
    extra_delay_intervals: Annotated[int, typer.Option(min=1)] = 1,
    output: Annotated[Path | None, typer.Option(help="Optional new JSON report path")] = None,
) -> None:
    """Measure sensitivity to delayed observations using a trusted local model bundle."""
    result = replay_availability(dataset_dir, model_path, task, extra_delay_intervals)
    report = json.dumps(result, indent=2) + "\n"
    if output is not None:
        with output.open("x", encoding="utf-8") as report_file:
            report_file.write(report)
    typer.echo(report, nl=False)


@app.command("score-live")
def score_live_command(
    task: ModelTask,
    model_path: Annotated[
        Path, typer.Option(exists=True, dir_okay=False, help="Trusted local model bundle")
    ],
    database: Annotated[Path, typer.Option(exists=True, dir_okay=False)] = Path(
        "data/lake/gridsight_v2.sqlite"
    ),
    region: Annotated[str, typer.Option()] = "VIC1",
) -> None:
    """Score one upcoming interval with a freshness and history gate."""
    result = score_live(database, model_path, task, region)
    typer.echo(json.dumps(result, indent=2))
    if result["status"] != "scored":
        raise typer.Exit(code=3)


@app.command("live-cycle")
def live_cycle_command(
    demand_model: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    price_model: Annotated[Path, typer.Option(exists=True, dir_okay=False)],
    database: Annotated[Path, typer.Option()] = Path("data/lake/gridsight_v2.sqlite"),
    raw_root: Annotated[Path, typer.Option()] = Path("data/bronze/aemo/dispatch"),
    region: Annotated[str, typer.Option()] = "VIC1",
) -> None:
    """Process one AEMO report and attempt both freshness-gated forecasts."""
    try:
        result = run_live_cycle(database, raw_root, demand_model, price_model, region)
    except PipelineStageError as exc:
        typer.echo(json.dumps({
            "status": "ingestion_failed", "stage": exc.stage, "error": str(exc.cause)
        }), err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(json.dumps(result, indent=2))
    if result["status"] == "gated":
        raise typer.Exit(code=3)


@app.command("serve-mcp")
def serve_mcp_command(
    database: Annotated[Path, typer.Option(exists=True, dir_okay=False)] = Path(
        "data/lake/gridsight_v2.sqlite"
    ),
    model_root: Annotated[Path, typer.Option(exists=True, file_okay=False)] = Path(
        "artifacts/vic1-2025-v1"
    ),
    region: Annotated[str, typer.Option()] = "VIC1",
) -> None:
    """Serve GridSight's read-only tools to a local MCP client over stdio."""
    try:
        from gridsight.mcp_server import build_server
    except ModuleNotFoundError as exc:
        if exc.name != "mcp":
            raise
        typer.echo("Install MCP support with: pip install -e '.[mcp]'", err=True)
        raise typer.Exit(code=1) from exc
    build_server(database.resolve(), model_root.resolve(), region).run(transport="stdio")


if __name__ == "__main__":
    app()

