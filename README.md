# GridSight AU

GridSight AU is a portfolio-grade prototype for short-term electricity-demand forecasting and
wholesale price-spike risk detection in Australia's National Electricity Market (NEM).

The versioned [data contract](docs/data-contract.md) defines the Bronze, Silver, and Gold layers,
time conventions, units, lineage, and quality gates used by the project.

The VIC1 workflow covers archived and live AEMO data, two forecasting tasks, an analyst
dashboard, and a local MCP interface.

## Verified 2025 results

The certified dataset contains 105,120 five-minute observations and 17,520 complete half-hour
windows. Both models were tested on the October–December 2025 holdout.

| Task | Result |
|---|---|
| 30-minute demand | 88.5 MW MAE, a 44.7% improvement over repeating the previous reading |
| Five-minute price risk | 0.328 average precision versus 0.160 for persistence at the $300/MWh event threshold |

Price risk caught four of 15 spikes with five alerts. The demand interval covered 87.3% of
readings at a nominal 90% level. The archived backtest assumes the immediately preceding
observation is available. A one-interval delay replay raised demand MAE to 198.9 MW and reduced
price-alert precision from 80% to 50%.

## What it demonstrates

- Reproducible ingestion of public AEMO dispatch demand and price data
- Leakage-aware time-series feature engineering
- Chronological backtesting rather than random train/test splitting
- Demand forecasting with empirical prediction intervals
- Rare-event price-spike classification
- Model and data-quality metrics saved as machine-readable artefacts
- A dashboard suitable for a load-forecasting or market analyst

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e '.[dev,app,mcp]'
gridsight demo-data --output data/processed/demo.csv
gridsight train --input data/processed/demo.csv --region VIC1 --output-dir artifacts/demo
streamlit run app/dashboard.py
pytest
```

After installing dependencies, select **Synthetic demo** in the dashboard to run the demo
without AEMO data or a network connection. Select **Certified backtest** to inspect both real
model runs once the corresponding artefacts are present.

Fetch the newest five-minute observation directly from AEMO NEMWeb:

```bash
gridsight live-latest --region VIC1
```

This command performs one read. The `live-cycle` command below also persists the report.

Preserve the newest source ZIP and its checksum in the Bronze layer:

```bash
gridsight bronze-latest \
  --database data/lake/gridsight_v2.sqlite \
  --raw-root data/bronze/aemo/dispatch
```

Identical re-downloads are idempotent. The command refuses to overwrite a preserved filename with
different bytes.

Parse original-string `PRICE` and `REGIONSUM` rows from the newest preserved report:

```bash
gridsight bronze-parse-latest --database data/lake/gridsight_v2.sqlite
```

This populates only `bronze_rows` and marks the report parsed. It does not create Silver data.

Create one typed, lineaged Silver observation from the newest parsed report:

```bash
gridsight silver-latest --database data/lake/gridsight_v2.sqlite --region VIC1
```

`report_age_seconds` measures freshness from the report's creation time. AEMO labels each dispatch
record with the end of its five-minute interval, so `seconds_until_interval_end` can be positive
when a newly published report is fetched; this is expected rather than future-dated bad data.

Fetch and idempotently store the newest observation in SQLite:

```bash
gridsight live-store --region VIC1 --database data/live/gridsight.sqlite
```

Running this command repeatedly for the same dispatch interval keeps one row. A newer correction
updates that row, while an older report is not allowed to overwrite newer data.

Run the bounded polling collector for testing:

```bash
gridsight live-poll \
  --region VIC1 \
  --database data/live/gridsight.sqlite \
  --poll-seconds 30 \
  --max-cycles 3
```

Omit `--max-cycles` for a continuous process and stop it with Ctrl+C. The collector retries
temporary network failures with bounded exponential backoff, prevents overlapping processes, and
reports gaps in the stored five-minute sequence. Backfilling detected gaps is a later milestone.

## Real AEMO data

NEMOSIS downloads public historical MMS data published by AEMO. Install the optional dependency,
then request a modest date range first:

```bash
pip install -e '.[aemo]'
gridsight ingest-aemo \
  --start '2026/01/01 00:00:00' \
  --end '2026/02/01 00:00:00' \
  --region VIC1 \
  --output data/processed/vic1.csv
```

Raw AEMO archives are cached under `data/raw/aemo/` and are excluded from Git. AEMO market
timestamps are kept timezone-naive because that is how the MMS data is published. Weather is not
yet included in milestone 1. Five-minute dispatch observations are aggregated to 30-minute
intervals using mean regional demand and the arithmetic mean of the six dispatch prices.

### Historical baseline status

The original VIC1 baseline was generated with floor-based half-hour labels. AEMO dispatch
timestamps label the end of each five-minute period, so that aggregation crossed the wrong
half-hour boundary and created partial edge groups. Those earlier model metrics are withdrawn and
must not be presented as valid results.

The corrected adapter assigns each five-minute interval to its ending half-hour using ceiling
semantics and rejects any 30-minute group that does not contain exactly six source observations.

The corrected 2025 VIC1 lake dataset is now certified under contract `v1`:

- 105,120 distinct five-minute Silver observations;
- zero missing or duplicate interval keys;
- 17,520 complete 30-minute Gold demand windows;
- 100% manifest and physical component-checksum lineage;
- annual quality run `78bd500e77e603a068f3080c6305c337` with status `pass`.

The deterministic model-ready export `vic1-2025-v1` is bound to that annual quality run and has
export ID `402b5d8f9fc3a2d83cd154c40368fe6f`. It contains 17,520 half-hour demand rows and
105,120 five-minute price-risk rows. The accompanying `metadata.json` records schemas,
transformation versions, row counts and file checksums. Runtime exports live under `data/model/`
and are excluded from Git.

### Certified 2025 backtests

With the 2025 monthly demand and price Parquet cache pairs in `data/raw/aemo/`, recreate the
certified lake and model export with the following commands.

```bash
gridsight historical-backfill --start-month 2025-01 --end-month 2025-12 --dry-run
gridsight historical-backfill --start-month 2025-01 --end-month 2025-12
gridsight model-export --quality-run-id 78bd500e77e603a068f3080c6305c337 --dataset-version vic1-2025-v1
```

The dry run names the cache files required. Data, lake files and trained artefacts are local
runtime files. Export IDs include the certification timestamp and source references. A fresh
monthly rebuild assigns the first day to the January manifest, while the original lake
preserved its earlier one-day manifest. This changes the price export's lineage column.

`train-certified` verifies the export checksum and trains each task at its own resolution.
The default VIC1 backtest fits on January–June, calibrates on July–September, and evaluates
October–December using a rolling one-step forecast with observed prior market data.

```bash
gridsight train-certified demand --dataset-dir data/model/vic1-2025-v1 --output-dir artifacts/vic1-2025-v1/demand
gridsight train-certified price-risk --dataset-dir data/model/vic1-2025-v1 --output-dir artifacts/vic1-2025-v1/price-risk
```

Use a fresh output directory for each run. Each directory contains the fitted model, the
holdout predictions and metrics linked to the input export. Historical observations use
archived values, and the backtest assumes the previous interval is available when predicting.
Live performance also depends on publication delays and data revisions.

Run a freshness-gated forecast from the local lake with a trusted model bundle.

```bash
gridsight score-live demand --model-path artifacts/vic1-2025-v1/demand/model.joblib
gridsight score-live price-risk --model-path artifacts/vic1-2025-v1/price-risk/model.joblib
```

The command reads the lake and returns the expected input timestamp, the latest available
input and its age, and the next target endpoint. It requires the most recent elapsed interval
and seven days of consecutive usable history. Demand reads complete 30-minute Gold rows and
price risk reads five-minute Silver rows. If inputs are unavailable or fail a quality check,
the command returns a JSON status, a null prediction, and exit code 3. Keep Silver ingestion
and Gold aggregation running separately to feed this command.

Use `live-cycle` to fetch one public dispatch report, refresh the latest elapsed Gold
half-hour and attempt both forecasts in one invocation.

```bash
gridsight live-cycle --demand-model artifacts/vic1-2025-v1/demand/model.joblib --price-model artifacts/vic1-2025-v1/price-risk/model.joblib
```

Exit code 3 means at least one forecast was withheld. This includes price targets already
published by AEMO ahead of their interval endpoint.

### Local MCP interface

Install the optional SDK with `pip install -e '.[mcp]'`. Configure your MCP client to launch
the project's `.venv/bin/gridsight` executable over stdio with these arguments. Use absolute
paths in the client configuration.

```text
serve-mcp --database <project>/data/lake/gridsight_v2.sqlite --model-root <project>/artifacts/vic1-2025-v1
```

Both tools accept `task` with value `demand` or `price-risk`.

- `get_model_results` returns holdout metrics, split dates, and dataset lineage.
- `get_live_forecast` returns the next target, input freshness, and either a forecast or the
  reason it was withheld.

The operator selects the local database and trusted model directory at startup. Tool calls read
existing inputs. Run `live-cycle` separately to update the lake.

For a short portfolio walkthrough, show the demand forecast and its persistence baseline in
the dashboard, then switch to the price-risk view and explain the 15-event holdout. Call
`get_model_results` for the matching metrics and dataset reference. Call `get_live_forecast`
to show the target timestamp and the freshness decision for the current lake.

## Expected input schema

| Column | Meaning |
|---|---|
| `timestamp` | Market interval timestamp |
| `region` | NEM region such as `VIC1` |
| `demand_mw` | Regional total demand in MW |
| `price_aud_mwh` | Regional reference price in AUD/MWh |

## Honest limitations

- This is an educational decision-support prototype, not a trading or system-security product.
- The demand backtest is one-step-ahead and uses observed lagged values at each test interval.
- Its held-out empirical prediction interval is a baseline, not a formally calibrated
  probabilistic model.
- Public regional data cannot reproduce an energy retailer's private customer-load portfolio.
- Price spikes are rare; performance must be reported with precision/recall, not accuracy alone.
- Successful live forecasts have been exercised with controlled complete-history fixtures.
  Public-feed runs have verified ingestion and forecast withholding. A live run with seven
  consecutive days of usable observations remains to be verified.

## Roadmap

1. **Milestone 1:** demand forecast, price-risk model, tests, dashboard
2. Add Bureau of Meteorology-compatible weather ingestion and holiday/calendar features
3. Add rolling-origin validation, model registry, drift detection, and scheduled retraining
4. Add scenario analysis and a battery revenue simulator
5. Deploy an API and dashboard with observability
6. Read-only MCP access to forecast status, holdout metrics, and dataset lineage

