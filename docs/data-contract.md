# GridSight AU data contract

Status: draft v1, approved for schema prototyping but not yet for bulk migration.

## Purpose and scope

This contract defines how GridSight preserves, validates, and derives Victorian National
Electricity Market dispatch demand and regional reference prices. It covers public AEMO
`DISPATCHIS` and historical MMS data for `VIC1`. Other NEM regions can use the same contract after
separate validation.

The contract separates reproducibility from cleaning and modelling:

```text
AEMO ZIP/CSV
    -> Bronze: immutable report and source-row evidence
    -> Silver: typed, deduplicated five-minute regional observations
    -> Gold: task-specific analytical and modelling datasets
```

## Time conventions

AEMO dispatch `SETTLEMENTDATE` labels the **end** of a five-minute interval. AEMO market time is
fixed at UTC+10 and does not move with Australian daylight-saving time.

Every parsed observation must carry:

- `interval_end_utc`: canonical instant used for joins, ordering, and uniqueness;
- `interval_end_aemo`: the original UTC+10 market-time representation;
- `report_created_at_utc`: when AEMO generated the source report;
- ingestion timestamps recording when GridSight first and last fetched the report.

UTC is the canonical join key. AEMO time is retained for source comparison and market-calendar
features. Weather data will later be converted to UTC before joining because Melbourne civil time
can be UTC+10 or UTC+11.

## Units and meanings

| Field | Unit | Contract |
|---|---:|---|
| `demand_mw` | MW | `DISPATCHREGIONSUM.TOTALDEMAND`; finite and greater than zero |
| `rrp_aud_mwh` | AUD/MWh | `DISPATCHPRICE.RRP`; finite; negative values are valid |
| `interval_end_*` | timestamp | End of the five-minute dispatch interval |
| `report_created_at_*` | timestamp | Creation time from the AEMO control record |

Household retail prices are out of scope. `RRP` is a wholesale regional reference price.

## Bronze layer: immutable evidence

Bronze preserves enough evidence to reproduce every parsed value.

### `bronze_reports`

One record per downloaded ZIP report:

| Field | Description |
|---|---|
| `source_file` | AEMO filename; primary key |
| `source_url` | Exact public URL |
| `sha256` | Content checksum used to detect changed bytes |
| `report_created_at_utc` | Parsed control-record timestamp |
| `first_fetched_at_utc` | First successful download |
| `last_fetched_at_utc` | Most recent successful observation of this report |
| `byte_count` | Downloaded ZIP size |
| `raw_object_path` | Location of the preserved ZIP |
| `parse_status` | `downloaded`, `parsed`, or `rejected` |
| `parse_error` | Explicit failure reason when rejected |

Raw ZIP files will live below `data/bronze/aemo/dispatch/YYYY/MM/DD/` locally and in object storage
after deployment. They are runtime data and must not be committed to Git.

Historical MMS imports use a deterministic Bronze JSON manifest because each trusted observation
depends on both a `DISPATCHREGIONSUM` archive and a `DISPATCHPRICE` archive. The manifest and
`bronze_historical_sources` table retain each component filename, role, byte count, path and
SHA-256 checksum. Historical archives do not expose the original live report-creation timestamp;
the coverage end is stored as an explicitly flagged proxy and must not be interpreted as latency.

### `bronze_rows`

Relevant `PRICE` and `REGIONSUM` source rows are stored as JSON with their original strings,
source table, schema version, and row number. Bronze values are not rounded, aggregated, corrected,
or silently discarded.

## Silver layer: trusted five-minute observations

### `silver_dispatch_5m`

One typed non-intervention observation per `(region, interval_end_utc)`:

| Field | Description |
|---|---|
| `region` | Valid NEM region identifier |
| `interval_end_utc` | Canonical primary-key timestamp |
| `interval_end_aemo` | UTC+10 source timestamp |
| `demand_mw` | Typed `TOTALDEMAND` |
| `rrp_aud_mwh` | Typed five-minute `RRP` |
| `report_created_at_utc` | Source report creation time |
| `source_file` | Foreign key to Bronze lineage |
| `quality_status` | `pass`, `warn`, or `reject` |
| `quality_flags_json` | Machine-readable list of quality findings |

Only `INTERVENTION = 0` enters this table. If a newer correction exists for the same key, the
latest `(report_created_at_utc, source_file)` wins in Silver; all versions remain reproducible in
Bronze.

Negative prices are valid. Price caps and floors change over time, so unusual prices create a
dated quality flag instead of being deleted by one permanent numeric constraint.

## Gold layer: task-specific datasets

### `gold_demand_30m`

Six consecutive five-minute Silver observations form one 30-minute demand interval. Store mean,
minimum, maximum, and last demand plus the source interval count.

Incomplete groups remain visible with `is_complete = 0`; training excludes them by default. Price
is intentionally not averaged into this demand table.

### Price-risk dataset

Price-risk work remains at five-minute granularity and reads `rrp_aud_mwh` from Silver. Thresholds,
prediction horizons, and labels belong to a versioned modelling specification, not the underlying
market-data contract. This prevents aggregation from hiding short price spikes.

## Quality dimensions and gates

| Dimension | Required check |
|---|---|
| Completeness | Expected five-minute timestamp exists for the accepted training range |
| Uniqueness | One Silver row per region and UTC interval end |
| Validity | Typed timestamps/numbers; positive finite demand; finite price |
| Consistency | Price and demand originate from the same region, interval, and report |
| Timeliness | Live report age is measured from report creation time |
| Lineage | Every Silver row references a preserved Bronze report |

Bulk data is not approved for modelling until a quality run reports:

- zero duplicate Silver keys;
- zero unexplained missing intervals in the accepted training range;
- zero null demand or price values;
- 100% Bronze lineage coverage;
- all Gold training intervals containing six five-minute observations.

Rejected records must remain documented. They must never disappear silently.

## Acquisition and evaluation windows

The next acquisition target is:

1. Backfill 1 January 2023 through 31 December 2025.
2. Backfill 2026 to the latest stable historical archive.
3. Bridge the remaining period with current/archive dispatch reports.
4. Continue live collection from that point.

Current certified coverage: VIC1 from `2025-01-01 00:05` through `2026-01-01 00:00` AEMO market
time, containing 105,120 five-minute intervals and 17,520 complete half-hour demand groups. The
persisted annual quality run ID is `78bd500e77e603a068f3080c6305c337`.

Model export `vic1-2025-v1` separates the 30-minute demand target from the five-minute price-risk
target so aggregation cannot conceal price spikes. Its deterministic export ID is
`402b5d8f9fc3a2d83cd154c40368fe6f`; metadata binds both exported file hashes to the annual quality
run and contract version.

The complete 2023-2025 period contains 315,648 expected five-minute VIC1 intervals and 52,608
complete 30-minute groups. Proposed modelling windows are 2023-2024 for initial development, 2025
for validation, and 2026 for a final chronological holdout. These boundaries can change only with
a documented modelling decision.

## Versioning rules

- Schema changes require a numbered migration and a contract-version update.
- Raw Bronze files are immutable; a changed file becomes a new evidenced version.
- Silver transformation code and quality rules are version controlled.
- Gold datasets record the transformation version that created them.
- No model result may be reported without its data window and contract version.

