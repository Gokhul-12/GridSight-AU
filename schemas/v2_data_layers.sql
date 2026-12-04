PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS bronze_reports (
    source_file TEXT PRIMARY KEY,
    source_url TEXT NOT NULL,
    sha256 TEXT NOT NULL CHECK (length(sha256) = 64),
    report_created_at_utc TEXT NOT NULL,
    first_fetched_at_utc TEXT NOT NULL,
    last_fetched_at_utc TEXT NOT NULL,
    byte_count INTEGER NOT NULL CHECK (byte_count > 0),
    raw_object_path TEXT NOT NULL,
    parse_status TEXT NOT NULL CHECK (parse_status IN ('downloaded', 'parsed', 'rejected')),
    parse_error TEXT,
    inserted_at_utc TEXT NOT NULL,
    updated_at_utc TEXT NOT NULL,
    CHECK (parse_status = 'rejected' OR parse_error IS NULL)
);

CREATE TABLE IF NOT EXISTS bronze_rows (
    source_file TEXT NOT NULL REFERENCES bronze_reports(source_file),
    row_number INTEGER NOT NULL CHECK (row_number > 0),
    source_table TEXT NOT NULL CHECK (source_table IN ('PRICE', 'REGIONSUM')),
    schema_version TEXT NOT NULL,
    raw_record_json TEXT NOT NULL CHECK (json_valid(raw_record_json)),
    inserted_at_utc TEXT NOT NULL,
    PRIMARY KEY (source_file, row_number)
);

CREATE TABLE IF NOT EXISTS bronze_historical_sources (
    manifest_source_file TEXT NOT NULL REFERENCES bronze_reports(source_file),
    source_role TEXT NOT NULL CHECK (source_role IN ('demand', 'price')),
    source_file TEXT NOT NULL,
    sha256 TEXT NOT NULL CHECK (length(sha256) = 64),
    byte_count INTEGER NOT NULL CHECK (byte_count > 0),
    raw_object_path TEXT NOT NULL,
    PRIMARY KEY (manifest_source_file, source_role)
);

CREATE INDEX IF NOT EXISTS idx_bronze_historical_source_file
ON bronze_historical_sources (source_file);

CREATE TABLE IF NOT EXISTS silver_dispatch_5m (
    region TEXT NOT NULL CHECK (region IN ('NSW1', 'QLD1', 'SA1', 'TAS1', 'VIC1')),
    interval_end_utc TEXT NOT NULL,
    interval_end_aemo TEXT NOT NULL,
    demand_mw REAL NOT NULL CHECK (demand_mw > 0),
    rrp_aud_mwh REAL NOT NULL,
    report_created_at_utc TEXT NOT NULL,
    source_file TEXT NOT NULL REFERENCES bronze_reports(source_file),
    quality_status TEXT NOT NULL CHECK (quality_status IN ('pass', 'warn', 'reject')),
    quality_flags_json TEXT NOT NULL DEFAULT '[]' CHECK (json_valid(quality_flags_json)),
    transformation_version TEXT NOT NULL,
    inserted_at_utc TEXT NOT NULL,
    updated_at_utc TEXT NOT NULL,
    PRIMARY KEY (region, interval_end_utc)
);

CREATE INDEX IF NOT EXISTS idx_silver_dispatch_interval
ON silver_dispatch_5m (interval_end_utc);

CREATE TABLE IF NOT EXISTS gold_demand_30m (
    region TEXT NOT NULL CHECK (region IN ('NSW1', 'QLD1', 'SA1', 'TAS1', 'VIC1')),
    interval_end_utc TEXT NOT NULL,
    interval_end_aemo TEXT NOT NULL,
    demand_mw_mean REAL NOT NULL CHECK (demand_mw_mean > 0),
    demand_mw_min REAL NOT NULL CHECK (demand_mw_min > 0),
    demand_mw_max REAL NOT NULL CHECK (demand_mw_max > 0),
    demand_mw_last REAL NOT NULL CHECK (demand_mw_last > 0),
    source_interval_count INTEGER NOT NULL CHECK (source_interval_count BETWEEN 1 AND 6),
    completeness_ratio REAL NOT NULL CHECK (completeness_ratio BETWEEN 0 AND 1),
    is_complete INTEGER NOT NULL CHECK (is_complete IN (0, 1)),
    quality_flags_json TEXT NOT NULL DEFAULT '[]' CHECK (json_valid(quality_flags_json)),
    transformation_version TEXT NOT NULL,
    created_at_utc TEXT NOT NULL,
    PRIMARY KEY (region, interval_end_utc),
    CHECK (
        (is_complete = 1 AND source_interval_count = 6 AND completeness_ratio = 1.0)
        OR is_complete = 0
    ),
    CHECK (demand_mw_min <= demand_mw_mean AND demand_mw_mean <= demand_mw_max)
);

CREATE TABLE IF NOT EXISTS data_quality_runs (
    quality_run_id TEXT PRIMARY KEY,
    contract_version TEXT NOT NULL,
    region TEXT NOT NULL CHECK (region IN ('NSW1', 'QLD1', 'SA1', 'TAS1', 'VIC1')),
    window_start_utc TEXT NOT NULL,
    window_end_utc TEXT NOT NULL,
    expected_intervals INTEGER NOT NULL CHECK (expected_intervals >= 0),
    actual_intervals INTEGER NOT NULL CHECK (actual_intervals >= 0),
    duplicate_keys INTEGER NOT NULL CHECK (duplicate_keys >= 0),
    missing_intervals INTEGER NOT NULL CHECK (missing_intervals >= 0),
    rejected_records INTEGER NOT NULL CHECK (rejected_records >= 0),
    lineage_coverage_ratio REAL NOT NULL CHECK (lineage_coverage_ratio BETWEEN 0 AND 1),
    status TEXT NOT NULL CHECK (status IN ('pass', 'warn', 'fail')),
    report_json TEXT NOT NULL CHECK (json_valid(report_json)),
    created_at_utc TEXT NOT NULL
);

