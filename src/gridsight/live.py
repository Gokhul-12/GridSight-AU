from __future__ import annotations

import csv
import io
import re
import zipfile
from dataclasses import asdict, dataclass
from datetime import UTC, datetime, timedelta, timezone
from typing import Any

import requests

DISPATCH_INDEX_URL = "https://nemweb.com.au/Reports/Current/DispatchIS_Reports/"
REPORT_PATTERN = re.compile(r"PUBLIC_DISPATCHIS_\d{12}_\d+\.zip")
AEMO_TIME = timezone(timedelta(hours=10), name="AEMO")
MAX_REPORT_BYTES = 5_000_000


@dataclass(frozen=True)
class LiveObservation:
    market_time: datetime
    report_created_at: datetime
    fetched_at: datetime
    region: str
    demand_mw: float
    price_aud_mwh: float
    source_file: str
    source_url: str

    @property
    def report_age_seconds(self) -> float:
        """Seconds since AEMO generated the report."""
        return (self.fetched_at - self.report_created_at).total_seconds()

    @property
    def seconds_until_interval_end(self) -> float:
        """Seconds until the settlement-labelled interval ends; negative after it ends."""
        return (self.market_time - self.fetched_at).total_seconds()

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        for field in ("market_time", "report_created_at", "fetched_at"):
            result[field] = result[field].isoformat()
        result["report_age_seconds"] = round(self.report_age_seconds, 1)
        result["seconds_until_interval_end"] = round(self.seconds_until_interval_end, 1)
        return result


@dataclass(frozen=True)
class DownloadedReport:
    source_file: str
    source_url: str
    content: bytes
    fetched_at: datetime


def discover_latest_report(index_html: str) -> str:
    """Return the newest valid report filename advertised by the AEMO index."""
    filenames = set(REPORT_PATTERN.findall(index_html))
    if not filenames:
        raise ValueError("No AEMO dispatch reports found in the directory listing")
    return max(filenames)


def parse_aemo_market_time(value: str) -> datetime:
    """Parse an AEMO market timestamp as fixed UTC+10 interval time."""
    return datetime.strptime(value, "%Y/%m/%d %H:%M:%S").replace(tzinfo=AEMO_TIME)


def _records_by_table(csv_text: str) -> tuple[datetime, dict[tuple[str, str], list[dict[str, str]]]]:
    headers: dict[tuple[str, str], list[str]] = {}
    records: dict[tuple[str, str], list[dict[str, str]]] = {}
    report_created_at: datetime | None = None

    for row in csv.reader(io.StringIO(csv_text)):
        if not row:
            continue
        if row[0] == "C" and len(row) >= 7:
            report_created_at = parse_aemo_market_time(f"{row[5]} {row[6]}")
        elif row[0] == "I" and len(row) >= 5:
            key = (row[1], row[2])
            headers[key] = row[4:]
        elif row[0] == "D" and len(row) >= 5:
            key = (row[1], row[2])
            if key in headers:
                records.setdefault(key, []).append(dict(zip(headers[key], row[4:], strict=False)))

    if report_created_at is None:
        raise ValueError("AEMO control record is missing its report creation timestamp")
    return report_created_at, records


def parse_report_created_at(csv_text: str) -> datetime:
    """Return the timezone-aware creation timestamp from an AEMO control record."""
    report_created_at, _ = _records_by_table(csv_text)
    return report_created_at


def extract_dispatch_csv(content: bytes) -> str:
    """Validate a dispatch ZIP and return its single CSV as text."""
    if len(content) > MAX_REPORT_BYTES:
        raise ValueError("AEMO dispatch report exceeded the configured size limit")
    with zipfile.ZipFile(io.BytesIO(content)) as archive:
        csv_names = [name for name in archive.namelist() if name.upper().endswith(".CSV")]
        if len(csv_names) != 1:
            raise ValueError(f"Expected one CSV in the dispatch archive; found {len(csv_names)}")
        return archive.read(csv_names[0]).decode("utf-8-sig")


def parse_dispatch_report(
    csv_text: str,
    region: str,
    source_file: str,
    source_url: str,
    fetched_at: datetime | None = None,
) -> LiveObservation:
    """Extract a consistent regional price and demand observation from one report."""
    region = region.upper()
    report_created_at, records = _records_by_table(csv_text)

    def select(table: tuple[str, str]) -> dict[str, str]:
        matches = [
            row
            for row in records.get(table, [])
            if row.get("REGIONID") == region and row.get("INTERVENTION") == "0"
        ]
        if len(matches) != 1:
            raise ValueError(
                f"Expected one non-intervention {table[1]} row for {region}; found {len(matches)}"
            )
        return matches[0]

    price = select(("DISPATCH", "PRICE"))
    demand = select(("DISPATCH", "REGIONSUM"))
    if price["SETTLEMENTDATE"] != demand["SETTLEMENTDATE"]:
        raise ValueError("Price and demand rows refer to different dispatch intervals")

    fetched = fetched_at or datetime.now(UTC)
    if fetched.tzinfo is None:
        raise ValueError("fetched_at must be timezone-aware")
    return LiveObservation(
        market_time=parse_aemo_market_time(price["SETTLEMENTDATE"]),
        report_created_at=report_created_at,
        fetched_at=fetched,
        region=region,
        demand_mw=float(demand["TOTALDEMAND"]),
        price_aud_mwh=float(price["RRP"]),
        source_file=source_file,
        source_url=source_url,
    )


def fetch_latest_report(
    session: requests.Session | None = None,
    timeout_seconds: float = 15.0,
) -> DownloadedReport:
    """Discover and download AEMO's latest public dispatch report without transforming it."""
    client = session or requests.Session()
    index_response = client.get(DISPATCH_INDEX_URL, timeout=timeout_seconds)
    index_response.raise_for_status()
    filename = discover_latest_report(index_response.text)
    source_url = f"{DISPATCH_INDEX_URL}{filename}"

    report_response = client.get(source_url, timeout=timeout_seconds)
    report_response.raise_for_status()
    content = report_response.content
    extract_dispatch_csv(content)
    return DownloadedReport(
        source_file=filename,
        source_url=source_url,
        content=content,
        fetched_at=datetime.now(UTC),
    )


def fetch_latest_observation(
    region: str = "VIC1",
    session: requests.Session | None = None,
    timeout_seconds: float = 15.0,
) -> LiveObservation:
    """Discover, download, and parse AEMO's latest public dispatch report."""
    report = fetch_latest_report(session=session, timeout_seconds=timeout_seconds)
    return parse_dispatch_report(
        extract_dispatch_csv(report.content),
        region=region,
        source_file=report.source_file,
        source_url=report.source_url,
        fetched_at=report.fetched_at,
    )

