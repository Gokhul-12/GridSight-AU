import io
import zipfile
from datetime import UTC, datetime, timedelta
from pathlib import Path

from gridsight.lake_collector import get_silver_sequence_status, run_lake_collection
from gridsight.live import DownloadedReport


def report(interval: datetime, sequence: int) -> DownloadedReport:
    market_time = interval.strftime("%Y/%m/%d %H:%M:%S")
    compact_time = interval.strftime("%Y%m%d%H%M")
    csv_text = f"""C,NEMP.WORLD,DISPATCHIS,AEMO,PUBLIC,{interval:%Y/%m/%d},{interval:%H:%M:%S},{sequence}
I,DISPATCH,PRICE,5,SETTLEMENTDATE,RUNNO,REGIONID,DISPATCHINTERVAL,INTERVENTION,RRP
D,DISPATCH,PRICE,5,"{market_time}",1,VIC1,{compact_time},0,{100 + sequence}.25
I,DISPATCH,REGIONSUM,9,SETTLEMENTDATE,RUNNO,REGIONID,DISPATCHINTERVAL,INTERVENTION,TOTALDEMAND
D,DISPATCH,REGIONSUM,9,"{market_time}",1,VIC1,{compact_time},0,{5000 + sequence}.5
C,"END OF REPORT",6
"""
    output = io.BytesIO()
    filename = f"PUBLIC_DISPATCHIS_{compact_time}_{sequence:012d}"
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(f"{filename}.CSV", csv_text)
    return DownloadedReport(
        source_file=f"{filename}.zip",
        source_url=f"https://nemweb.example/{filename}.zip",
        content=output.getvalue(),
        fetched_at=interval.astimezone(UTC),
    )


def sequence_fetcher(reports: list[DownloadedReport]):
    iterator = iter(reports)
    return lambda: next(iterator)


def test_counts_only_distinct_consecutive_silver_intervals(tmp_path: Path) -> None:
    start = datetime(2026, 11, 18, 18, 0, tzinfo=UTC).astimezone(
        timezone_aemo()
    )
    first = report(start, 1)
    reports = [first, first, report(start + timedelta(minutes=5), 2), report(start + timedelta(minutes=10), 3)]
    sleeps: list[float] = []

    result = run_lake_collection(
        tmp_path / "lake.sqlite",
        tmp_path / "raw",
        target_consecutive=3,
        max_cycles=5,
        poll_seconds=1,
        fetcher=sequence_fetcher(reports),
        sleeper=sleeps.append,
    )

    assert result.status == "completed"
    assert result.cycles == 4
    assert result.sequence.consecutive_count == 3
    assert [event["silver_action"] for event in result.events] == [
        "inserted",
        "unchanged",
        "inserted",
        "inserted",
    ]
    assert len(sleeps) == 3


def test_gap_does_not_satisfy_consecutive_target(tmp_path: Path) -> None:
    start = datetime(2026, 11, 18, 18, 0, tzinfo=timezone_aemo())
    reports = [report(start, 1), report(start + timedelta(minutes=10), 2)]

    result = run_lake_collection(
        tmp_path / "lake.sqlite",
        tmp_path / "raw",
        target_consecutive=2,
        max_cycles=2,
        poll_seconds=1,
        fetcher=sequence_fetcher(reports),
        sleeper=lambda _: None,
    )

    assert result.status == "exhausted"
    assert result.sequence.consecutive_count == 1
    assert result.sequence.gap_count == 1
    assert result.sequence.missing_interval_count == 1


def test_fetch_error_is_reported_and_next_cycle_recovers(tmp_path: Path) -> None:
    interval = datetime(2026, 11, 18, 18, 0, tzinfo=timezone_aemo())
    calls = iter([TimeoutError("temporary AEMO timeout"), report(interval, 1)])

    def fetch():
        value = next(calls)
        if isinstance(value, Exception):
            raise value
        return value

    result = run_lake_collection(
        tmp_path / "lake.sqlite",
        tmp_path / "raw",
        target_consecutive=1,
        max_cycles=2,
        poll_seconds=1,
        fetcher=fetch,
        sleeper=lambda _: None,
    )

    assert result.status == "completed"
    assert [event["status"] for event in result.events] == ["error", "ok"]
    assert result.events[0]["stage"] == "fetch"


def test_existing_complete_sequence_requires_no_fetch(tmp_path: Path) -> None:
    database = tmp_path / "lake.sqlite"
    raw_root = tmp_path / "raw"
    interval = datetime(2026, 11, 18, 18, 0, tzinfo=timezone_aemo())
    initial = run_lake_collection(
        database,
        raw_root,
        target_consecutive=1,
        max_cycles=1,
        fetcher=lambda: report(interval, 1),
    )
    assert initial.status == "completed"

    def should_not_fetch() -> DownloadedReport:
        raise AssertionError("fetch should not run")

    result = run_lake_collection(
        database,
        raw_root,
        target_consecutive=1,
        max_cycles=1,
        fetcher=should_not_fetch,
    )
    assert result.status == "completed"
    assert result.cycles == 0
    assert get_silver_sequence_status(database).consecutive_count == 1


def timezone_aemo():
    return datetime.fromisoformat("2026-11-18T18:00:00+10:00").tzinfo
