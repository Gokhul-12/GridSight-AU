from datetime import UTC, datetime

import pytest

from gridsight.live import discover_latest_report, parse_dispatch_report

SAMPLE_REPORT = """C,NEMP.WORLD,DISPATCHIS,AEMO,PUBLIC,2026/11/18,15:10:07,123
I,DISPATCH,PRICE,5,SETTLEMENTDATE,RUNNO,REGIONID,DISPATCHINTERVAL,INTERVENTION,RRP
D,DISPATCH,PRICE,5,"2026/11/18 15:15:00",1,NSW1,20261118135,0,75.81
D,DISPATCH,PRICE,5,"2026/11/18 15:15:00",1,VIC1,20261118135,0,-0.56
I,DISPATCH,REGIONSUM,9,SETTLEMENTDATE,RUNNO,REGIONID,DISPATCHINTERVAL,INTERVENTION,TOTALDEMAND
D,DISPATCH,REGIONSUM,9,"2026/11/18 15:15:00",1,NSW1,20261118135,0,5963.48
D,DISPATCH,REGIONSUM,9,"2026/11/18 15:15:00",1,VIC1,20261118135,0,4190.12
C,"END OF REPORT",8
"""


def test_discovers_latest_report_without_trusting_other_links() -> None:
    html = """
    <a href="PUBLIC_DISPATCHIS_202611181500_123.zip">old</a>
    <a href="https://evil.example/file.zip">untrusted</a>
    <a href="PUBLIC_DISPATCHIS_202611181505_456.zip">new</a>
    """
    assert discover_latest_report(html) == "PUBLIC_DISPATCHIS_202611181505_456.zip"


def test_parses_price_and_demand_from_same_report() -> None:
    fetched_at = datetime(2026, 11, 18, 5, 16, tzinfo=UTC)
    result = parse_dispatch_report(
        SAMPLE_REPORT,
        region="vic1",
        source_file="PUBLIC_DISPATCHIS_202611181515_123.zip",
        source_url="https://nemweb.example/report.zip",
        fetched_at=fetched_at,
    )
    assert result.region == "VIC1"
    assert result.demand_mw == 4190.12
    assert result.price_aud_mwh == -0.56
    assert result.report_age_seconds == 353
    assert result.seconds_until_interval_end == -60


def test_rejects_missing_region() -> None:
    with pytest.raises(ValueError, match="found 0"):
        parse_dispatch_report(
            SAMPLE_REPORT,
            region="TAS1",
            source_file="report.zip",
            source_url="https://nemweb.example/report.zip",
        )
