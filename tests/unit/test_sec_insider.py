import json
from datetime import date, timedelta
from unittest.mock import patch

import pandas as pd

from stockcharts.screener.sec_insider import (
    Form4Data,
    InsiderHolding,
    SECClient,
    SECFiling,
    SECInsiderTransaction,
    fetch_form4_data,
    parse_form4,
    screen_insider_ticker,
)

FORM4_XML = b"""
<ownershipDocument>
  <issuer>
    <issuerName>Example Corp</issuerName>
  </issuer>
  <periodOfReport>2024-01-04</periodOfReport>
  <reportingOwner>
    <reportingOwnerId><rptOwnerName>Jane Doe</rptOwnerName></reportingOwnerId>
    <reportingOwnerRelationship><officerTitle>Chief Financial Officer</officerTitle></reportingOwnerRelationship>
  </reportingOwner>
  <nonDerivativeTable>
    <nonDerivativeTransaction>
      <securityTitle><value>Common Stock</value></securityTitle>
      <transactionDate><value>2024-01-04</value></transactionDate>
      <transactionCoding><transactionCode>P</transactionCode></transactionCoding>
      <transactionAmounts>
        <transactionShares><value>50</value></transactionShares>
        <transactionPricePerShare><value>10.25</value></transactionPricePerShare>
        <transactionAcquiredDisposedCode><value>A</value></transactionAcquiredDisposedCode>
      </transactionAmounts>
      <postTransactionAmounts>
        <sharesOwnedFollowingTransaction><value>1050</value></sharesOwnedFollowingTransaction>
      </postTransactionAmounts>
      <ownershipNature><directOrIndirectOwnership><value>D</value></directOrIndirectOwnership></ownershipNature>
    </nonDerivativeTransaction>
    <nonDerivativeHolding>
      <securityTitle><value>Common Stock</value></securityTitle>
      <postTransactionAmounts>
        <sharesOwnedFollowingTransaction><value>1050</value></sharesOwnedFollowingTransaction>
      </postTransactionAmounts>
      <ownershipNature><directOrIndirectOwnership><value>D</value></directOrIndirectOwnership></ownershipNature>
    </nonDerivativeHolding>
  </nonDerivativeTable>
</ownershipDocument>
"""


def _filing() -> SECFiling:
    return SECFiling(
        cik="0000000001",
        accession_number="0000000001-24-000001",
        form="4",
        filing_date=date(2024, 1, 5),
        report_date=date(2024, 1, 4),
        primary_document="form4.xml",
    )


def test_document_url_strips_xsl_rendering_prefix():
    filing = SECFiling(
        cik="0000320193",
        accession_number="0001631982-25-000011",
        form="4",
        filing_date=date(2025, 11, 12),
        report_date=date(2025, 11, 7),
        primary_document="xslF345X05/wk-form4_1762990206.xml",
    )

    assert filing.document_url.endswith("/320193/000163198225000011/wk-form4_1762990206.xml")


def test_document_url_keeps_plain_primary_document():
    assert _filing().document_url.endswith("/1/000000000124000001/form4.xml")


def test_parse_form4_reads_transaction_and_holding():
    parsed = parse_form4(FORM4_XML, _filing())

    assert len(parsed.transactions) == 1
    transaction = parsed.transactions[0]
    assert transaction.insider_name == "Jane Doe"
    assert transaction.insider_title == "Chief Financial Officer"
    assert transaction.transaction_code == "P"
    assert transaction.acquired_disposed == "A"
    assert transaction.shares == 50.0
    assert transaction.price_per_share == 10.25
    assert transaction.shares_owned_following == 1050.0

    assert len(parsed.holdings) == 2
    assert all(holding.shares_owned == 1050.0 for holding in parsed.holdings)


def test_client_sends_user_agent_and_fetches_form4_document():
    submissions = b'{"filings":{"recent":{"form":["4"],"filingDate":["2024-01-05"],"reportDate":["2024-01-04"],"accessionNumber":["0000000001-24-000001"],"primaryDocument":["form4.xml"]},"files":[]}}'
    calls: list[tuple[str, str]] = []

    class Response:
        def __init__(self, payload: bytes) -> None:
            self.payload = payload

        def read(self) -> bytes:
            return self.payload

        def close(self) -> None:
            return None

    def opener(request, timeout):
        calls.append((request.full_url, request.get_header("User-agent")))
        payload = submissions if "data.sec.gov/submissions" in request.full_url else FORM4_XML
        return Response(payload)

    client = SECClient(user_agent="Test App test@example.com", opener=opener)
    data = client.get_filings("0000000001", start=date(2024, 1, 1), end=date(2024, 1, 10))
    document = client.fetch_filing_document(data[0])

    assert data[0].accession_number == "0000000001-24-000001"
    assert document == FORM4_XML
    assert calls[0][1] == "Test App test@example.com"


def test_screen_requires_both_relative_activity_measures():
    def transaction(day: date, shares: float, holding: float) -> SECInsiderTransaction:
        return SECInsiderTransaction(
            cik="0000000001",
            accession_number=f"{day.isoformat()}-1",
            filing_date=day,
            report_date=day,
            transaction_date=day,
            insider_name="Jane Doe",
            insider_title=None,
            security_title="Common Stock",
            transaction_code="P",
            acquired_disposed="A",
            shares=shares,
            price_per_share=10.0,
            shares_owned_following=holding,
            ownership_form="D",
            filing_url="https://www.sec.gov/Archives/example.xml",
        )

    data = Form4Data(
        transactions=(
            transaction(date(2024, 1, 2), 10, 1000),
            transaction(date(2024, 1, 5), 50, 1050),
        ),
        holdings=(
            InsiderHolding(
                cik="0000000001",
                accession_number="baseline",
                observation_date=date(2024, 1, 3),
                filing_date=date(2024, 1, 3),
                insider_name="Jane Doe",
                security_title="Common Stock",
                shares_owned=1000,
                ownership_form="D",
            ),
            InsiderHolding(
                cik="0000000001",
                accession_number="recent",
                observation_date=date(2024, 1, 6),
                filing_date=date(2024, 1, 6),
                insider_name="Jane Doe",
                security_title="Common Stock",
                shares_owned=1050,
                ownership_form="D",
            ),
        ),
    )
    ohlc = pd.DataFrame(
        {"Volume": [1000.0] * 6},
        index=pd.date_range("2024-01-01", periods=6, freq="D"),
    )

    with patch("stockcharts.screener.sec_insider.fetch_form4_data", return_value=data):
        result = screen_insider_ticker(
            "EXAMPLE",
            recent_days=3,
            end_date=date(2024, 1, 6),
            client=SECClient(user_agent="Test App test@example.com"),
            ohlc=ohlc,
        )

    assert result is not None
    assert result.recent_insider_volume_ratio == 50 / 3000
    assert result.baseline_insider_volume_ratio == 10 / 3000
    assert result.volume_ratio_increase == 5.0
    assert result.recent_insider_holding_ratio == 50 / 1050
    assert result.baseline_insider_holding_ratio == 10 / 1000
    assert result.holding_ratio_increase > 4.0


def _transaction(day: date, shares: float, holding: float) -> SECInsiderTransaction:
    return SECInsiderTransaction(
        cik="0000000001",
        accession_number=f"{day.isoformat()}-1",
        filing_date=day,
        report_date=day,
        transaction_date=day,
        insider_name="Jane Doe",
        insider_title=None,
        security_title="Common Stock",
        transaction_code="P",
        acquired_disposed="A",
        shares=shares,
        price_per_share=10.0,
        shares_owned_following=holding,
        ownership_form="D",
        filing_url="https://www.sec.gov/Archives/example.xml",
    )


def _holding(day: date, shares: float, accession: str) -> InsiderHolding:
    return InsiderHolding(
        cik="0000000001",
        accession_number=accession,
        observation_date=day,
        filing_date=day,
        insider_name="Jane Doe",
        security_title="Common Stock",
        shares_owned=shares,
        ownership_form="D",
    )


def _flat_ohlc() -> pd.DataFrame:
    return pd.DataFrame(
        {"Volume": [1000.0] * 6},
        index=pd.date_range("2024-01-01", periods=6, freq="D"),
    )


def test_zero_baseline_is_unbounded_rather_than_infinite():
    """A zero baseline with recent activity must stay finite and JSON-safe."""
    data = Form4Data(
        transactions=(_transaction(date(2024, 1, 5), 50, 1050),),
        holdings=(_holding(date(2024, 1, 3), 1000, "baseline"),),
    )

    with patch("stockcharts.screener.sec_insider.fetch_form4_data", return_value=data):
        result = screen_insider_ticker(
            "EXAMPLE",
            recent_days=3,
            end_date=date(2024, 1, 6),
            ohlc=_flat_ohlc(),
        )

    assert result is not None
    assert result.baseline_insider_volume_ratio == 0.0
    assert result.volume_ratio_increase is None
    assert result.volume_increase_unbounded is True
    assert result.holding_increase_unbounded is True
    # An infinity would make this raise ValueError under allow_nan=False.
    json.dumps(
        {
            "volume": result.volume_ratio_increase,
            "holding": result.holding_ratio_increase,
        },
        allow_nan=False,
    )


def test_unbounded_increase_passes_increase_thresholds():
    """Zero-baseline hits must survive the default min_*_increase filters."""
    data = Form4Data(
        transactions=(_transaction(date(2024, 1, 5), 50, 1050),),
        holdings=(_holding(date(2024, 1, 3), 1000, "baseline"),),
    )

    with patch("stockcharts.screener.sec_insider.fetch_form4_data", return_value=data):
        result = screen_insider_ticker(
            "EXAMPLE",
            recent_days=3,
            end_date=date(2024, 1, 6),
            min_volume_increase=10.0,
            min_holding_increase=10.0,
            ohlc=_flat_ohlc(),
        )

    assert result is not None
    assert result.volume_increase_unbounded is True


def test_quiet_windows_report_no_change_not_unbounded():
    """No activity in either window is a 1.0 multiple, not an unbounded jump."""
    data = Form4Data(transactions=(), holdings=(_holding(date(2024, 1, 3), 1000, "b"),))

    with patch("stockcharts.screener.sec_insider.fetch_form4_data", return_value=data):
        result = screen_insider_ticker(
            "0000000001",  # numeric: resolves without an SEC round trip
            recent_days=3,
            end_date=date(2024, 1, 6),
            min_volume_increase=None,
            min_holding_increase=None,
            ohlc=_flat_ohlc(),
        )

    assert result is not None
    assert result.volume_ratio_increase == 1.0
    assert result.volume_increase_unbounded is False


def test_holdings_carry_forward_from_before_the_window():
    """Holdings are a level: a window with no filings is a gap, not a zero."""
    captured: dict[str, object] = {}
    filings_seen: list[date] = []

    class Response:
        def __init__(self, payload: bytes) -> None:
            self.payload = payload

        def read(self) -> bytes:
            return self.payload

        def close(self) -> None:
            return None

    submissions = (
        b'{"filings":{"recent":{"form":["4"],"filingDate":["2023-02-01"],'
        b'"reportDate":["2023-02-01"],"accessionNumber":["0000000001-23-000001"],'
        b'"primaryDocument":["form4.xml"]},"files":[]}}'
    )
    # periodOfReport drives observation_date, so this filing reports a holding
    # level a year before the requested window.
    old_form4 = FORM4_XML.replace(b"2024-01-04", b"2023-02-01")

    def opener(request, timeout):
        if "data.sec.gov/submissions" in request.full_url:
            return Response(submissions)
        return Response(old_form4)

    client = SECClient(user_agent="Test App test@example.com", opener=opener)
    real_get_filings = client.get_filings

    def spy(identifier, start=None, end=None, **kwargs):
        captured["start"] = start
        result = real_get_filings(identifier, start=start, end=end, **kwargs)
        filings_seen.extend(filing.filing_date for filing in result)
        return result

    client.get_filings = spy  # type: ignore[method-assign]

    data = fetch_form4_data(
        "0000000001",
        start=date(2024, 1, 1),
        end=date(2024, 1, 6),
        client=client,
        holdings_lookback_days=365,
    )

    # The 2023-02-01 filing sits a year before the window and is still reached.
    assert captured["start"] == date(2024, 1, 1) - timedelta(days=365 + 45)
    assert filings_seen == [date(2023, 2, 1)]
    # Its holdings are retained as a standing level...
    assert data.holdings
    assert all(holding.observation_date < date(2024, 1, 1) for holding in data.holdings)
    # ...while its transactions stay outside the requested range.
    assert data.transactions == ()


def test_holdings_lookback_rejects_negative_values():
    try:
        fetch_form4_data(
            "0000000001", start=date(2024, 1, 1), end=date(2024, 1, 6), holdings_lookback_days=-1
        )
    except ValueError as error:
        assert "holdings_lookback_days" in str(error)
    else:  # pragma: no cover
        raise AssertionError("expected ValueError")
