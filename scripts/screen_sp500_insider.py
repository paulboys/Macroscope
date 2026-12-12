#!/usr/bin/env python
"""Screen the S&P 500 for rising SEC Form 4 insider-trading intensity.

The scan is long: each ticker costs one SEC submissions request plus one
request per Form 4 in the window, which is roughly 160 filings per large cap.
A full 500-ticker run is therefore ~80k requests, or a few hours at the SEC's
10 requests/second limit.  Results are checkpointed after every ticker so an
interrupted run can be resumed with ``--resume``.

Example:
    # Rehearse on 20 tickers first (~5 minutes)
    python scripts/screen_sp500_insider.py --limit 20 --out sp500_insider.csv

    # Full run, resuming if it dies
    python scripts/screen_sp500_insider.py --out sp500_insider.csv --resume

    # Cheaper run: shorter holdings lookback, fewer filings per ticker
    python scripts/screen_sp500_insider.py --holdings-lookback 90 --out cheap.csv
"""

from __future__ import annotations

import argparse
import csv
import io
import sys
import time
import urllib.request
from pathlib import Path

import pandas as pd

from stockcharts.screener.sec_insider import (
    DEFAULT_HOLDINGS_LOOKBACK_DAYS,
    SECClient,
    screen_insider_ticker,
)

WIKIPEDIA_SP500_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"

FIELDNAMES = [
    "ticker",
    "status",
    "cik",
    "recent_insider_shares",
    "baseline_insider_shares",
    "recent_bought_shares",
    "recent_sold_shares",
    "recent_insider_volume_ratio",
    "volume_ratio_increase",
    "volume_increase_unbounded",
    "recent_insider_holding_ratio",
    "holding_ratio_increase",
    "holding_increase_unbounded",
    "recent_insider_holdings",
    "baseline_insider_holdings",
    "detail",
]


def get_sp500_tickers(user_agent: str) -> list[str]:
    """Fetch current S&P 500 constituents from Wikipedia.

    Wikipedia rejects the default urllib user agent, so the SEC one is reused.
    """
    request = urllib.request.Request(WIKIPEDIA_SP500_URL, headers={"User-Agent": user_agent})
    with urllib.request.urlopen(request, timeout=30) as response:
        html = response.read().decode("utf-8")
    table = pd.read_html(io.StringIO(html))[0]
    return [str(symbol).strip().upper() for symbol in table["Symbol"]]


def load_done(path: Path) -> set[str]:
    """Return tickers already written to a checkpoint file."""
    if not path.exists():
        return set()
    with path.open(newline="", encoding="utf-8") as handle:
        return {row["ticker"] for row in csv.DictReader(handle) if row.get("ticker")}


def main() -> None:
    """Entry point: screen the S&P 500 for insider-trading intensity."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True, help="CSV checkpoint/output path")
    parser.add_argument("--recent-days", type=int, default=90)
    parser.add_argument("--baseline-days", type=int, default=None)
    parser.add_argument(
        "--holdings-lookback",
        type=int,
        default=DEFAULT_HOLDINGS_LOOKBACK_DAYS,
        help="Days of extra history searched for standing holdings. Lower is "
        "much faster but leaves more holding ratios undefined.",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=0.15,
        help="Seconds between SEC requests. Keep at or above 0.1 to stay "
        "inside the SEC 10 requests/second limit.",
    )
    parser.add_argument("--min-volume-increase", type=float, default=None)
    parser.add_argument("--min-holding-increase", type=float, default=None)
    parser.add_argument("--limit", type=int, default=None, help="Screen only the first N tickers")
    parser.add_argument("--resume", action="store_true", help="Skip tickers already in --out")
    parser.add_argument("--user-agent", default=None, help="Overrides SEC_USER_AGENT")
    args = parser.parse_args()

    client = SECClient(user_agent=args.user_agent, request_delay=args.delay)
    tickers = get_sp500_tickers(client.user_agent)
    if args.limit:
        tickers = tickers[: args.limit]

    done = load_done(args.out) if args.resume else set()
    pending = [ticker for ticker in tickers if ticker not in done]
    print(f"{len(tickers)} constituents, {len(done)} already done, {len(pending)} to screen")
    if not pending:
        return

    is_new = not args.out.exists() or not args.resume
    handle = args.out.open("w" if is_new else "a", newline="", encoding="utf-8")
    writer = csv.DictWriter(handle, fieldnames=FIELDNAMES)
    if is_new:
        writer.writeheader()

    counts = {"pass": 0, "filtered": 0, "error": 0}
    started = time.time()
    try:
        for index, ticker in enumerate(pending, start=1):
            row: dict[str, object] = {"ticker": ticker}
            try:
                result = screen_insider_ticker(
                    ticker,
                    recent_days=args.recent_days,
                    baseline_days=args.baseline_days,
                    min_volume_increase=args.min_volume_increase,
                    min_holding_increase=args.min_holding_increase,
                    holdings_lookback_days=args.holdings_lookback,
                    client=client,
                )
            except Exception as error:  # noqa: BLE001 - recorded, not hidden
                counts["error"] += 1
                row |= {"status": "error", "detail": f"{type(error).__name__}: {error}"}
            else:
                if result is None:
                    counts["filtered"] += 1
                    row |= {"status": "filtered"}
                else:
                    counts["pass"] += 1
                    row |= {
                        "status": "pass",
                        "cik": result.cik,
                        "recent_insider_shares": result.recent_insider_shares,
                        "baseline_insider_shares": result.baseline_insider_shares,
                        "recent_bought_shares": result.recent_bought_shares,
                        "recent_sold_shares": result.recent_sold_shares,
                        "recent_insider_volume_ratio": result.recent_insider_volume_ratio,
                        "volume_ratio_increase": result.volume_ratio_increase,
                        "volume_increase_unbounded": result.volume_increase_unbounded,
                        "recent_insider_holding_ratio": result.recent_insider_holding_ratio,
                        "holding_ratio_increase": result.holding_ratio_increase,
                        "holding_increase_unbounded": result.holding_increase_unbounded,
                        "recent_insider_holdings": result.recent_insider_holdings,
                        "baseline_insider_holdings": result.baseline_insider_holdings,
                    }
                    if result.recent_insider_shares == 0 and result.baseline_insider_shares == 0:
                        # Often a CIK that no longer carries the Form 4 history,
                        # e.g. after a holding-company reorganization.
                        row["detail"] = "no counted insider activity in either window"
            writer.writerow(row)
            handle.flush()  # checkpoint: the run is resumable after any crash

            elapsed = time.time() - started
            remaining = (len(pending) - index) * (elapsed / index)
            print(
                f"[{index}/{len(pending)}] {ticker:<6} {str(row['status']):<8} "
                f"pass={counts['pass']} filtered={counts['filtered']} err={counts['error']} "
                f"| {elapsed / 60:.1f}m elapsed, ~{remaining / 60:.0f}m left",
                flush=True,
            )
    except KeyboardInterrupt:
        print("\ninterrupted - rerun with --resume to continue", file=sys.stderr)
    finally:
        handle.close()

    print(f"\nwrote {args.out}: {counts}")


if __name__ == "__main__":
    main()
