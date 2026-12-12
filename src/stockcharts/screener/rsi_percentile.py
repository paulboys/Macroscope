"""RSI Historic Percentile screener for NASDAQ stocks.

Screens stocks for extreme RSI readings by ranking the current RSI value
against its own rolling history. Identifies tickers where RSI is at
historically unusual levels (e.g., 5th percentile = deeply oversold relative
to its own history).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from stockcharts.data.fetch import fetch_ohlc, fetch_ohlc_batch
from stockcharts.indicators.rsi import compute_rsi
from stockcharts.screener.nasdaq import get_nasdaq_tickers


@dataclass
class RsiPercentileResult:
    """Result from RSI historic percentile screening.

    Attributes:
        ticker: Stock symbol.
        company_name: Company name from NASDAQ listing.
        close_price: Most recent close price.
        rsi: Current RSI value (0-100).
        rsi_percentile: Where current RSI sits vs its own history (0-100).
            Low values (< 10) = RSI rarely this low → deeply oversold.
            High values (> 90) = RSI rarely this high → deeply overbought.
        rsi_min: Minimum RSI observed in the lookback window.
        rsi_max: Maximum RSI observed in the lookback window.
        rsi_mean: Mean RSI over the lookback window.
        rsi_std: Standard deviation of RSI over the lookback window.
        interval: Candle interval used ('1d', '1wk', '1mo').
        lookback_bars: Number of bars used for percentile ranking.
        avg_volume: Average trading volume over recent period.
        signal: Human-readable signal label.
    """

    ticker: str
    company_name: str
    close_price: float
    rsi: float
    rsi_percentile: float
    rsi_min: float
    rsi_max: float
    rsi_mean: float
    rsi_std: float
    interval: str
    lookback_bars: int
    avg_volume: float
    signal: str


def _classify_signal(percentile: float) -> str:
    """Return a human-readable signal from the RSI percentile rank.

    Args:
        percentile: RSI percentile (0-100).

    Returns:
        Signal label string.
    """
    if percentile <= 5:
        return "Extreme Oversold"
    if percentile <= 15:
        return "Oversold"
    if percentile <= 30:
        return "Low"
    if percentile >= 95:
        return "Extreme Overbought"
    if percentile >= 85:
        return "Overbought"
    if percentile >= 70:
        return "High"
    return "Neutral"


def _process_ticker_df(
    ticker: str,
    df: pd.DataFrame,
    interval: str,
    rsi_period: int = 14,
    company_name: str | None = None,
) -> RsiPercentileResult | None:
    """Process a single ticker DataFrame to compute RSI percentile.

    Args:
        ticker: Stock symbol.
        df: OHLC DataFrame with Close and Volume columns.
        interval: Candle interval used.
        rsi_period: RSI calculation period.
        company_name: Optional company name.

    Returns:
        RsiPercentileResult or None if insufficient data.
    """
    try:
        if df is None or df.empty or len(df) < rsi_period + 20:
            return None

        close = df["Close"]
        rsi_series = compute_rsi(close, period=rsi_period)

        # Drop NaN seed values
        rsi_valid = rsi_series.dropna()
        if len(rsi_valid) < 20:
            return None

        current_rsi = float(rsi_valid.iloc[-1])

        # Percentile: what fraction of historical RSI values are <= current
        rsi_arr = rsi_valid.to_numpy(dtype=float)
        percentile = float(np.sum(rsi_arr <= current_rsi) / len(rsi_arr) * 100)

        volume_window = min(20, len(df))
        avg_volume = float(df["Volume"].tail(volume_window).mean())

        return RsiPercentileResult(
            ticker=ticker,
            company_name=company_name or ticker,
            close_price=float(close.iloc[-1]),
            rsi=round(current_rsi, 2),
            rsi_percentile=round(percentile, 2),
            rsi_min=round(float(rsi_arr.min()), 2),
            rsi_max=round(float(rsi_arr.max()), 2),
            rsi_mean=round(float(rsi_arr.mean()), 2),
            rsi_std=round(float(rsi_arr.std()), 2),
            interval=interval,
            lookback_bars=len(rsi_arr),
            avg_volume=avg_volume,
            signal=_classify_signal(percentile),
        )
    except Exception:
        return None


def screen_rsi_percentile(
    tickers: list[str] | None = None,
    interval: str = "1d",
    lookback: str = "2y",
    rsi_period: int = 14,
    min_price: float | None = None,
    max_price: float | None = None,
    min_volume: float | None = None,
    max_percentile: float | None = None,
    min_percentile: float | None = None,
    signal_filter: Literal["oversold", "overbought", "all"] = "all",
    batch_size: int | None = 50,
    verbose: bool = True,
) -> list[RsiPercentileResult]:
    """Screen stocks for extreme RSI readings relative to their own history.

    Args:
        tickers: List of ticker symbols (if None, uses all NASDAQ).
        interval: Candle interval - '1d', '1wk', '1mo' (default: '1d').
        lookback: Historical period for RSI history (default: '2y').
            Longer lookback = more history for percentile ranking.
        rsi_period: RSI calculation period (default: 14).
        min_price: Minimum stock price filter.
        max_price: Maximum stock price filter.
        min_volume: Minimum average daily volume filter.
        max_percentile: Only include results with percentile <= this value.
            E.g., 15 to find oversold tickers (RSI in bottom 15% of history).
        min_percentile: Only include results with percentile >= this value.
            E.g., 85 to find overbought tickers.
        signal_filter: Quick filter - 'oversold' (<=30), 'overbought' (>=70), 'all'.
        batch_size: Tickers per batch for parallel download (default: 50).
        verbose: Print progress messages (default: True).

    Returns:
        List of RsiPercentileResult objects sorted by percentile ascending.
    """
    if tickers is None:
        if verbose:
            print("Fetching NASDAQ ticker list...")
        tickers = get_nasdaq_tickers()

    if verbose:
        mode_msg = f"batch size {batch_size}" if batch_size else "sequential"
        print(f"Screening {len(tickers)} tickers for RSI historic percentile ({mode_msg})...")
        print(f"Interval: {interval}, Lookback: {lookback}, RSI period: {rsi_period}")

    # Build a ticker→company_name map (best effort)
    name_map: dict[str, str] = {}
    try:
        _url = (
            "https://api.nasdaq.com/api/screener/stocks?tableonly=true&limit=10000&exchange=NASDAQ"
        )
        # Fallback: just use ticker as name
    except Exception:
        pass

    results: list[RsiPercentileResult] = []

    if batch_size and batch_size > 0:
        total = len(tickers)
        for batch_start in range(0, total, batch_size):
            batch_end = min(batch_start + batch_size, total)
            batch_tickers = tickers[batch_start:batch_end]
            batch_num = (batch_start // batch_size) + 1
            total_batches = (total + batch_size - 1) // batch_size

            if verbose:
                print(
                    f"Batch {batch_num}/{total_batches}: Downloading "
                    f"{len(batch_tickers)} tickers "
                    f"({batch_start + 1}-{batch_end} of {total})..."
                )

            try:
                batch_data = fetch_ohlc_batch(
                    batch_tickers,
                    interval=interval,
                    lookback=lookback,
                    threads=True,
                    progress=False,
                )
            except Exception:
                # Fall back to sequential for this batch
                for ticker in batch_tickers:
                    try:
                        df = fetch_ohlc(ticker, interval=interval, lookback=lookback)
                        r = _process_ticker_df(
                            ticker,
                            df,
                            interval,
                            rsi_period,
                            company_name=name_map.get(ticker),
                        )
                        if r is not None:
                            results.append(r)
                    except Exception:
                        continue
                continue

            batch_matches = 0
            for ticker in batch_tickers:
                if ticker not in batch_data:
                    continue
                r = _process_ticker_df(
                    ticker,
                    batch_data[ticker],
                    interval,
                    rsi_period,
                    company_name=name_map.get(ticker),
                )
                if r is not None:
                    results.append(r)
                    batch_matches += 1

            if verbose:
                print(
                    f"  Batch {batch_num} complete: {len(batch_data)} downloaded, "
                    f"{batch_matches} computed, {len(results)} total"
                )
    else:
        # Sequential mode
        for i, ticker in enumerate(tickers, 1):
            if verbose and i % 50 == 0:
                print(f"Progress: {i}/{len(tickers)} tickers, {len(results)} results...")
            try:
                df = fetch_ohlc(ticker, interval=interval, lookback=lookback)
                r = _process_ticker_df(
                    ticker,
                    df,
                    interval,
                    rsi_period,
                    company_name=name_map.get(ticker),
                )
                if r is not None:
                    results.append(r)
            except Exception:
                continue

    # Apply filters
    filtered: list[RsiPercentileResult] = []
    for r in results:
        if min_price is not None and r.close_price < min_price:
            continue
        if max_price is not None and r.close_price > max_price:
            continue
        if min_volume is not None and r.avg_volume < min_volume:
            continue
        if max_percentile is not None and r.rsi_percentile > max_percentile:
            continue
        if min_percentile is not None and r.rsi_percentile < min_percentile:
            continue
        if signal_filter == "oversold" and r.rsi_percentile > 30:
            continue
        if signal_filter == "overbought" and r.rsi_percentile < 70:
            continue
        filtered.append(r)

    if verbose:
        print(f"Screening complete: {len(filtered)} results after filtering")

    return sorted(filtered, key=lambda x: x.rsi_percentile)


def save_results_to_csv(
    results: list[RsiPercentileResult],
    output_path: str,
) -> None:
    """Save RSI percentile results to a CSV file.

    Args:
        results: List of RsiPercentileResult objects.
        output_path: Path for the output CSV file.
    """
    import os

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    rows = []
    for r in results:
        rows.append(
            {
                "Ticker": r.ticker,
                "Company": r.company_name,
                "Close": r.close_price,
                "RSI": r.rsi,
                "RSI_Percentile": r.rsi_percentile,
                "RSI_Min": r.rsi_min,
                "RSI_Max": r.rsi_max,
                "RSI_Mean": r.rsi_mean,
                "RSI_Std": r.rsi_std,
                "Signal": r.signal,
                "Interval": r.interval,
                "Lookback_Bars": r.lookback_bars,
                "Avg_Volume": r.avg_volume,
            }
        )

    pd.DataFrame(rows).to_csv(output_path, index=False)


__all__ = ["screen_rsi_percentile", "RsiPercentileResult", "save_results_to_csv"]
