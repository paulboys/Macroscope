"""Build the 15-day-horizon feature frame for SPY + the 11 sector SPDRs.

Target: forward 15-day close-to-close return, close[t+15]/close[t] - 1.

Leak geometry differs from the next-day case: with a forward target, features
at bar t may use everything through t, because the target is realised over
t+1..t+15. No shift(1) is applied, and the final 15 rows of each series are
dropped since their target is not yet observable.

Run in the stockcharts env. Writes Parquet for the nori env to read.
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from stockcharts.data.fetch import fetch_ohlc
from stockcharts.indicators.rsi import compute_rsi

HORIZON = 15
BENCH = "SPY"
VIX = "^VIX"
SECTORS = [
    "XLB",
    "XLC",
    "XLE",
    "XLF",
    "XLI",
    "XLK",
    "XLP",
    "XLRE",
    "XLU",
    "XLV",
    "XLY",
]
TICKERS = [BENCH, *SECTORS]
OUT = sys.argv[1] if len(sys.argv) > 1 else "frame15.parquet"


def ema(s: pd.Series, span: int) -> pd.Series:
    """Exponential moving average of ``s`` with the given span."""
    return s.ewm(span=span, adjust=False).mean()


def atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Average true range.

    Implemented here rather than importing the private _compute_atr from
    indicators/divergence.py.
    """
    prev_close = df["Close"].shift(1)
    tr = pd.concat(
        [
            df["High"] - df["Low"],
            (df["High"] - prev_close).abs(),
            (df["Low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.ewm(com=period - 1, min_periods=period).mean()


def zscore(s: pd.Series, window: int) -> pd.Series:
    """Rolling z-score of ``s`` over ``window`` bars."""
    mu = s.rolling(window).mean()
    sd = s.rolling(window).std()
    return (s - mu) / sd


def features_for(df: pd.DataFrame, bench: pd.DataFrame, vix: pd.Series) -> pd.DataFrame:
    """Compute the feature columns for one ticker against the benchmark and VIX."""
    close, high, low, volume = df["Close"], df["High"], df["Low"], df["Volume"]
    ret = close.pct_change()
    f = pd.DataFrame(index=df.index)

    # --- Returns: short-term reversal versus continuation -------------------
    for n in (1, 5, 10, 20):
        f[f"ret_{n}d"] = close.pct_change(n)

    # --- Trend: distance from moving averages ------------------------------
    for n in (20, 50, 200):
        f[f"dist_sma{n}"] = close / close.rolling(n).mean() - 1.0

    # --- Momentum ----------------------------------------------------------
    f["rsi_14"] = compute_rsi(close, period=14)
    macd = ema(close, 12) - ema(close, 26)
    f["macd_norm"] = macd / close
    f["macd_hist"] = (macd - ema(macd, 9)) / close
    f["ema21_over_50"] = ema(close, 21) / ema(close, 50) - 1.0
    f["ema50_over_200"] = ema(close, 50) / ema(close, 200) - 1.0
    # Intermediate-term momentum, skipping the most recent month, as the
    # literature specifies (the recent month carries the reversal effect).
    f["mom_3m_ex1m"] = close.shift(21) / close.shift(63) - 1.0
    f["mom_6m_ex1m"] = close.shift(21) / close.shift(126) - 1.0

    # --- Volatility --------------------------------------------------------
    for n in (10, 20, 60):
        f[f"vol_{n}"] = ret.rolling(n).std()
    f["vol_ratio_20_60"] = f["vol_20"] / f["vol_60"]
    f["atr14_over_close"] = atr(df, 14) / close

    # --- Volume ------------------------------------------------------------
    f["vol_over_sma20"] = volume / volume.rolling(20).mean()
    f["volume_z"] = zscore(volume, 20)
    f["dollar_volume_z"] = zscore(close * volume, 20)

    # --- Price structure ---------------------------------------------------
    f["dist_52w_high"] = close / close.rolling(252).max() - 1.0
    f["dist_52w_low"] = close / close.rolling(252).min() - 1.0
    f["range_pct"] = (high - low) / close
    span = (high - low).replace(0.0, np.nan)
    f["close_location"] = (close - low) / span

    # --- Market context ----------------------------------------------------
    bench_close = bench["Close"].reindex(close.index).ffill()
    bench_ret = bench_close.pct_change()
    f["rel_ret_20d"] = close.pct_change(20) - bench_close.pct_change(20)
    f["bench_ret_5d"] = bench_close.pct_change(5)
    f["bench_ret_20d"] = bench_close.pct_change(20)
    f["bench_vol_20"] = bench_ret.rolling(20).std()

    v = vix.reindex(close.index).ffill()
    f["vix"] = v
    f["vix_chg_5d"] = v.pct_change(5)

    # --- Target: forward 15-day return -------------------------------------
    f["target"] = close.shift(-HORIZON) / close - 1.0

    # Persistence baseline: the trailing return over the same span. This is the
    # baseline that matters for a trend hypothesis, not last-value.
    f["naive_momentum"] = close.pct_change(HORIZON)
    return f


def fetch(ticker: str) -> pd.DataFrame:
    """Adjusted prices, bypassing the cache.

    The Parquet cache keys on ticker + interval only (cache.py:32), and
    fetch_ohlc returns a fresh cache entry without consulting auto_adjust
    (fetch.py:347). An earlier unadjusted run already populated it, so
    use_cache=True here would silently return unadjusted prices.
    """
    return fetch_ohlc(ticker, interval="1d", lookback="5y", auto_adjust=True, use_cache=False)


def main() -> None:
    """Entry point: build the feature frame for every ticker."""
    bench = fetch(BENCH)
    vix = fetch(VIX)["Close"]
    print(f"{BENCH}: {len(bench)} bars, {bench.index[0].date()} to {bench.index[-1].date()}")
    print(f"{VIX}: {len(vix)} bars")

    frames = []
    for ticker in TICKERS:
        df = bench if ticker == BENCH else fetch(ticker)
        f = features_for(df, bench, vix)
        f["ticker"] = ticker
        f["bar"] = np.arange(len(f))  # position, for non-overlapping selection
        frames.append(f)
        print(f"  {ticker:>5}  {len(df):>5} bars -> {f['target'].notna().sum():>5} with target")

    all_rows = pd.concat(frames)
    feat_cols = [
        c for c in all_rows.columns if c not in ("target", "naive_momentum", "ticker", "bar")
    ]
    out = all_rows.dropna(subset=[*feat_cols, "target", "naive_momentum"])

    print(f"\nfeatures {len(feat_cols)}, pooled usable rows {len(out)}")
    print(f"per ticker: {out.groupby('ticker').size().to_dict()}")
    print(f"target mean {out['target'].mean():+.4f}  std {out['target'].std():.4f}")

    # Collinearity among the trend/momentum block: the question raised was
    # whether MACD and the EMA crosses add anything over distance-from-MA.
    block = [
        "dist_sma20",
        "dist_sma50",
        "dist_sma200",
        "macd_norm",
        "macd_hist",
        "ema21_over_50",
        "ema50_over_200",
        "mom_3m_ex1m",
        "mom_6m_ex1m",
    ]
    print("\ntrend/momentum correlation matrix:")
    print(out[block].corr().round(2).to_string())

    corr = out[feat_cols].corrwith(out["target"]).sort_values(key=abs, ascending=False)
    print("\n|corr| with 15-day forward return, strongest 10:")
    print(corr.head(10).round(3).to_string())

    out.to_parquet(OUT)
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
