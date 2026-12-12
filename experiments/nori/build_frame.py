"""Build a leak-safe feature frame from Macroscope indicators (stockcharts env).

Target: next-day close-to-close return. Every feature is computed from data up
to and including bar t, then shifted by one bar, so the row predicting r_t sees
only information available at the close of t-1.

Writes a Parquet file for the nori env to read; nothing here imports Nori.
"""

from __future__ import annotations

import sys

import pandas as pd

from stockcharts.charts.heiken_ashi import heiken_ashi
from stockcharts.data.fetch import fetch_ohlc
from stockcharts.indicators.rsi import compute_rsi
from stockcharts.indicators.stochastic import compute_stochastic

TICKER = sys.argv[1] if len(sys.argv) > 1 else "SPY"
OUT = sys.argv[2] if len(sys.argv) > 2 else "frame.parquet"


def ha_run_length(ha: pd.DataFrame) -> pd.Series:
    """Signed consecutive same-colour run length, causal at each bar.

    compute_ha_run_stats returns the latest bar only, so calling it per row
    would need expanding slices (O(n^2)). This is the same quantity computed
    forward: positive while green, negative while red.
    """
    green = (ha["HA_Close"] >= ha["HA_Open"]).astype(int)
    blocks = (green != green.shift()).cumsum()
    run = green.groupby(blocks).cumcount() + 1
    return run.where(green == 1, -run)


df = fetch_ohlc(TICKER, interval="1d", lookback="5y")
print(f"{TICKER}: {len(df)} bars, {df.index[0].date()} to {df.index[-1].date()}")

close, high, low, volume = df["Close"], df["High"], df["Low"], df["Volume"]
ret = close.pct_change()

f = pd.DataFrame(index=df.index)

# Lagged returns: the autoregressive core.
for lag in range(1, 6):
    f[f"ret_lag{lag}"] = ret.shift(lag - 1)

# Realised volatility at two scales.
f["vol_21"] = ret.rolling(21).std()
f["vol_63"] = ret.rolling(63).std()

# Momentum oscillators, from the repo's own implementations.
f["rsi_14"] = compute_rsi(close, period=14)
stoch = compute_stochastic(high, low, close)
f["stoch_k"] = stoch.iloc[:, 0]
f["stoch_d"] = stoch.iloc[:, 1]

# Trend position, as ratios so they are scale-free.
sma20 = close.rolling(20).mean()
sma50 = close.rolling(50).mean()
f["close_over_sma20"] = close / sma20 - 1.0
f["close_over_sma50"] = close / sma50 - 1.0
f["sma20_over_sma50"] = sma20 / sma50 - 1.0

# Participation and range.
f["volume_ratio"] = volume / volume.rolling(20).mean()
f["range_pct"] = ((high - low) / close).rolling(20).mean()

# Heiken Ashi run length - causal, unlike run_percentile which ranks against
# the whole series, and unlike anything built on find_swing_points, which is
# centred and therefore looks forward by `window` bars.
f["ha_run"] = ha_run_length(heiken_ashi(df))

# THE LEAK GUARD: every feature shifts one bar before meeting the target.
f = f.shift(1)
f["target"] = ret

# Naive baselines, carried alongside so they share the exact same rows.
f["naive_last"] = ret.shift(1)
f["naive_seasonal"] = ret.shift(5)

out = f.dropna()
print(f"features {out.shape[1] - 3}, usable rows {len(out)}")
print(f"target mean {out['target'].mean():+.6f}  std {out['target'].std():.6f}")

# A leak check that would fail loudly if a feature saw its own target: no
# feature may correlate with the target the way the target correlates to itself.
feat_cols = [c for c in out.columns if c not in ("target", "naive_last", "naive_seasonal")]
corr = out[feat_cols].corrwith(out["target"]).abs().sort_values(ascending=False)
print("\ntop |corr| with target (all should be small; ~1.0 means a leak):")
print(corr.head(5).to_string())

out.to_parquet(OUT)
print(f"\nwrote {OUT}")
