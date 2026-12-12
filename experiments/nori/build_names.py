"""Several hundred single names, 15+ years, same features and horizon.

Universe rule, stated so there is no discretion in it: take NASDAQ-listed
common stocks in the order the official listing returns them, keep every one
with at least MIN_YEARS of history, stop at MAX_KEEP names.

SURVIVORSHIP BIAS IS PRESENT AND UNFIXABLE HERE. The listing is today's, so
every name in it survived to today; companies that delisted, merged or went
bankrupt are absent. Without a point-in-time constituent list there is no way
around it. Cross-sectional demeaning removes part of the effect -- the shared
upward drift of survivors -- but not all of it, and any positive result has to
be read with that in mind.

Rows are kept on a SHARED date grid -- every HORIZON-th trading day of the
benchmark's calendar -- so targets are non-overlapping AND every name is
sampled on the same dates. Subsampling each ticker independently with
iloc[::HORIZON] does not do this: names whose history starts on different
days land on different grids, and the cross-section collapses to a handful
of names per date.
"""

import sys

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))

import numpy as np
import pandas as pd
from build_frame_long import HORIZON, features_for

from stockcharts.data.fetch import fetch_ohlc, fetch_ohlc_batch
from stockcharts.screener.nasdaq import get_nasdaq_tickers

MIN_YEARS = 15
MIN_BARS = MIN_YEARS * 252
MAX_KEEP = 300
SCAN_LIMIT = 1100
CHUNK = 100
OUT = sys.argv[1]

bench = fetch_ohlc("SPY", interval="1d", lookback="max", auto_adjust=True)
vix = fetch_ohlc("^VIX", interval="1d", lookback="max", auto_adjust=True)["Close"]
# The shared grid: every HORIZON-th trading day the benchmark saw.
GRID = set(bench.index[::HORIZON])
print(f"benchmark SPY {len(bench)} bars from {bench.index[0].date()}", flush=True)
print(f"shared date grid: {len(GRID)} dates", flush=True)

candidates = get_nasdaq_tickers(asset_type="equity")[:SCAN_LIMIT]
print(f"scanning {len(candidates)} candidates for >={MIN_YEARS}y history", flush=True)

kept, frames = [], []
for start in range(0, len(candidates), CHUNK):
    if len(kept) >= MAX_KEEP:
        break
    chunk = candidates[start : start + CHUNK]
    try:
        data = fetch_ohlc_batch(chunk, interval="1d", lookback="max", auto_adjust=True)
    except Exception as exc:
        print(f"  chunk {start}: batch failed ({exc})", flush=True)
        continue

    added = 0
    for ticker, df in data.items():
        if len(kept) >= MAX_KEEP or df is None or len(df) < MIN_BARS:
            continue
        try:
            f = features_for(df, bench, vix)
        except Exception:
            continue
        f = f.dropna()
        f = f[f.index.isin(GRID)]  # shared, non-overlapping grid
        if len(f) < 200:
            continue
        f["ticker"] = ticker
        # Downcast: 300 names must fit in well under a gigabyte.
        for c in f.columns:
            if f[c].dtype == np.float64:
                f[c] = f[c].astype(np.float32)
        frames.append(f)
        kept.append(ticker)
        added += 1
    print(f"  scanned {start + len(chunk):>5}  kept {len(kept):>4} (+{added})", flush=True)

out = pd.concat(frames).sort_index()
out["bar"] = 0  # unused downstream; dates carry the ordering now
print(f"\nnames {len(kept)}, rows {len(out):,}")
print(f"dates {out.index.nunique()}, {out.index.min().date()} to {out.index.max().date()}")
print(f"median names per date {int(out.groupby(level=0).size().median())}")
print(f"memory {out.memory_usage(deep=True).sum() / 1024**2:.0f} MB")
out.to_parquet(OUT)
print(f"wrote {OUT}")
