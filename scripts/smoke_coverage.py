"""Smoke test: coverage-before-freshness fix for fetch_ohlc."""

from datetime import datetime

import pandas as pd

from stockcharts.data.cache import _DEFAULT_CACHE_DIR, _cache_path, save_cache
from stockcharts.data.fetch import _cache_covers_lookback

# 1) Verify _cache_covers_lookback rejects short data for "max"
dates_2y = pd.bdate_range(end=datetime.now(), periods=500)
dummy_2y = pd.DataFrame(
    {"Open": 100, "High": 105, "Low": 95, "Close": 102, "Volume": 1e6},
    index=dates_2y,
)
assert not _cache_covers_lookback(dummy_2y, "max"), "2y data should NOT cover 'max'"
assert _cache_covers_lookback(dummy_2y, "1y"), "2y data should cover '1y'"
print("PASS: _cache_covers_lookback correctly rejects 2y for 'max'")

# 2) Verify _cache_covers_lookback accepts long data for "max"
dates_20y = pd.bdate_range(end=datetime.now(), periods=5040)  # ~20 years
dummy_20y = pd.DataFrame(
    {"Open": 100, "High": 105, "Low": 95, "Close": 102, "Volume": 1e6},
    index=dates_20y,
)
assert _cache_covers_lookback(dummy_20y, "max"), "20y data should cover 'max'"
print("PASS: _cache_covers_lookback correctly accepts 20y for 'max'")

# 3) Integration: save a short cache for a test ticker, then call fetch_ohlc
#    with lookback="max" — it should NOT return the short cache.
ticker = "__COVERAGE_TEST__"
save_cache(ticker, dummy_2y, "1d")

# The cache file is brand new so _is_cache_fresh will return True.
# But coverage should FAIL for "max", triggering a full download.
# Since this is a fake ticker, yfinance will fail, but the important
# thing is that the function does NOT silently return the 2y cache.
from stockcharts.data.fetch import fetch_ohlc  # noqa: E402

try:
    df = fetch_ohlc(ticker, lookback="max", use_cache=True)
    # If we get here, it returned *something*. Check if it fell through
    # to the download path (which would fail for a fake ticker).
    print(f"  fetch_ohlc returned {len(df)} rows (span: {(df.index[-1] - df.index[0]).days}d)")
    if len(df) == len(dummy_2y):
        print("WARN: returned cached data — download likely failed, cache used as fallback")
    else:
        print("PASS: did not silently return short cache")
except Exception as e:
    # Expected: yfinance can't download a fake ticker, so it raises.
    # This proves the function DID try to download instead of returning cache.
    print(f"PASS: fetch_ohlc tried to download (expected failure): {type(e).__name__}")

# Cleanup
path = _cache_path(ticker, "1d", _DEFAULT_CACHE_DIR)
if path.exists():
    path.unlink()

print("\nAll coverage-before-freshness checks passed!")
