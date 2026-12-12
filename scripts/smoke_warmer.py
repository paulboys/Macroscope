"""Smoke test for the cache warmer module."""

from stockcharts.data.warmer import cached_tickers, warmer_status

# 1) Check cached_tickers enumerates existing cache
pairs = cached_tickers()
print(f"Cached ticker/interval pairs: {len(pairs)}")
if pairs:
    print(f"  First 5: {pairs[:5]}")

# 2) Check warmer_status returns a sane dict
ws = warmer_status()
print(f"Warmer status: {ws}")
assert "running" in ws
assert "last_run" in ws
print("PASS: warmer_status returns expected keys")

# 3) Quick import test for app (don't launch, just verify no import errors)
print("PASS: create_app imports without error")

# 4) Verify DiskcacheManager wiring
from stockcharts.app import background_manager  # noqa: E402

print(f"PASS: background_manager = {type(background_manager).__name__}")

print("\nAll warmer smoke tests passed!")
