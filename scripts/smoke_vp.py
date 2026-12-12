"""Smoke test for volume profile axis wiring."""

from stockcharts.charts.interactive import build_interactive_figure
from stockcharts.data.fetch import fetch_ohlc

# Fetch AAPL (should hit cache, no network call)
print("Fetching AAPL ...")
df = fetch_ohlc("AAPL", lookback="1y")
print(f"  rows={len(df)}, cols={list(df.columns[:5])}")

# Build chart with volume profile
print("Building chart with lookback=1y ...")
fig = build_interactive_figure(
    ticker="AAPL",
    ha_data=df,
    raw_data=df,
    show_volume_profile=True,
    lookback="1y",
)

# Check axis layout
layout = fig.layout
xaxis3 = getattr(layout, "xaxis3", None)
print(f"  xaxis3 exists: {xaxis3 is not None}")
if xaxis3:
    print(f"  xaxis3.overlaying = {xaxis3.overlaying}")
    print(f"  xaxis3.anchor     = {xaxis3.anchor}")
    print(f"  xaxis3.range      = {xaxis3.range}")
    print(f"  xaxis3.showgrid   = {xaxis3.showgrid}")

# Check VP traces
vp_traces = [t for t in fig.data if getattr(t, "xaxis", None) == "x3"]
print(f"  VP traces on x3: {len(vp_traces)}")
if vp_traces:
    print(f"  First VP type: {type(vp_traces[0]).__name__}")
    print(f"  yaxis of VP:   {vp_traces[0].yaxis}")
    colors = [str(getattr(t.marker, "color", "")).lower() for t in vp_traces]
    poc = [c for c in colors if "gold" in c or "yellow" in c]
    print(f"  POC traces:    {len(poc)}")

print("Volume profile smoke test OK")
