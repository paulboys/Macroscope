#!/usr/bin/env python
"""Plot beta history for a specific ticker."""

import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from stockcharts.data.fetch import fetch_ohlc
from stockcharts.indicators.beta import compute_rolling_beta

# Get ticker from command line or default to META
ticker = sys.argv[1] if len(sys.argv) > 1 else "META"

print(f"Fetching {ticker} and SPY data...")
asset = fetch_ohlc(ticker, lookback="max", interval="1wk")
spy = fetch_ohlc("SPY", lookback="max", interval="1wk")

# Align dates
common_idx = asset.index.intersection(spy.index)
asset = asset.loc[common_idx]
spy = spy.loc[common_idx]

print(f"{ticker} data: {len(asset)} weeks from {asset.index[0].date()} to {asset.index[-1].date()}")

# Compute rolling beta
beta = compute_rolling_beta(asset["Close"], spy["Close"], window=60)

# Current beta and percentile
current_beta = beta.iloc[-1]
valid_betas = beta.dropna()
percentile = (valid_betas <= current_beta).sum() / len(valid_betas) * 100

print(f"Current beta: {current_beta:.3f}")
print(f"Beta percentile: {percentile:.1f}%")
print(f"Beta range: {valid_betas.min():.3f} to {valid_betas.max():.3f}")
print(f"Beta median: {valid_betas.median():.3f}")

# Create chart
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10), sharex=True)

# Price chart
ax1.semilogy(asset.index, asset["Close"], "b-", linewidth=1)
ax1.set_ylabel(f"{ticker} Price ($) - Log Scale")
ax1.set_title(f"{ticker} Price History")
ax1.grid(True, alpha=0.3)

# Beta chart
ax2.plot(beta.index, beta.values, "purple", linewidth=1, label="60-week Rolling Beta")
ax2.axhline(
    current_beta, color="red", linestyle="--", linewidth=2, label=f"Current: {current_beta:.2f}"
)
ax2.axhline(
    valid_betas.median(),
    color="orange",
    linestyle=":",
    linewidth=1.5,
    label=f"Median: {valid_betas.median():.2f}",
)
ax2.axhline(1.0, color="gray", linestyle=":", alpha=0.5, label="Beta = 1.0")
ax2.fill_between(beta.index, beta.values, alpha=0.3, color="purple")
ax2.set_ylabel("Rolling Beta (60-week)")
ax2.set_xlabel("Date")
ax2.set_title(f"{ticker} Beta History - Current at {percentile:.0f}th Percentile")
ax2.legend(loc="upper left")
ax2.grid(True, alpha=0.3)

plt.tight_layout()
os.makedirs("charts", exist_ok=True)
output_path = f"charts/{ticker}_beta_history.png"
plt.savefig(output_path, dpi=150, bbox_inches="tight")
print(f"Saved to {output_path}")
