#!/usr/bin/env python
"""Plot beta history for top 10 highest beta stocks with fresh calculations."""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from stockcharts.data.fetch import fetch_ohlc
from stockcharts.indicators.beta import compute_rolling_beta

# Top 10 highest beta stocks from screen
tickers = ["NKTR", "QMMM", "ABVX", "GRAL", "HOOD", "AAOI", "UPST", "APLD", "APP", "CRDO"]

# Fetch SPY once
print("Fetching SPY benchmark data...")
spy = fetch_ohlc("SPY", lookback="max", interval="1wk")

results = []

for ticker in tickers:
    try:
        print(f"\nProcessing {ticker}...")
        asset = fetch_ohlc(ticker, lookback="max", interval="1wk")

        # Align dates
        common_idx = asset.index.intersection(spy.index)
        asset_aligned = asset.loc[common_idx]
        spy_aligned = spy.loc[common_idx]

        if len(asset_aligned) < 70:
            print(f"  Skipping {ticker} - insufficient data ({len(asset_aligned)} weeks)")
            continue

        # Compute rolling beta
        beta = compute_rolling_beta(asset_aligned["Close"], spy_aligned["Close"], window=60)

        # Current beta and percentile
        current_beta = beta.iloc[-1]
        valid_betas = beta.dropna()

        if len(valid_betas) < 2:
            print(f"  Skipping {ticker} - insufficient beta history")
            continue

        percentile = (valid_betas <= current_beta).sum() / len(valid_betas) * 100

        results.append(
            {
                "ticker": ticker,
                "current_beta": current_beta,
                "percentile": percentile,
                "min_beta": valid_betas.min(),
                "max_beta": valid_betas.max(),
                "median_beta": valid_betas.median(),
                "weeks": len(asset_aligned),
                "beta_series": beta,
                "price_series": asset_aligned["Close"],
            }
        )

        print(
            f"  Beta: {current_beta:.2f} | Percentile: {percentile:.1f}% | Range: {valid_betas.min():.2f} to {valid_betas.max():.2f}"
        )

    except Exception as e:
        print(f"  Error processing {ticker}: {e}")

# Sort by current beta descending
results.sort(key=lambda x: x["current_beta"], reverse=True)

# Print summary
print("\n" + "=" * 80)
print("TOP 10 HIGHEST BETA STOCKS - FRESH CALCULATIONS")
print("=" * 80)
print(f"{'Ticker':<8} {'Beta':>8} {'Pctl':>8} {'Min':>8} {'Max':>8} {'Median':>8} {'Weeks':>8}")
print("-" * 80)
for r in results:
    print(
        f"{r['ticker']:<8} {r['current_beta']:>8.2f} {r['percentile']:>7.1f}% {r['min_beta']:>8.2f} {r['max_beta']:>8.2f} {r['median_beta']:>8.2f} {r['weeks']:>8}"
    )

# Create combined chart
os.makedirs("charts", exist_ok=True)

fig, axes = plt.subplots(5, 2, figsize=(16, 20))
axes = axes.flatten()

for i, r in enumerate(results[:10]):
    ax = axes[i]
    beta = r["beta_series"]

    ax.plot(beta.index, beta.values, "purple", linewidth=1)
    ax.axhline(
        r["current_beta"],
        color="red",
        linestyle="--",
        linewidth=2,
        label=f"Current: {r['current_beta']:.2f}",
    )
    ax.axhline(
        r["median_beta"],
        color="orange",
        linestyle=":",
        linewidth=1,
        label=f"Median: {r['median_beta']:.2f}",
    )
    ax.axhline(1.0, color="gray", linestyle=":", alpha=0.5)
    ax.fill_between(beta.index, beta.values, alpha=0.3, color="purple")
    ax.set_title(
        f"{r['ticker']} - Beta: {r['current_beta']:.2f} ({r['percentile']:.0f}th percentile)"
    )
    ax.set_ylabel("60-week Beta")
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(True, alpha=0.3)

plt.suptitle("Top 10 Highest Beta NASDAQ Stocks - Beta History", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig("charts/top10_beta_history.png", dpi=150, bbox_inches="tight")
print("\nSaved combined chart to charts/top10_beta_history.png")
