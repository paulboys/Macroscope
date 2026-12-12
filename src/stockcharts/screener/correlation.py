"""Correlation matrix for a watchlist of crypto-adjacent equities and coins.

Downloads a year of adjusted daily closes and prints the pairwise
correlation of daily returns.  Run as a script; nothing here is imported.
"""

import yfinance as yf

tickers = ["CRCL", "HOOD", "COIN", "CORZ", "BTC-USD", "ETH-USD", "XRP-USD", "SMH", "CAT"]

# Download ~1 year of daily prices (adjusted for splits/dividends)
data = yf.download(tickers, period="1y", auto_adjust=True, progress=False)
close = data["Close"]

# Show how much history each ticker actually has (CRCL is a recent IPO)
print("=== Data coverage ===")
for t in tickers:
    s = close[t].dropna()
    print(f"{t}: {len(s)} days, {s.index.min().date()} -> {s.index.max().date()}")

# Daily returns
returns = close.pct_change()

# Pearson correlation matrix on daily returns (pairwise: uses each pair's overlap)
corr = returns.corr().reindex(index=tickers, columns=tickers)

print("\n=== Correlation matrix (daily returns) ===")
print(corr.round(3).to_string())

# Common window where all four have data + sorted pairwise list
common = returns[tickers].dropna()
if len(common):
    print(
        f"\nCommon 4-way window: {len(common)} days, "
        f"{common.index.min().date()} -> {common.index.max().date()}"
    )

print("\n=== Pairwise (high to low) ===")
pairs = [(tickers[i], tickers[j], corr.iloc[i, j]) for i in range(4) for j in range(i + 1, 4)]
for a, b, v in sorted(pairs, key=lambda x: -x[2]):
    print(f"{a}-{b}: {v:.3f}")
