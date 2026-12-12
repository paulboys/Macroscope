"""Quick test of all three exchange ticker fetchers."""

from io import StringIO

import pandas as pd
import requests

# ── Test 1: S&P 500 from Wikipedia ──
print("=" * 60)
print("TEST 1: S&P 500 from Wikipedia")
print("=" * 60)
url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}
try:
    resp = requests.get(url, headers=headers, timeout=15)
    print(f"  Status: {resp.status_code}")
    if resp.status_code == 200:
        tables = pd.read_html(StringIO(resp.text), match="Symbol")
        tickers = tables[0]["Symbol"].str.strip().str.replace(".", "-", regex=False).tolist()
        print(f"  ✅ S&P 500: {len(tickers)} tickers")
        print(f"  Sample: {tickers[:10]}")
    else:
        print(f"  ❌ Failed with status {resp.status_code}")
except Exception as e:
    print(f"  ❌ Error: {e}")

# ── Test 2: NASDAQ from NASDAQ API ──
print("\n" + "=" * 60)
print("TEST 2: NASDAQ from NASDAQ API")
print("=" * 60)
url = "https://api.nasdaq.com/api/screener/stocks"
params = {"limit": 10000, "exchange": "nasdaq"}
headers = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
    "Accept": "application/json",
}
try:
    resp = requests.get(url, params=params, headers=headers, timeout=30)
    print(f"  Status: {resp.status_code}")
    data = resp.json()
    rows = data.get("data", {}).get("table", {}).get("rows", [])
    total = data.get("data", {}).get("totalrecords", "?")
    print(f"  Total records reported: {total}")
    print(f"  Rows returned: {len(rows)}")
    # Filter common stocks
    tickers = []
    for row in rows:
        symbol = row.get("symbol", "").strip()
        if symbol and not any(c in symbol for c in ["^", "/", "~", "."]) and len(symbol) <= 5:
            tickers.append(symbol)
    print(f"  ✅ After filtering: {len(tickers)} tickers")
    print(f"  Sample: {tickers[:10]}")
except Exception as e:
    print(f"  ❌ Error: {e}")

# ── Test 3: NYSE from NASDAQ API ──
print("\n" + "=" * 60)
print("TEST 3: NYSE from NASDAQ API")
print("=" * 60)
params = {"limit": 10000, "exchange": "nyse"}
try:
    resp = requests.get(url, params=params, headers=headers, timeout=30)
    print(f"  Status: {resp.status_code}")
    data = resp.json()
    rows = data.get("data", {}).get("table", {}).get("rows", [])
    total = data.get("data", {}).get("totalrecords", "?")
    print(f"  Total records reported: {total}")
    print(f"  Rows returned: {len(rows)}")
    tickers = []
    for row in rows:
        symbol = row.get("symbol", "").strip()
        if symbol and not any(c in symbol for c in ["^", "/", "~", "."]) and len(symbol) <= 5:
            tickers.append(symbol)
    print(f"  ✅ After filtering: {len(tickers)} tickers")
    print(f"  Sample: {tickers[:10]}")
except Exception as e:
    print(f"  ❌ Error: {e}")

print("\n✅ All tests complete.")
