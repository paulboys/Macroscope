"""Sub-period IC and shuffled-target null for Nori vs GBM, from saved chunks.

Reuses nori_chunks/ (written by nori_fair.py), so Nori is NOT rerun. The test
rows are rebuilt with the same code and seed as nori_fair.py; if the rebuilt
row count does not match the saved predictions the script stops.

Usage (from experiments/nori/):  python nori_periods.py frame_names.parquet
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.ensemble import HistGradientBoostingRegressor

# Must match nori_fair.py exactly.
HORIZON, TEST_FROM, MIN_NAMES = 15, pd.Timestamp("2007-01-01"), 8
NAMES_PER_DATE, SEED = 45, 0
CHUNK_DIR, N_SHUFFLES = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("nori_chunks"), 200
PERIODS = [
    ("2007-2010", 2007, 2010),
    ("2011-2014", 2011, 2014),
    ("2015-2018", 2015, 2018),
    ("2019-2022", 2019, 2022),
    ("2023-2026", 2023, 2026),
]

frame = pd.read_parquet(sys.argv[1]).sort_index()
helper = ("target", "naive_momentum", "ticker", "bar")
feat_cols = [c for c in frame.columns if c not in helper]

# --- rebuild train / test exactly as nori_fair.py does ----------------------
dates = np.array(sorted(frame.index.unique()))
test_pool = dates[dates >= TEST_FROM]
embargo_cut = test_pool[0] - pd.Timedelta(days=HORIZON * 2)
train = frame[frame.index <= embargo_cut]
test_all = frame[frame.index.isin(set(test_pool))]
counts = test_all.groupby(level=0).size()
test_all = test_all[test_all.index.isin(counts[counts >= MIN_NAMES].index)]

rng = np.random.default_rng(SEED)  # the subsample is the first rng use
test = test_all.groupby(level=0, group_keys=False).apply(
    lambda g: g.iloc[np.sort(rng.choice(len(g), size=min(NAMES_PER_DATE, len(g)), replace=False))]
)

files = sorted(CHUNK_DIR.glob("chunk_*.npy"))
nori = np.concatenate([np.load(f).ravel() for f in files])
if len(nori) != len(test):
    sys.exit(
        f"MISMATCH: {len(nori)} saved predictions vs {len(test)} rebuilt test "
        f"rows. Chunks are from a different run/config; do not trust them."
    )
print(f"test {len(test):,} rows, {test.index.nunique()} dates, {len(files)} chunks loaded")

y = test["target"].to_numpy(float)
te_dates = test.index.to_numpy()

gbm = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=SEED)
gbm.fit(train[feat_cols].to_numpy(float), train["target"].to_numpy(float))
preds = {"nori-6m": nori, "gbm": gbm.predict(test[feat_cols].to_numpy(float))}

# --- per-date rank vectors (Spearman = Pearson on ranks) ---------------------
groups = []
for d in np.unique(te_dates):
    idx = np.flatnonzero(te_dates == d)
    if len(idx) >= 4:
        groups.append((pd.Timestamp(d), idx))

ry = {d: rankdata(y[i]) for d, i in groups}
rp = {m: {d: rankdata(p[i]) for d, i in groups} for m, p in preds.items()}


def corr(a: np.ndarray, b: np.ndarray) -> float:
    """Pearson correlation of two arrays."""
    a, b = a - a.mean(), b - b.mean()
    den = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / den) if den > 0 else np.nan


def per_date_ic(model: str, shuffle_rng: np.random.Generator | None = None) -> pd.Series:
    """Per-date IC for ``model``; optionally against shuffled targets as a null."""
    out = {}
    for d, _ in groups:
        r = ry[d] if shuffle_rng is None else shuffle_rng.permutation(ry[d])
        out[d] = corr(rp[model][d], r)
    return pd.Series(out).dropna()


def summarize(s: pd.Series) -> tuple[float, float, float]:
    """Return (mean IC, t-statistic, share of dates with positive IC)."""
    return s.mean(), s.mean() / (s.std(ddof=1) / np.sqrt(len(s))), float((s > 0).mean())


ics = {m: per_date_ic(m) for m in preds}

print("\nFULL PERIOD")
print(f"  {'model':>8}  {'IC':>8}  {'t':>6}  {'dates>0':>8}")
for m, s in ics.items():
    mean, t, pos = summarize(s)
    print(f"  {m:>8}  {mean:+8.4f}  {t:+6.2f}  {pos:8.1%}")

print("\nSUB-PERIOD IC")
print(f"  {'period':<10} {'dates':>5}  " + "  ".join(f"{m + ' IC':>12} {'t':>6}" for m in ics))
for label, y0, y1 in PERIODS:
    cells, n = [], 0
    for s in ics.values():
        sub = s[(s.index.year >= y0) & (s.index.year <= y1)]
        n = len(sub)
        if n < 3:
            cells.append(f"{'n/a':>12} {'':>6}")
            continue
        mean, t, _ = summarize(sub)
        cells.append(f"{mean:+12.4f} {t:+6.2f}")
    print(f"  {label:<10} {n:5d}  " + "  ".join(cells))

print(f"\nSHUFFLED-TARGET NULL ({N_SHUFFLES} draws, target shuffled within date)")
null_rng = np.random.default_rng(1)
for m in ics:
    null = np.array([per_date_ic(m, null_rng).mean() for _ in range(N_SHUFFLES)])
    obs = ics[m].mean()
    p = (np.sum(null >= obs) + 1) / (N_SHUFFLES + 1)
    print(
        f"  {m:>8}: null mean {null.mean():+.4f}  sd {null.std(ddof=1):.4f}  "
        f"max {null.max():+.4f} | observed {obs:+.4f} = "
        f"{(obs - null.mean()) / null.std(ddof=1):+.1f} null sd, p <= {p:.3f}"
    )

print("\nNote: adjacent dates have overlapping 15-day windows, so the t-stats overstate precision.")
