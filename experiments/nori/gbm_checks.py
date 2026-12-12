"""Is GBM's IC skill, or reversal in disguise?

1. PERMUTATION NULL. GBM was never given one on this frame, and on the ETF
   frame its shuffled null came out at -0.028, nowhere near zero, so a zero
   reference would flatter it.
2. SUB-PERIOD. The check that killed the two previous candidates.
3. AGREEMENT WITH THE FREE RULE. If GBM's predictions rank the same way as
   -trailing_return, it has rediscovered reversal and added nothing.
4. ABLATIONS. Drop the explicit return lags, then also drop the other
   columns that carry recent-return information, since GBM can route around
   a partial removal.
"""

import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

HORIZON, TEST_FROM, MIN_NAMES, SEED = 15, pd.Timestamp("2007-01-01"), 8, 0
N_PERM = 100
RET_LAGS = ["ret_1d", "ret_5d", "ret_10d", "ret_20d"]
ALSO_RECENT = ["dist_sma20", "macd_hist", "rel_ret_20d"]

frame = pd.read_parquet(sys.argv[1]).sort_index()
helper = ("target", "naive_momentum", "ticker", "bar")
feat_cols = [c for c in frame.columns if c not in helper]

dates = np.array(sorted(frame.index.unique()))
test_pool = dates[dates >= TEST_FROM]
embargo_cut = test_pool[0] - pd.Timedelta(days=HORIZON * 2)
train = frame[frame.index <= embargo_cut]
test = frame[frame.index.isin(set(test_pool))]
counts = test.groupby(level=0).size()
test = test[test.index.isin(counts[counts >= MIN_NAMES].index)]

y_te = test["target"].to_numpy(float)
te_dates = test.index.to_numpy()
uniq = np.unique(te_dates)
reversal = -test["naive_momentum"].to_numpy(float)


def gbm() -> HistGradientBoostingRegressor:
    """Return the gradient-boosting regressor used for every fit."""
    return HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=SEED)


def per_date_ic(pred: np.ndarray, truth: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Spearman IC of ``pred`` against ``truth`` per test date; returns (ICs, dates)."""
    ics, keys = [], []
    for d in uniq:
        m = te_dates == d
        if m.sum() < 4 or np.std(pred[m]) == 0:
            continue
        v = pd.Series(pred[m]).corr(pd.Series(truth[m]), method="spearman")
        if np.isfinite(v):
            ics.append(v)
            keys.append(d)
    return np.asarray(ics), np.asarray(keys)


def tstat(a: np.ndarray) -> float:
    """t-statistic of the mean of ``a``."""
    return a.mean() / (a.std(ddof=1) / np.sqrt(len(a))) if len(a) > 1 else np.nan


def fit_on(cols: list[str], y_override: np.ndarray | None = None) -> np.ndarray:
    """Fit the GBM on ``cols`` of the train set and predict the test set."""
    X = train[cols].to_numpy(float)
    y = train["target"].to_numpy(float) if y_override is None else y_override
    return gbm().fit(X, y).predict(test[cols].to_numpy(float))


print(
    f"train {len(train):,}  test {len(test):,} over {len(uniq)} dates, "
    f"median {int(test.groupby(level=0).size().median())} names/date"
)

base = fit_on(feat_cols)
base_ics, base_keys = per_date_ic(base, y_te)
rev_ics, _ = per_date_ic(reversal, y_te)
print(f"\ngbm        IC {base_ics.mean():+.4f}  t {tstat(base_ics):+.2f}")
print(f"reversal   IC {rev_ics.mean():+.4f}  t {tstat(rev_ics):+.2f}")

# --- 1. permutation null ---------------------------------------------------
print(f"\n1. PERMUTATION NULL ({N_PERM} draws, target shuffled within date)")
tr_dates = train.index.to_numpy()
prng = np.random.default_rng(99)
null = []
for _ in range(N_PERM):
    y_shuf = train["target"].to_numpy(float).copy()
    for d in np.unique(tr_dates):
        m = tr_dates == d
        y_shuf[m] = prng.permutation(y_shuf[m])
    p = fit_on(feat_cols, y_override=y_shuf)
    null.append(per_date_ic(p, y_te)[0].mean())
null = np.asarray(null)
p_emp = float(np.mean(null >= base_ics.mean()))
print(f"   null mean {null.mean():+.4f}  sd {null.std():.4f}  max {null.max():+.4f}")
print(
    f"   observed {base_ics.mean():+.4f} -> excess "
    f"{(base_ics.mean() - null.mean()) / null.std():+.2f} null sd"
)
print(f"   empirical p {p_emp:.3f}  ({int(p_emp * N_PERM)}/{N_PERM} draws >= observed)")

# --- 2. sub-period ---------------------------------------------------------
print("\n2. SUB-PERIOD IC")
years = pd.DatetimeIndex(base_keys).year
rev_by_key = dict(zip(base_keys, rev_ics[: len(base_keys)], strict=False))
print(f"   {'period':<12} {'n':>4} {'gbm IC':>9} {'t':>7} {'reversal IC':>12}")
for lo in range(2007, 2027, 4):
    sel = (years >= lo) & (years < lo + 4)
    if sel.sum() < 5:
        continue
    g = base_ics[sel]
    r = np.array([rev_by_key[k] for k in base_keys[sel]])
    print(
        f"   {lo}-{min(lo + 3, 2026)}  {sel.sum():>4} {g.mean():>+9.4f} "
        f"{tstat(g):>+7.2f} {r.mean():>+12.4f}"
    )
print(f"   dates with gbm IC > 0: {np.mean(base_ics > 0):.1%}")

# --- 3. agreement with the free rule --------------------------------------
print("\n3. AGREEMENT WITH -trailing_return")
agree = []
for d in uniq:
    m = te_dates == d
    if m.sum() < 4:
        continue
    v = pd.Series(base[m]).corr(pd.Series(reversal[m]), method="spearman")
    if np.isfinite(v):
        agree.append(v)
agree = np.asarray(agree)
print(
    f"   per-date rank correlation of gbm vs reversal: mean {agree.mean():+.4f}  "
    f"median {np.median(agree):+.4f}"
)
print(f"   pooled Spearman: {pd.Series(base).corr(pd.Series(reversal), method='spearman'):+.4f}")

# --- 4. ablations ----------------------------------------------------------
print("\n4. ABLATIONS")
for label, drop in (
    ("drop 4 return lags", RET_LAGS),
    ("drop lags + other recent-return cols", RET_LAGS + ALSO_RECENT),
):
    cols = [c for c in feat_cols if c not in drop]
    ics, _ = per_date_ic(fit_on(cols), y_te)
    print(f"   {label:<38} {len(cols)} feats  IC {ics.mean():+.4f}  t {tstat(ics):+.2f}")
