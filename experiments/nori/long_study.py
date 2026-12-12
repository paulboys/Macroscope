"""26 years, date-indexed, with the permutation null as the primary test.

Changes from the 5-year version, all forced by the longer sample:

- Test origins are chosen by DATE, not bar position. SPY starts in 1993 and
  the sector SPDRs in 1999, so bar positions no longer align across tickers.
- A date needs MIN_NAMES present to contribute an IC, so the ragged early
  period cannot produce a one-name "cross-section".
- The null is measured, not assumed. Everything is scored against targets
  shuffled within date, because collinear ranked features give a no-skill
  floor well above zero.
"""

import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

HORIZON = 15
TEST_FROM = pd.Timestamp("2007-01-01")
MIN_NAMES = 8
N_PERM = 100
# Stride over test dates. 1 when the frame is already on a non-overlapping
# grid (the single-name frame is); HORIZON when it holds every bar.
STRIDE = int(sys.argv[2]) if len(sys.argv) > 2 else HORIZON
ALPHAS = np.logspace(-2, 4, 25)
SEED = 0

frame = pd.read_parquet(sys.argv[1]).sort_index()
helper = ("target", "naive_momentum", "ticker", "bar")
feat_cols = [c for c in frame.columns if c not in helper]

# --- non-overlapping test dates, by date ----------------------------------
all_dates = np.array(sorted(frame.index.unique()))
test_pool = all_dates[all_dates >= TEST_FROM]
test_dates = test_pool[::STRIDE]  # disjoint 15-day windows
embargo_cut = test_pool[0] - pd.Timedelta(days=HORIZON * 2)  # calendar-side gap

train = frame[frame.index <= embargo_cut]
test = frame[frame.index.isin(test_dates)]

# Drop dates without a usable cross-section.
counts = test.groupby(level=0).size()
test = test[test.index.isin(counts[counts >= MIN_NAMES].index)]

print(f"train rows {len(train):,}  ({train.index.min().date()} to {train.index.max().date()})")
print(
    f"test  rows {len(test):,}  over {test.index.nunique()} dates "
    f"({test.index.min().date()} to {test.index.max().date()})"
)
print(f"names per test date: median {int(test.groupby(level=0).size().median())}")


def transform(df: pd.DataFrame) -> pd.DataFrame:
    """Cross-sectionally demean the target, rank features within date."""
    out = df.copy()
    for c in feat_cols:
        out[c] = out.groupby(level=0)[c].rank(pct=True) - 0.5
    for c in ("target", "naive_momentum"):
        out[c] = out[c] - out.groupby(level=0)[c].transform("mean")
    return out


def ic_series(pred: np.ndarray, truth: np.ndarray, dates: np.ndarray) -> np.ndarray:
    """Per-date Spearman IC of ``pred`` against ``truth``."""
    ics = []
    for d in np.unique(dates):
        m = dates == d
        if m.sum() < 4 or np.std(pred[m]) == 0:
            continue
        v = pd.Series(pred[m]).corr(pd.Series(truth[m]), method="spearman")
        if np.isfinite(v):
            ics.append(v)
    return np.asarray(ics)


def summarise(ics: np.ndarray) -> tuple[float, float, int]:
    """Return (mean IC, t-statistic, number of dates)."""
    n = len(ics)
    if n < 2:
        return np.nan, np.nan, n
    return ics.mean(), ics.mean() / (ics.std(ddof=1) / np.sqrt(n)), n


def ridge() -> Pipeline:
    """Return the scaled RidgeCV pipeline used for every fit."""
    return make_pipeline(StandardScaler(), RidgeCV(alphas=ALPHAS, cv=TimeSeriesSplit(5)))


def gbm() -> HistGradientBoostingRegressor:
    """Return the gradient-boosting regressor used for every fit."""
    return HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=SEED)


for label, df in (("A - raw", frame), ("B - demeaned + ranked", transform(frame))):
    tr, te = df.loc[train.index.unique()], df.loc[test.index.unique()]
    tr = tr[tr.index <= embargo_cut]
    te = te[te.index.isin(test.index.unique())]

    X_tr = tr[feat_cols].to_numpy(dtype=float)
    y_tr = tr["target"].to_numpy(dtype=float)
    X_te = te[feat_cols].to_numpy(dtype=float)
    y_te = te["target"].to_numpy(dtype=float)
    dates = te.index.to_numpy()
    tr_dates = tr.index.to_numpy()

    print(f"\n{'=' * 78}\n### {label}   train {X_tr.shape}  test {X_te.shape}")

    rows = []
    for name, est in (("ridge", ridge()), ("gbm", gbm())):
        pred = est.fit(X_tr, y_tr).predict(X_te)
        m, t, n = summarise(ic_series(pred, y_te, dates))
        rows.append({"model": name, "IC": m, "IC_t": t, "n_dates": n})
    for name, pred in (
        ("naive-momentum", te["naive_momentum"].to_numpy()),
        ("naive-reversal", -te["naive_momentum"].to_numpy()),
    ):
        m, t, n = summarise(ic_series(pred, y_te, dates))
        rows.append({"model": name, "IC": m, "IC_t": t, "n_dates": n})
    print(pd.DataFrame(rows).set_index("model").to_string(float_format=lambda v: f"{v:.4f}"))

    # --- the null -----------------------------------------------------------
    prng = np.random.default_rng(99)
    null = []
    for _ in range(N_PERM):
        y_shuf = y_tr.copy()
        for d in np.unique(tr_dates):
            m = tr_dates == d
            y_shuf[m] = prng.permutation(y_shuf[m])
        p = ridge().fit(X_tr, y_shuf).predict(X_te)
        null.append(ic_series(p, y_te, dates).mean())
    null = np.asarray(null)

    obs = rows[0]["IC"]
    p_emp = float(np.mean(null >= obs))
    print(f"\nridge IC            {obs:+.4f}")
    print(
        f"shuffled null       mean {null.mean():+.4f}  sd {null.std():.4f}  max {null.max():+.4f}"
    )
    print(
        f"excess over null    {obs - null.mean():+.4f} "
        f"+/- {null.std():.4f}  ({(obs - null.mean()) / null.std():+.2f} null sd)"
    )
    print(
        f"empirical p-value   {p_emp:.3f}   ({int(p_emp * N_PERM)}/{N_PERM} "
        f"shuffled draws >= observed)"
    )
