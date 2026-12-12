"""Does the 26-year ridge result hold up?

1. 500 permutations, not 100, so the p-value has resolution below 0.01.
2. GBM gets its own null -- it scored higher on variant B and was untested.
3. Sub-period IC by 4-year block. A signal that lives in one era is not one.
4. Walk-forward refit, instead of training once in 2006 and extrapolating 19 years.
"""

import sys
from collections.abc import Callable

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

HORIZON, TEST_FROM, MIN_NAMES, SEED = 15, pd.Timestamp("2007-01-01"), 8, 0
N_PERM = 500
ALPHAS = np.logspace(-2, 4, 25)

frame = pd.read_parquet(sys.argv[1]).sort_index()
helper = ("target", "naive_momentum", "ticker", "bar")
feat_cols = [c for c in frame.columns if c not in helper]

all_dates = np.array(sorted(frame.index.unique()))
test_pool = all_dates[all_dates >= TEST_FROM]
test_dates = set(test_pool[::HORIZON])
embargo_cut = test_pool[0] - pd.Timedelta(days=HORIZON * 2)

train = frame[frame.index <= embargo_cut]
test = frame[frame.index.isin(test_dates)]
counts = test.groupby(level=0).size()
test = test[test.index.isin(counts[counts >= MIN_NAMES].index)]

X_tr, y_tr = train[feat_cols].to_numpy(float), train["target"].to_numpy(float)
X_te, y_te = test[feat_cols].to_numpy(float), test["target"].to_numpy(float)
tr_dates, te_dates = train.index.to_numpy(), test.index.to_numpy()


def ic_series(
    pred: np.ndarray,
    truth: np.ndarray,
    dates: np.ndarray,
    subset: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-date Spearman IC, optionally only for dates in ``subset``; returns (ICs, dates)."""
    ics, keys = [], []
    for d in np.unique(dates):
        m = dates == d
        if m.sum() < 4 or np.std(pred[m]) == 0:
            continue
        v = pd.Series(pred[m]).corr(pd.Series(truth[m]), method="spearman")
        if np.isfinite(v):
            ics.append(v)
            keys.append(d)
    ics, keys = np.asarray(ics), np.asarray(keys)
    if subset is not None:
        sel = np.isin(keys, subset)
        ics, keys = ics[sel], keys[sel]
    return ics, keys


def tstat(ics: np.ndarray) -> float:
    """t-statistic of the mean IC."""
    return ics.mean() / (ics.std(ddof=1) / np.sqrt(len(ics))) if len(ics) > 1 else np.nan


def ridge() -> Pipeline:
    """Return the scaled RidgeCV pipeline used for every fit."""
    return make_pipeline(StandardScaler(), RidgeCV(alphas=ALPHAS, cv=TimeSeriesSplit(5)))


def gbm() -> HistGradientBoostingRegressor:
    """Return the gradient-boosting regressor used for every fit."""
    return HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=SEED)


def null_for(
    factory: Callable[[], Pipeline | HistGradientBoostingRegressor], n_perm: int
) -> np.ndarray:
    """Mean IC of ``n_perm`` fits trained on within-date shuffled targets."""
    prng = np.random.default_rng(99)
    out = []
    for _ in range(n_perm):
        y_shuf = y_tr.copy()
        for d in np.unique(tr_dates):
            m = tr_dates == d
            y_shuf[m] = prng.permutation(y_shuf[m])
        p = factory().fit(X_tr, y_shuf).predict(X_te)
        out.append(ic_series(p, y_te, te_dates)[0].mean())
    return np.asarray(out)


print(f"train {X_tr.shape}, test {X_te.shape} over {len(np.unique(te_dates))} dates\n")

# --- 1 & 2 -----------------------------------------------------------------
for name, factory, n_perm in (("ridge", ridge, N_PERM), ("gbm", gbm, 100)):
    pred = factory().fit(X_tr, y_tr).predict(X_te)
    ics, keys = ic_series(pred, y_te, te_dates)
    null = null_for(factory, n_perm)
    p = float(np.mean(null >= ics.mean()))
    print(
        f"{name:>6}: IC {ics.mean():+.4f}  t {tstat(ics):+.2f}  "
        f"null {null.mean():+.4f}+/-{null.std():.4f}  "
        f"excess {(ics.mean() - null.mean()) / null.std():+.2f} sd  "
        f"p {p:.4f} ({int(p * n_perm)}/{n_perm})"
    )
    if name == "ridge":
        ridge_ics, ridge_keys = ics, keys
        ridge_model = factory().fit(X_tr, y_tr)

# --- 3. sub-period ---------------------------------------------------------
print("\nSUB-PERIOD IC (ridge, single 2006 fit)")
years = pd.DatetimeIndex(ridge_keys).year
for lo in range(2007, 2027, 4):
    sel = (years >= lo) & (years < lo + 4)
    if sel.sum() < 5:
        continue
    block = ridge_ics[sel]
    print(
        f"   {lo}-{min(lo + 3, 2026)}  {sel.sum():>3} dates  "
        f"IC {block.mean():+.4f}  t {tstat(block):+.2f}"
    )
pos = float(np.mean(ridge_ics > 0))
print(f"   dates with IC > 0: {pos:.1%} of {len(ridge_ics)}")

# --- 4. walk-forward -------------------------------------------------------
print("\nWALK-FORWARD (refit every 2 years on all data up to the fold)")
wf_pred, wf_truth, wf_dates = [], [], []
for lo in range(2007, 2027, 2):
    fold = (pd.DatetimeIndex(te_dates).year >= lo) & (pd.DatetimeIndex(te_dates).year < lo + 2)
    if fold.sum() == 0:
        continue
    cut = pd.Timestamp(f"{lo}-01-01") - pd.Timedelta(days=HORIZON * 2)
    fit_mask = frame.index <= cut
    Xf = frame[fit_mask][feat_cols].to_numpy(float)
    yf = frame[fit_mask]["target"].to_numpy(float)
    wf_pred.append(ridge().fit(Xf, yf).predict(X_te[fold]))
    wf_truth.append(y_te[fold])
    wf_dates.append(te_dates[fold])
wf_ics, _ = ic_series(np.concatenate(wf_pred), np.concatenate(wf_truth), np.concatenate(wf_dates))
print(f"   IC {wf_ics.mean():+.4f}  t {tstat(wf_ics):+.2f}  over {len(wf_ics)} dates")

# --- coefficients ----------------------------------------------------------
r = ridge_model.named_steps["ridgecv"]
print(f"\nRIDGE COEFFICIENTS (alpha {r.alpha_:.3g})")
print(
    pd.Series(r.coef_, index=feat_cols)
    .sort_values(key=abs, ascending=False)
    .head(8)
    .round(5)
    .to_string()
)
