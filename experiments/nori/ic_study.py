"""Is the ceiling zero, or is Nori the problem?

Three things at once:

1. MODEL BASELINES. Ridge and gradient boosting on the identical frame. Until
   now Nori was compared only to zero and two naive rules, so a null result
   could not distinguish "nothing is forecastable here" from "Nori is bad at
   this".

2. TRANSFORMS. Variant B demeans the target across the cross-section at each
   date, which strips out the market factor -- the part that is genuinely
   unforecastable -- and rank-normalises each feature within its date, so a
   feature means "high relative to peers today" rather than "high in absolute
   units". Both use only same-date information, so neither looks ahead.

3. THE RIGHT METRIC. Information Coefficient: Spearman across tickers within
   each date, then a t-stat over dates. MAE on returns is noise-dominated, and
   "zero" cannot rank anything, so under IC it is not even a competitor.

Context is capped the same way Nori's was, and also run uncapped, to show
whether the cap is costing anything.
"""

import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HORIZON, TEST_BARS, CONTEXT_CAP, SEED = 15, 252, 2500, 0
rng = np.random.default_rng(SEED)

frame = pd.read_parquet(sys.argv[1])
helper = ("target", "naive_momentum", "ticker", "bar")
feat_cols = [c for c in frame.columns if c not in helper]

last_bar = frame.groupby("ticker")["bar"].max().min()
test_start = last_bar - TEST_BARS
context_end = test_start - HORIZON

is_ctx = frame["bar"] <= context_end
is_test = (frame["bar"] > test_start) & ((frame["bar"] - test_start - 1) % HORIZON == 0)


def transform(df: pd.DataFrame) -> pd.DataFrame:
    """Variant B: cross-sectionally demeaned target, date-ranked features."""
    out = df.copy()
    # Rank within date, mapped to centred uniform. Only same-date rows are used.
    for c in feat_cols:
        r = out.groupby(level=0)[c].rank(pct=True)
        out[c] = r - 0.5
    out["target"] = out["target"] - out.groupby(level=0)["target"].transform("mean")
    out["naive_momentum"] = out["naive_momentum"] - out.groupby(level=0)[
        "naive_momentum"
    ].transform("mean")
    return out


def ic_stats(dates: np.ndarray, pred: np.ndarray, truth: np.ndarray) -> dict:
    """Spearman within each date, then a t-stat across dates."""
    ics = []
    for d in np.unique(dates):
        m = dates == d
        if m.sum() < 4 or np.std(pred[m]) == 0:
            continue
        ics.append(pd.Series(pred[m]).corr(pd.Series(truth[m]), method="spearman"))
    ics = np.asarray([i for i in ics if np.isfinite(i)])
    n = len(ics)
    if n < 2:
        return {"IC": np.nan, "IC_t": np.nan, "n_dates": n, "LS": np.nan}
    t = float(ics.mean() / (ics.std(ddof=1) / np.sqrt(n)))

    # Long top 3, short bottom 3, by predicted rank; report realised spread.
    spreads = []
    for d in np.unique(dates):
        m = dates == d
        if m.sum() < 6:
            continue
        order = np.argsort(pred[m])
        lo = truth[m][order[:3]].mean()
        hi = truth[m][order[-3:]].mean()
        spreads.append(hi - lo)
    return {
        "IC": float(ics.mean()),
        "IC_t": t,
        "n_dates": n,
        "LS": float(np.mean(spreads)) if spreads else np.nan,
    }


def evaluate(name: str, pred: np.ndarray, test: pd.DataFrame) -> dict:
    """Score ``pred`` against the test targets: MAE, WAPE and per-date IC stats."""
    y = test["target"].to_numpy()
    err = pred - y
    return {
        "model": name,
        "MAE": float(np.mean(np.abs(err))),
        "WAPE": float(np.sum(np.abs(err)) / np.sum(np.abs(y))),
        **ic_stats(test.index.to_numpy(), pred, y),
    }


def run_variant(label: str, df: pd.DataFrame) -> pd.DataFrame:
    """Run the models on one variant of the frame and return the results table."""
    ctx_pool, test = df[is_ctx.values], df[is_test.values]

    per = CONTEXT_CAP // ctx_pool["ticker"].nunique()
    capped = ctx_pool.groupby("ticker", group_keys=False).apply(
        lambda g: g.iloc[rng.choice(len(g), size=min(per, len(g)), replace=False)]
    )

    print(f"\n### {label}")
    print(
        f"context full {len(ctx_pool)}, capped {len(capped)}, test {len(test)} "
        f"over {test.index.nunique()} dates"
    )
    print(f"target std {test['target'].std():.4f}")

    rows = [
        evaluate("zero", np.zeros(len(test)), test),
        evaluate("naive-momentum", test["naive_momentum"].to_numpy(), test),
        evaluate("naive-reversal", -test["naive_momentum"].to_numpy(), test),
    ]

    X_test = test[feat_cols].to_numpy(dtype=float)
    for ctx_label, ctx in (("full", ctx_pool), ("cap2.5k", capped)):
        X, y = ctx[feat_cols].to_numpy(dtype=float), ctx["target"].to_numpy(dtype=float)
        rows.append(
            evaluate(
                f"ridge[{ctx_label}]",
                make_pipeline(
                    StandardScaler(),
                    # alpha chosen inside the context only, never on test.
                    RidgeCV(alphas=np.logspace(-2, 4, 25), cv=TimeSeriesSplit(5)),
                )
                .fit(X, y)
                .predict(X_test),
                test,
            )
        )
        rows.append(
            evaluate(
                f"gbm[{ctx_label}]",
                HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=SEED)
                .fit(X, y)
                .predict(X_test),
                test,
            )
        )

    out = pd.DataFrame(rows).set_index("model")
    print(out.to_string(float_format=lambda v: f"{v:.4f}"))
    return out


raw = run_variant("A - raw target, raw features (what we ran before)", frame)
xs = run_variant("B - cross-sectionally demeaned target, date-ranked features", transform(frame))

print("\n" + "=" * 78)
print("IC is the mean per-date rank correlation; IC_t is its t-stat over dates.")
print("|IC_t| > 2.1 is the rough 5% bar at 17 dates. LS is the realised")
print("top3-minus-bottom3 spread in the target's own units.")

# Hand the transformed frame to the nori env so it sees identical inputs.
transform(frame).assign(ticker=frame["ticker"], bar=frame["bar"]).to_parquet(sys.argv[2])
print(f"\nwrote transformed frame -> {sys.argv[2]}")
