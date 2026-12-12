"""Nori on both variants, scored the same way ridge and GBM were.

Same splits, same context cap, same per-date IC. Takes the raw frame and the
cross-sectionally transformed frame so the only difference is the inputs.
"""

import sys
import time

import numpy as np
import pandas as pd
import torch
from synthefy_nori import NoriRegressor

torch.set_num_threads(2)

HORIZON, TEST_BARS, CONTEXT_CAP, SEED = 15, 252, 2500, 0
MODEL = "nori-6m"


def ic_stats(dates: np.ndarray, pred: np.ndarray, truth: np.ndarray) -> dict[str, float]:
    """Per-date IC mean, t-statistic and top-minus-bottom spread."""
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
    spreads = []
    for d in np.unique(dates):
        m = dates == d
        if m.sum() < 6:
            continue
        order = np.argsort(pred[m])
        spreads.append(truth[m][order[-3:]].mean() - truth[m][order[:3]].mean())
    return {
        "IC": float(ics.mean()),
        "IC_t": float(ics.mean() / (ics.std(ddof=1) / np.sqrt(n))),
        "n_dates": n,
        "LS": float(np.mean(spreads)) if spreads else np.nan,
    }


rows = []
for label, path in (("A-raw", sys.argv[1]), ("B-xsection", sys.argv[2])):
    rng = np.random.default_rng(SEED)  # identical context sample per variant
    frame = pd.read_parquet(path)
    helper = ("target", "naive_momentum", "ticker", "bar")
    feat_cols = [c for c in frame.columns if c not in helper]

    last_bar = frame.groupby("ticker")["bar"].max().min()
    test_start = last_bar - TEST_BARS
    ctx_pool = frame[frame["bar"] <= test_start - HORIZON]
    test = frame[(frame["bar"] > test_start) & ((frame["bar"] - test_start - 1) % HORIZON == 0)]

    per = CONTEXT_CAP // ctx_pool["ticker"].nunique()
    ctx = ctx_pool.groupby("ticker", group_keys=False).apply(
        lambda g, rng=rng, per=per: g.iloc[rng.choice(len(g), size=min(per, len(g)), replace=False)]
    )

    print(f"{label}: context {len(ctx)}, test {len(test)} over {test.index.nunique()} dates")

    reg = NoriRegressor(model=MODEL, device="cpu")
    reg.fit(ctx[feat_cols].to_numpy(dtype=np.float32), ctx["target"].to_numpy(dtype=np.float32))
    t0 = time.perf_counter()
    q = np.asarray(
        reg.predict(
            test[feat_cols].to_numpy(dtype=np.float32),
            output_type="quantiles",
            quantiles=[0.1, 0.5, 0.9],
        )
    )
    dt = time.perf_counter() - t0
    lo, med, hi = (q[0], q[1], q[2]) if q.shape[0] == 3 else (q[:, 0], q[:, 1], q[:, 2])

    y = test["target"].to_numpy()
    rows.append(
        {
            "variant": label,
            "MAE": float(np.mean(np.abs(med - y))),
            "WAPE": float(np.sum(np.abs(med - y)) / np.sum(np.abs(y))),
            **ic_stats(test.index.to_numpy(), med, y),
            "cover80%": float(np.mean((y >= lo) & (y <= hi)) * 100),
            "secs": round(dt, 1),
        }
    )
    print(f"  done in {dt:.1f}s -> IC {rows[-1]['IC']:+.4f} t={rows[-1]['IC_t']:+.2f}")
    del reg, q

out = pd.DataFrame(rows).set_index("variant")
print("\n" + "=" * 86)
print(f"{MODEL}")
print(out.to_string(float_format=lambda v: f"{v:.4f}"))
print("=" * 86)
