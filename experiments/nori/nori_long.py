"""Nori on the 300-name frame, date-indexed, scored the same way as ridge/GBM.

Nori is handicapped here and the comparison has to say so: the context is
capped at CONTEXT_CAP rows out of 32,303 available, because cost grows
superlinearly in context rows on CPU. Ridge and GBM see everything.
"""

import sys
import time

import numpy as np
import pandas as pd
import torch
from synthefy_nori import NoriRegressor

torch.set_num_threads(2)

HORIZON, TEST_FROM, MIN_NAMES = 15, pd.Timestamp("2007-01-01"), 8
CONTEXT_CAP, SEED, MODEL = 2500, 0, "nori-6m"

frame = pd.read_parquet(sys.argv[1]).sort_index()
helper = ("target", "naive_momentum", "ticker", "bar")
feat_cols = [c for c in frame.columns if c not in helper]

all_dates = np.array(sorted(frame.index.unique()))
test_pool = all_dates[all_dates >= TEST_FROM]
embargo_cut = test_pool[0] - pd.Timedelta(days=HORIZON * 2)
train = frame[frame.index <= embargo_cut]
test = frame[frame.index.isin(set(test_pool))]
counts = test.groupby(level=0).size()
test = test[test.index.isin(counts[counts >= MIN_NAMES].index)]


def transform(df: pd.DataFrame) -> pd.DataFrame:
    """Cross-sectionally demean the target and rank features within date."""
    out = df.copy()
    for c in feat_cols:
        out[c] = out.groupby(level=0)[c].rank(pct=True) - 0.5
    for c in ("target", "naive_momentum"):
        out[c] = out[c] - out.groupby(level=0)[c].transform("mean")
    return out


def ic(pred: np.ndarray, truth: np.ndarray, dates: np.ndarray) -> tuple[float, float, int]:
    """Return (mean per-date IC, t-statistic, number of dates)."""
    ics = []
    for d in np.unique(dates):
        m = dates == d
        if m.sum() < 4 or np.std(pred[m]) == 0:
            continue
        v = pd.Series(pred[m]).corr(pd.Series(truth[m]), method="spearman")
        if np.isfinite(v):
            ics.append(v)
    ics = np.asarray(ics)
    return ics.mean(), ics.mean() / (ics.std(ddof=1) / np.sqrt(len(ics))), len(ics)


rows = []
for label, df in (("A-raw", frame), ("B-xsection", transform(frame))):
    rng = np.random.default_rng(SEED)
    tr = df[df.index <= embargo_cut]
    te = df[df.index.isin(test.index.unique())]
    idx = rng.choice(len(tr), size=min(CONTEXT_CAP, len(tr)), replace=False)
    ctx = tr.iloc[np.sort(idx)]

    reg = NoriRegressor(model=MODEL, device="cpu")
    reg.fit(ctx[feat_cols].to_numpy(np.float32), ctx["target"].to_numpy(np.float32))
    t0 = time.perf_counter()
    q = np.asarray(
        reg.predict(
            te[feat_cols].to_numpy(np.float32), output_type="quantiles", quantiles=[0.1, 0.5, 0.9]
        )
    )
    dt = time.perf_counter() - t0
    lo, med, hi = (q[0], q[1], q[2]) if q.shape[0] == 3 else (q[:, 0], q[:, 1], q[:, 2])
    y = te["target"].to_numpy()
    m, t, n = ic(med, y, te.index.to_numpy())
    rows.append(
        {
            "variant": label,
            "context": len(ctx),
            "test_rows": len(te),
            "IC": m,
            "IC_t": t,
            "n_dates": n,
            "cover80%": float(np.mean((y >= lo) & (y <= hi)) * 100),
            "secs": round(dt, 1),
        }
    )
    print(f"{label}: IC {m:+.4f} t {t:+.2f} in {dt:.0f}s", flush=True)
    del reg, q

print("\n" + "=" * 92)
print(f"{MODEL} on 300 names (context capped at {CONTEXT_CAP} of 32,303)")
print(pd.DataFrame(rows).set_index("variant").to_string(float_format=lambda v: f"{v:.4f}"))
