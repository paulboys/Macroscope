"""Is a fixed-context backtest cheaper than refitting at every origin?

Refitting N times costs N x (context pass). One fixed context predicting N
query rows costs 1 x (context pass) + N x (query pass). This measures the
difference, which decides whether a 250-origin backtest takes minutes or hours.
"""

import time

import numpy as np
import torch
from synthefy_nori import NoriRegressor

torch.set_num_threads(2)

ROWS, FEATURES = 1250, 20
rng = np.random.default_rng(0)
X = rng.standard_normal((ROWS, FEATURES)).astype(np.float32)
w = rng.standard_normal(FEATURES).astype(np.float32)
y = X @ w + 0.1 * rng.standard_normal(ROWS).astype(np.float32)

split = ROWS - 250  # 250 out-of-sample origins
Xtr, ytr = X[:split], y[:split]  # context: strictly earlier rows
Xte = X[split:]

print(f"context {Xtr.shape}, held-out origins {len(Xte)}, threads {torch.get_num_threads()}")

reg = NoriRegressor(model="nori-6m", device="cpu")
reg.fit(Xtr, ytr)

for n_query in (1, 10, 50, 250):
    t0 = time.perf_counter()
    reg.predict(Xte[:n_query], output_type="median")
    dt = time.perf_counter() - t0
    print(f"  predict {n_query:>4} query rows  {dt:7.2f}s   ({dt / n_query:6.3f}s per row)")

print("\nFor comparison, one refit of the same context (what an expanding")
print("window pays per origin):")
t0 = time.perf_counter()
r2 = NoriRegressor(model="nori-6m", device="cpu")
r2.fit(Xtr, ytr)
r2.predict(Xte[:1], output_type="median")
per_origin = time.perf_counter() - t0
print(f"  fresh fit + 1 row            {per_origin:7.2f}s")
print(f"  -> 250 origins, refit each   {per_origin * 250 / 60:7.1f} min")
