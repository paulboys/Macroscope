"""Reproduce the library's own quickstart, separating cold from warm cost."""

import time

import numpy as np
import torch
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from synthefy_nori import NoriRegressor

torch.set_num_threads(2)

X, y = load_diabetes(return_X_y=True)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=0)
print(f"context {Xtr.shape}, query {Xte.shape}, threads {torch.get_num_threads()}")

reg = NoriRegressor(model="nori-6m", device="cpu")
reg.fit(Xtr, ytr)

t0 = time.perf_counter()
med = reg.predict(Xte, output_type="median")
cold = time.perf_counter() - t0

warm = []
for _ in range(3):
    t0 = time.perf_counter()
    reg.predict(Xte, output_type="median")
    warm.append(time.perf_counter() - t0)

print(f"\npredict cold {cold:6.2f}s   (includes checkpoint load + warmup)")
print(f"predict warm {min(warm):6.2f}s  min of 3  -> {warm}")

# A refit, as a rolling-origin backtest would do every origin.
t0 = time.perf_counter()
reg2 = NoriRegressor(model="nori-6m", device="cpu")
reg2.fit(Xtr, ytr)
reg2.predict(Xte[:1], output_type="median")
print(f"fresh regressor + fit + predict(1 row) {time.perf_counter() - t0:6.2f}s")

q = reg.predict(Xte, output_type="quantiles", quantiles=[0.1, 0.5, 0.9])
q = np.asarray(q)
print(f"\nquantiles shape {q.shape}")
lo, mid, hi = (q[0], q[1], q[2]) if q.shape[0] == 3 else (q[:, 0], q[:, 1], q[:, 2])

mae = np.mean(np.abs(np.asarray(med) - yte))
mae_mean = np.mean(np.abs(np.full_like(yte, ytr.mean()) - yte))
print(f"MAE nori-6m     {mae:8.2f}")
print(f"MAE train-mean  {mae_mean:8.2f}   (must be worse)")
print(f"80% coverage    {np.mean((yte >= lo) & (yte <= hi)):8.2%}   (want ~0.80)")
print(f"quantiles ordered: {bool(np.all(lo <= mid) and np.all(mid <= hi))}")
