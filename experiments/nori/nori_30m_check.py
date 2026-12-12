"""nori-30m at a realistic shape: fixed context, all origins in one call."""

import time

import numpy as np
import psutil
import torch
from synthefy_nori import NoriRegressor

torch.set_num_threads(2)

ROWS, FEATURES, ORIGINS = 1250, 20, 250
rng = np.random.default_rng(0)
X = rng.standard_normal((ROWS, FEATURES)).astype(np.float32)
w = rng.standard_normal(FEATURES).astype(np.float32)
y = X @ w + 0.1 * rng.standard_normal(ROWS).astype(np.float32)
split = ROWS - ORIGINS

vm = psutil.virtual_memory()
print(f"RAM available {vm.available / 1024**3:.2f} GB")
print(f"context {split} rows x {FEATURES} features, {ORIGINS} origins in one call")

for model in ("nori-6m", "nori-30m"):
    reg = NoriRegressor(model=model, device="cpu")
    reg.fit(X[:split], y[:split])
    t0 = time.perf_counter()
    pred = reg.predict(X[split:], output_type="median")
    dt = time.perf_counter() - t0
    peak = getattr(psutil.Process().memory_info(), "peak_wset", 0) / 1024**3
    print(f"  {model:>9}  {dt:7.2f}s for all {ORIGINS} origins   peak {peak:.2f} GB")
    del reg, pred
