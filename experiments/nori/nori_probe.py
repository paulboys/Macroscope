"""Measure Nori CPU inference on this machine: wall time and peak working set.

Sweeps context size on synthetic data so a failure is cheap, and stops a model
as soon as it exceeds the memory ceiling or errors. Nothing here touches the
Macroscope repo.

Usage:
    python nori_probe.py                 # nori-6m, default sweep
    python nori_probe.py --model nori-30m
    python nori_probe.py --cache-dtype fp32 --rows 500,1250
"""

from __future__ import annotations

import argparse
import inspect
import time
import traceback

import numpy as np
import psutil
import torch
from synthefy_nori import NoriRegressor
from synthefy_nori.inference.memory_policy import estimate_cache_gb

PEAK_CEILING_GB = 3.0
N_FEATURES = 20
N_QUERY = 1


def peak_gb() -> float:
    """Peak working set of this process, in GB (Windows: peak_wset)."""
    info = psutil.Process().memory_info()
    peak = getattr(info, "peak_wset", None) or info.rss
    return peak / 1024**3


def current_gb() -> float:
    """Resident memory of this process, in GiB."""
    return psutil.Process().memory_info().rss / 1024**3


def make_table(rows: int, features: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """A table with real signal, so the model does something representative."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((rows, features)).astype(np.float32)
    weights = rng.standard_normal(features).astype(np.float32)
    y = x @ weights + 0.1 * rng.standard_normal(rows).astype(np.float32)
    return x, y


def build_regressor(model: str, cache_dtype: str, elements_budget: int) -> NoriRegressor:
    """Construct with an explicit memory policy where the signature allows it.

    elements_budget defaults to a value derived from VRAM, and the fallback
    rungs are written for GPUs. With no VRAM to derive from, say it outright.
    """
    kwargs: dict[str, object] = {"model": model, "device": "cpu"}
    params = inspect.signature(NoriRegressor.__init__).parameters

    if "memory_policy" in params:
        kwargs["memory_policy"] = {
            "elements_budget": elements_budget,
            "host_budget_absolute_gb": PEAK_CEILING_GB,
            "cache_dtype": cache_dtype,
        }
    else:
        print(f"  note: NoriRegressor takes no memory_policy; keys are {list(params)}")

    return NoriRegressor(**kwargs)


def probe_one(model: str, rows: int, cache_dtype: str, budget: int) -> dict | None:
    """One fit+predict at one context size. Returns None if it failed."""
    x, y = make_table(rows, N_FEATURES, seed=rows)
    x_query = x[:N_QUERY]

    before = current_gb()
    try:
        reg = build_regressor(model, cache_dtype, budget)

        t0 = time.perf_counter()
        reg.fit(x, y)
        t_fit = time.perf_counter() - t0

        t0 = time.perf_counter()
        pred = reg.predict(x_query, output_type="median")
        t_predict = time.perf_counter() - t0
    except Exception:  # noqa: BLE001 - a probe reports failures, it does not raise
        print(f"  FAILED at rows={rows}")
        traceback.print_exc(limit=4)
        return None

    return {
        "rows": rows,
        "fit_s": t_fit,
        "predict_s": t_predict,
        "total_s": t_fit + t_predict,
        "rss_before_gb": before,
        "peak_gb": peak_gb(),
        "pred": float(np.asarray(pred).ravel()[0]),
    }


def expected_cache_mb(model: str, rows: int, features: int, dtype_bytes: int) -> float:
    """Predicted cache size, using the library's own estimator."""
    arch = {
        "nori-6m": (16, 128),
        "nori-30m": (28, 224),
        "nori-100m": (42, 352),
    }
    if model not in arch:
        return float("nan")
    layers, embed = arch[model]
    return (
        estimate_cache_gb(
            n_context_rows=rows,
            n_groups=features // 2,  # features_per_group = 2 for every checkpoint
            nlayers=layers,
            embed_dim=embed,
            bytes_per_element=dtype_bytes,
        )
        * 1024
    )


def main() -> None:
    """Probe Nori memory use and timing across context sizes."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="nori-6m")
    ap.add_argument("--rows", default="500,1250,2500,5000")
    # cache_dtype accepts only 'bf16' or 'int8' (CACHE_DTYPE_CHOICES); there is
    # no fp32 rung, so int8 is the only fallback if bf16 misbehaves on Skylake.
    ap.add_argument("--cache-dtype", default="bf16", choices=["bf16", "int8"])
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--budget", type=int, default=200_000)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    # CPU inference disables mixed precision ("Mixed precision is not supported
    # for CPU inference"), so the cache is fp32 regardless of cache_dtype.
    dtype_bytes = 1 if args.cache_dtype == "int8" else 4
    sizes = [int(r) for r in args.rows.split(",")]

    vm = psutil.virtual_memory()
    print(f"model        : {args.model}")
    print(f"torch        : {torch.__version__}  threads={torch.get_num_threads()}")
    print(f"cache_dtype  : {args.cache_dtype}")
    print(f"RAM available: {vm.available / 1024**3:.2f} GB of {vm.total / 1024**3:.2f} GB")
    print(f"ceiling      : {PEAK_CEILING_GB} GB peak working set\n")

    rows_out = []
    for rows in sizes:
        want = expected_cache_mb(args.model, rows, N_FEATURES, dtype_bytes)
        print(f"rows={rows:>5}  ({N_FEATURES} features, predicted cache {want:.0f} MB)")

        result = probe_one(args.model, rows, args.cache_dtype, args.budget)
        if result is None:
            print("  stopping sweep: this size failed\n")
            break

        result["predicted_cache_mb"] = want
        rows_out.append(result)
        print(
            f"  fit {result['fit_s']:7.2f}s   predict {result['predict_s']:6.2f}s"
            f"   peak {result['peak_gb']:.2f} GB"
        )

        if result["peak_gb"] > PEAK_CEILING_GB:
            print("  stopping sweep: peak working set over ceiling\n")
            break
        print()

    if not rows_out:
        print("No size completed.")
        return

    print("\n" + "=" * 72)
    print(f"{'rows':>6} {'cache MB':>9} {'fit s':>8} {'pred s':>8} {'total s':>8} {'peak GB':>8}")
    print("-" * 72)
    for r in rows_out:
        print(
            f"{r['rows']:>6} {r['predicted_cache_mb']:>9.0f} {r['fit_s']:>8.2f} "
            f"{r['predict_s']:>8.2f} {r['total_s']:>8.2f} {r['peak_gb']:>8.2f}"
        )

    # What a rolling-origin backtest would cost, which is the decision this informs.
    print("\nProjected rolling-origin backtest (refit at every origin):")
    for r in rows_out:
        for origins in (100, 250):
            mins = r["total_s"] * origins / 60
            print(f"  {r['rows']:>5} rows x {origins:>3} origins -> {mins:7.1f} min")


if __name__ == "__main__":
    main()
