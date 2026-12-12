"""Read the real API surface before writing the probe, rather than guessing."""

import inspect
import sys


def show(label: str, obj: object) -> None:
    """Print the call signature of ``obj`` under a heading."""
    print(f"\n=== {label} ===")
    try:
        print(inspect.signature(obj))
    except (TypeError, ValueError) as exc:
        print(f"(no signature: {exc})")


print("python:", sys.version)

import torch  # noqa: E402

print("torch:", torch.__version__)
print("threads:", torch.get_num_threads())
print("cuda available:", torch.cuda.is_available())

import synthefy_nori  # noqa: E402

print("synthefy_nori:", getattr(synthefy_nori, "__version__", "?"))
print("exports:", [n for n in dir(synthefy_nori) if not n.startswith("_")])

from synthefy_nori import NoriRegressor  # noqa: E402

show("NoriRegressor.__init__", NoriRegressor.__init__)
show("NoriRegressor.fit", NoriRegressor.fit)
show("NoriRegressor.predict", NoriRegressor.predict)

# Which model selectors are recognised, and how they map to Hub repos.
for modname in (
    "synthefy_nori.hub",
    "synthefy_nori.checkpoints",
    "synthefy_nori.model.registry",
):
    try:
        mod = __import__(modname, fromlist=["*"])
    except ImportError:
        continue
    print(f"\n--- {modname} ---")
    for name in dir(mod):
        if name.startswith("_"):
            continue
        val = getattr(mod, name)
        if isinstance(val, (dict, str, tuple, list)) and "nori" in repr(val).lower():
            print(f"  {name} = {val!r}"[:400])

# memory_policy: find where it is accepted and what keys it validates.
try:
    from synthefy_nori.inference import memory_policy as mp

    print("\n--- memory_policy module ---")
    print("exports:", [n for n in dir(mp) if not n.startswith("_")][:40])
    for name in dir(mp):
        if name.startswith("_"):
            continue
        val = getattr(mp, name)
        if inspect.isclass(val):
            try:
                print(f"  class {name}{inspect.signature(val)}"[:400])
            except (TypeError, ValueError):
                pass
except ImportError as exc:
    print("\n(memory_policy not importable:", exc, ")")
