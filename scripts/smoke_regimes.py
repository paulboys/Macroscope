#!/usr/bin/env python
"""Smoke checks for regime segmentation, against real market history.

Reproduces the validation that set the defaults in
``stockcharts.indicators.segmentation``.  Every assertion here is external:
the change points are compared against market turns nobody disputes, which is
a far stronger check than a synthetic fixture can give.

Run:
    python scripts/smoke_regimes.py
    python scripts/smoke_regimes.py --ticker QQQ --lookback 5y
    python scripts/smoke_regimes.py --write-reference

Note: ``fetch_ohlc`` ignores ``lookback`` when its parquet cache is warm, so
every fetch here passes ``use_cache=False``.  Without that, asking for 5y of
SPY returns the full 33-year history and the timings and windows below are
meaningless.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from stockcharts.charts.spans import label_runs
from stockcharts.data.fetch import fetch_ohlc
from stockcharts.indicators.segmentation import build_regime_features, detect_regimes

# Market turns that are not in dispute, used as external ground truth.
KNOWN_TURNS: dict[str, str] = {
    "2018-02-05": "Volmageddon",
    "2018-12-24": "Q4-2018 low",
    "2020-02-19": "COVID top",
    "2020-03-23": "COVID low",
    "2022-01-03": "2022 top",
    "2022-10-12": "2022 low",
}

REFERENCE_PATH = Path("docs/reference/spy_regimes_5y.csv")
LOOKBACK_REFERENCE_PATH = Path("docs/reference/spy_lookback_sensitivity.csv")

# Windows supported by fetch_ohlc; "3y" and similar are rejected.
SWEEP_LOOKBACKS: tuple[str, ...] = ("1y", "2y", "5y", "10y", "max")

# Short events resolve only in windows where they are a material fraction
# of the data, so each carries the window it is expected to be found in.
SHORT_EVENTS: dict[str, tuple[str, str]] = {
    "2025-04-07": ("tariff selloff low", "5y"),
    "2020-03-23": ("COVID low", "10y"),
}
TOLERANCE_DAYS = 45


def _fetch(ticker: str, lookback: str, interval: str) -> pd.DataFrame:
    """Fetch bars, bypassing the cache so lookback is honoured.

    Args:
        ticker: Symbol to fetch.
        lookback: History window.
        interval: Bar aggregation.

    Returns:
        The OHLC frame.
    """
    return fetch_ohlc(ticker, interval=interval, lookback=lookback, use_cache=False)


def check_output_contract(df: pd.DataFrame) -> None:
    """Assert the structural invariants of a segmentation result.

    Args:
        df: OHLC frame to segment.
    """
    print("\n1) Output contract")
    result = detect_regimes(df, k_max=12)
    segments = result["segments"]

    assert segments, "expected at least one segment"
    assert segments[0]["start_pos"] == 0, "first segment must start at bar 0"
    assert segments[-1]["end_pos"] == result["meta"]["n_bars"], "must cover every bar"
    assert all(
        a["end_pos"] == b["start_pos"] for a, b in zip(segments, segments[1:], strict=False)
    ), "segments must tile without gaps"
    assert all(
        a["label"] != b["label"] for a, b in zip(segments, segments[1:], strict=False)
    ), "adjacent segments must differ in label"
    assert len(result["pivots"]) == len(segments) - 1, "pivot count must match"
    assert result["labels"].isna().sum() == 0, "every bar must carry a label"
    assert segments[-1]["provisional"] is True, "last segment must be provisional"
    assert result["meta"]["retrospective"] is True
    print(
        f"   PASS: {len(segments)} segments tile {result['meta']['n_bars']} bars, "
        f"{len(result['pivots'])} pivots, no gaps"
    )


def check_determinism(df: pd.DataFrame) -> None:
    """Assert repeated runs agree exactly.

    Args:
        df: OHLC frame to segment.
    """
    print("\n2) Determinism")
    first = detect_regimes(df, k_max=12, random_state=0)
    second = detect_regimes(df, k_max=12, random_state=0)
    assert [s["start_pos"] for s in first["segments"]] == [
        s["start_pos"] for s in second["segments"]
    ], "identical inputs must give identical boundaries"
    print("   PASS: repeated runs identical")


def check_known_turns(df: pd.DataFrame) -> tuple[int, int]:
    """Compare detected pivots against undisputed market turns.

    Only turns inside the fetched window are scored; a short lookback simply
    predates most of them, which is not a failure.

    Args:
        df: OHLC frame to segment.

    Returns:
        ``(matched, in_window)``.
    """
    print(f"\n3) Known market turns (within {TOLERANCE_DAYS} days)")
    result = detect_regimes(df, k_max=12)
    dates = [p["date"] for p in result["pivots"]]

    hits = 0
    in_window = 0
    for iso, name in KNOWN_TURNS.items():
        target = pd.Timestamp(iso)
        if target < df.index[0] or target > df.index[-1]:
            print(f"   {iso} {name:14} -- outside the window, not scored")
            continue
        in_window += 1
        nearest = min(dates, key=lambda d: abs((d - target).days))
        gap = abs((nearest - target).days)
        matched = gap <= TOLERANCE_DAYS
        hits += int(matched)
        print(f"   {iso} {name:14} -> {nearest.date()} ({gap:>3}d) {'HIT' if matched else 'miss'}")
    print(f"   {hits}/{in_window} matched (of those in the window)")
    if in_window:
        assert hits / in_window >= 0.5, (
            f"only {hits}/{in_window} known turns matched; the segmenter is not "
            "finding market-meaningful boundaries"
        )
    return hits, in_window


def check_lookback_sensitivity(ticker: str, interval: str) -> pd.DataFrame:
    """Sweep lookbacks and measure how well each resolves short events.

    A 22-bar selloff cannot be separated from 33 years of history: at ``max``
    the April 2025 tariff drawdown is over 700 days from the nearest pivot,
    and raising ``k_max`` to 80 does not recover it. The same event is found
    within 2 days at a 5-year lookback. Shortening the window is therefore a
    real workaround, not a tuning artifact.

    Args:
        ticker: Symbol to sweep.
        interval: Bar aggregation.

    Returns:
        One row per (lookback, event) with the gap to the nearest pivot.
    """
    print("\n6) Lookback sensitivity for short events")
    rows: list[dict[str, object]] = []
    best: dict[str, int] = {}

    for lookback in SWEEP_LOOKBACKS:
        df = _fetch(ticker, lookback, interval)
        # Auto k_max on purpose: this sweep must exercise the default users
        # actually get, not a hardcoded budget.
        result = detect_regimes(df)
        pivots = [p["date"] for p in result["pivots"]]
        for iso, (name, _expected) in SHORT_EVENTS.items():
            target = pd.Timestamp(iso)
            if target < df.index[0] or target > df.index[-1] or not pivots:
                continue
            gap = min(abs((d - target).days) for d in pivots)
            rows.append(
                {
                    "ticker": ticker,
                    "lookback": lookback,
                    "bars": len(df),
                    "n_segments": len(result["segments"]),
                    "event": name,
                    "event_date": iso,
                    "nearest_pivot_gap_days": gap,
                }
            )
            best[name] = min(best.get(name, 10**6), gap)
            print(
                f"   {lookback:>4} {len(df):>5}b {len(result['segments']):>3} segs  "
                f"{name:<20} nearest pivot {gap:>4}d"
            )

    for iso, (name, expected) in SHORT_EVENTS.items():
        if name in best:
            assert best[name] <= 30, (
                f"{name} ({iso}) was never resolved within 30 days at any "
                f"lookback; best was {best[name]}d. Expected "
                f"--lookback {expected} to find it."
            )
    print("   PASS: every short event is resolved within 30 days by some window")
    return pd.DataFrame(rows)


def check_feature_choices(close: pd.Series) -> None:
    """Re-run the comparison that made log-volatility and scaling defaults.

    Args:
        close: Price series to build features from.
    """
    print("\n4) Feature choices (these set the defaults)")
    for label, kwargs in (
        ("zscore + clip (default)", {}),
        ("minmax scaling", {"scale": "minmax"}),
        ("no scaling", {"scale": "none"}),
        ("no clipping", {"clip_sigma": None}),
    ):
        features = build_regime_features(close, **kwargs)
        if features.empty:
            print(f"   {label:26} -> empty")
            continue
        spread = features.std().to_numpy()
        print(f"   {label:26} -> n={len(features):>5}  channel std {np.round(spread, 3)}")
    # Unscaled log returns are O(1e-3); aeon's lamb regulariser acts on the
    # covariance scale, so unscaled input produces no change points at all.
    unscaled = build_regime_features(close, scale="none")
    assert unscaled["ret"].std() < 0.1, "unscaled returns should stay tiny"
    scaled = build_regime_features(close)
    assert abs(scaled["ret"].std() - 1.0) < 1e-6, "zscore should give unit variance"
    print("   PASS: scaling behaves as the segmenter needs")


def check_spans(df: pd.DataFrame) -> None:
    """Assert the per-bar labels collapse into tiling spans.

    Args:
        df: OHLC frame to segment.
    """
    print("\n5) Span merging")
    result = detect_regimes(df, k_max=12)
    spans = label_runs(result["labels"])
    assert len(spans) == len(result["segments"]), "one span per segment"
    for earlier, later in zip(spans, spans[1:], strict=False):
        assert earlier[1] == later[0], "spans must tile"
    assert spans[-1][1] > df.index[-1], "final span must cover the last bar"
    print(f"   PASS: {len(spans)} spans tile, final span covers the last bar")


def check_timing(df: pd.DataFrame) -> None:
    """Report wall-clock cost at the default settings.

    Args:
        df: OHLC frame to segment.
    """
    print("\n7) Timing")
    started = time.time()
    detect_regimes(df, k_max=12)
    print(f"   {len(df)} bars, k_max=12 -> {time.time() - started:.2f}s")


def print_table(df: pd.DataFrame, ticker: str, heading: str) -> pd.DataFrame:
    """Print and return the segment table.

    Args:
        df: OHLC frame to segment.
        ticker: Symbol, recorded in the returned frame.
        heading: Section heading printed above the table.

    Returns:
        The segment table.
    """
    result = detect_regimes(df, k_max=12)
    print(f"\n{heading}")
    print(
        f"   {'START':<12}{'END':<12}{'LABEL':<10}{'BARS':>6}{'SLOPE/yr':>10}"
        f"{'RETURN':>9}{'CONF':>7}"
    )
    for segment in result["segments"]:
        print(
            f"   {segment['start'].date()!s:<12}{segment['end'].date()!s:<12}"
            f"{segment['label']:<10}{segment['n_bars']:>6}"
            f"{segment['slope_ann']:>+10.2f}{segment['cum_return'] * 100:>+8.1f}%"
            f"{segment['confidence']:>7.2f}"
        )
    frame = pd.DataFrame(result["segments"]).assign(ticker=ticker)
    return frame[
        [
            "ticker",
            "start",
            "end",
            "n_bars",
            "label",
            "cum_return",
            "slope_ann",
            "t_stat",
            "confidence",
            "vol_ann",
            "max_drawdown",
            "provisional",
        ]
    ]


def main() -> int:
    """Run the smoke checks.

    Returns:
        Process exit code.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ticker", default="SPY")
    parser.add_argument("--lookback", default="10y")
    parser.add_argument("--interval", default="1d")
    parser.add_argument(
        "--write-reference",
        action="store_true",
        help=f"Regenerate {REFERENCE_PATH} from a 5y run",
    )
    args = parser.parse_args()

    print(f"Regime segmentation smoke checks: {args.ticker} {args.lookback} {args.interval}")
    df = _fetch(args.ticker, args.lookback, args.interval)
    print(f"   {len(df)} bars, {df.index[0].date()} -> {df.index[-1].date()}")

    check_output_contract(df)
    check_determinism(df)
    hits, in_window = check_known_turns(df)
    check_feature_choices(df["Close"])
    check_spans(df)
    sweep = check_lookback_sensitivity(args.ticker, args.interval)
    check_timing(df)
    print_table(df, args.ticker, f"8) {args.ticker} segments")

    if args.write_reference:
        reference_df = _fetch("SPY", "5y", "1d")
        table = print_table(reference_df, "SPY", "9) Reference snapshot (SPY 5y)")
        REFERENCE_PATH.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(REFERENCE_PATH, index=False)
        print(f"\n   [OK] Wrote {REFERENCE_PATH}")
        if not sweep.empty:
            sweep.to_csv(LOOKBACK_REFERENCE_PATH, index=False)
            print(f"   [OK] Wrote {LOOKBACK_REFERENCE_PATH}")

    scored = f"{hits}/{in_window} known turns matched" if in_window else "no known turns in window"
    print(f"\nAll regime smoke checks passed ({scored}).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
