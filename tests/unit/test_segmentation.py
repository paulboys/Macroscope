import numpy as np
import pandas as pd

from stockcharts.indicators.segmentation import (
    RETROSPECTIVE_WARNING,
    build_regime_features,
    detect_regimes,
)

# Boundary tolerance. Three lags stack unavoidably: the vol channel needs
# ~vol_window bars to register a variance shift, GGS places change points
# greedily/approximately, and the short-segment merge can nudge a boundary.
# Do not tighten this without re-measuring -- a tighter bound is a flaky test
# pretending to be a precise one.
BOUNDARY_TOL = 25

REGIME_BARS = 140


def _make_regime_df(seed: int = 0, n: int = REGIME_BARS) -> pd.DataFrame:
    """Three planted regimes: up ramp, down ramp, up ramp.

    Each regime is a *deterministic* log-linear ramp plus mean-zero noise, so
    the realised slope is pinned by construction. Drawing from
    ``rng.normal(drift, vol)`` instead is unreliable: at these lengths the
    noise can swamp the drift parameter and produce a regime whose realised
    trend has the opposite sign to the one intended.
    """
    rng = np.random.default_rng(seed)
    specs = [(+0.0016, 0.008), (-0.0024, 0.022), (+0.0016, 0.008)]

    pieces: list[np.ndarray] = []
    for drift, vol in specs:
        noise = rng.normal(0.0, vol, n)
        noise -= noise.mean()
        piece = drift * np.arange(n) + noise
        if pieces:
            piece = piece - piece[0] + pieces[-1][-1]
        pieces.append(piece)

    log_price = np.concatenate(pieces)
    index = pd.bdate_range("2020-01-01", periods=len(log_price))
    return pd.DataFrame({"Close": 100.0 * np.exp(log_price)}, index=index)


def _result(**kwargs):
    params = {"k_max": 6, "max_shuffles": 20}
    params.update(kwargs)
    return detect_regimes(_make_regime_df(), **params)


# --- primary capability -----------------------------------------------------


def test_majority_label_matches_each_planted_regime():
    """Most robust assertion: label agreement well inside each planted third."""
    labels = _result()["labels"]

    assert labels.iloc[40:120].eq("bull").mean() > 0.9
    assert labels.iloc[180:260].eq("bear").mean() > 0.9
    assert labels.iloc[320:400].eq("bull").mean() > 0.9


def test_finds_three_regimes_in_the_right_order():
    segments = _result()["segments"]

    assert [s["label"] for s in segments] == ["bull", "bear", "bull"]


def test_does_not_over_segment():
    # Catches confetti, which the majority-label test would happily pass.
    assert 2 <= len(_result()["pivots"]) <= 4


def test_boundaries_land_near_the_planted_inflections():
    positions = [p["pos"] for p in _result()["pivots"]]

    assert min(abs(p - REGIME_BARS) for p in positions) <= BOUNDARY_TOL
    assert min(abs(p - 2 * REGIME_BARS) for p in positions) <= BOUNDARY_TOL


def test_reversing_the_series_inverts_the_labels():
    """Guards against a sign error the planted fixture could pass by luck."""
    df = _make_regime_df()
    flipped = pd.DataFrame({"Close": df["Close"].to_numpy()[::-1]}, index=df.index)

    forward = detect_regimes(df, k_max=6, max_shuffles=20)
    reverse = detect_regimes(flipped, k_max=6, max_shuffles=20)

    assert forward["segments"][0]["label"] == "bull"
    assert reverse["segments"][0]["label"] == "bear"


# --- structural invariants --------------------------------------------------


def test_segments_tile_the_whole_series():
    result = _result()
    segments = result["segments"]

    assert segments[0]["start_pos"] == 0
    assert segments[-1]["end_pos"] == result["meta"]["n_bars"]
    assert all(a["end_pos"] == b["start_pos"] for a, b in zip(segments, segments[1:], strict=False))


def test_adjacent_segments_never_share_a_label():
    segments = _result()["segments"]

    assert all(a["label"] != b["label"] for a, b in zip(segments, segments[1:], strict=False))


def test_min_segment_is_respected():
    segments = _result(min_segment=40)["segments"]

    assert all(s["n_bars"] >= 40 for s in segments)


def test_pivot_count_matches_segment_count():
    result = _result()

    assert len(result["pivots"]) == len(result["segments"]) - 1


def test_only_the_final_segment_is_provisional():
    segments = _result()["segments"]

    assert segments[-1]["provisional"] is True
    assert all(s["provisional"] is False for s in segments[:-1])


def test_labels_cover_every_bar_with_no_gaps():
    result = _result()

    assert len(result["labels"]) == result["meta"]["n_bars"]
    assert result["labels"].isna().sum() == 0


def test_current_matches_the_last_segment():
    result = _result()

    assert result["current"] == result["segments"][-1]["label"]


# --- reproducibility --------------------------------------------------------


def test_identical_inputs_give_identical_output():
    a = _result(random_state=0)
    b = _result(random_state=0)

    assert [s["start_pos"] for s in a["segments"]] == [s["start_pos"] for s in b["segments"]]
    assert [s["label"] for s in a["segments"]] == [s["label"] for s in b["segments"]]


# --- metadata / honesty surface --------------------------------------------


def test_meta_carries_the_retrospective_warning():
    meta = _result()["meta"]

    assert meta["retrospective"] is True
    assert meta["warning"] == RETROSPECTIVE_WARNING
    assert meta["insufficient_data"] is False


def test_meta_records_the_fitting_parameters():
    meta = _result(k_max=6, min_segment=21, sideways_band=0.10)["meta"]

    for key in (
        "method",
        "k_max",
        "min_segment",
        "vol_window",
        "sideways_band",
        "periods_per_year",
        "random_state",
        "warmup_bars",
        "n_bars",
    ):
        assert key in meta


# --- sideways state ---------------------------------------------------------


def test_flat_series_is_sideways_not_an_arbitrary_call():
    n = 400
    rng = np.random.default_rng(1)
    noise = rng.normal(0.0, 0.004, n)
    noise -= noise.mean()
    close = 100.0 * np.exp(np.cumsum(noise) * 0.0)  # deliberately trendless
    close = pd.Series(100.0 + noise * 10.0)
    df = pd.DataFrame({"Close": close.to_numpy()}, index=pd.bdate_range("2020-01-01", periods=n))

    result = detect_regimes(df, k_max=4, max_shuffles=20, sideways_band=0.10)

    assert all(s["label"] == "sideways" for s in result["segments"])


def test_a_wide_sideways_band_swallows_a_modest_trend():
    result = _result(sideways_band=5.0)

    assert all(s["label"] == "sideways" for s in result["segments"])


# --- features ---------------------------------------------------------------


def test_features_have_two_scaled_channels():
    features = build_regime_features(_make_regime_df()["Close"])

    assert list(features.columns) == ["ret", "vol"]
    assert np.allclose(features.mean().to_numpy(), 0.0, atol=1e-9)
    assert np.allclose(features.std().to_numpy(), 1.0, atol=1e-6)


def test_features_drop_the_volatility_warmup():
    close = _make_regime_df()["Close"]

    features = build_regime_features(close, vol_window=20)

    assert len(features) == len(close) - 20
