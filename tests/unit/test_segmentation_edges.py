import numpy as np
import pandas as pd
import pytest

from stockcharts.indicators.segmentation import build_regime_features, detect_regimes


def _df(values, start="2020-01-01"):
    return pd.DataFrame({"Close": values}, index=pd.bdate_range(start, periods=len(values)))


def _trend(n=400, drift=0.0012, vol=0.008, seed=0):
    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, vol, n)
    noise -= noise.mean()
    return 100.0 * np.exp(drift * np.arange(n) + noise)


# --- degenerate data: degrade, never raise ---------------------------------


def test_empty_frame():
    result = detect_regimes(pd.DataFrame({"Close": []}))

    assert result["segments"] == []
    assert result["pivots"] == []
    assert result["current"] == "insufficient-data"
    assert result["meta"]["insufficient_data"] is True


def test_all_nan_prices():
    result = detect_regimes(_df([np.nan] * 50))

    assert result["current"] == "insufficient-data"
    assert result["meta"]["insufficient_data"] is True


def test_series_too_short_falls_back_to_one_segment():
    result = detect_regimes(_df([100.0 + i for i in range(10)]))

    assert len(result["segments"]) == 1
    assert result["pivots"] == []
    assert result["meta"]["insufficient_data"] is True
    assert result["meta"]["method"] == "fallback-single-segment"


def test_constant_prices_are_sideways_and_do_not_crash():
    result = detect_regimes(_df([100.0] * 300), k_max=4, max_shuffles=20)

    assert len(result["segments"]) == 1
    assert result["segments"][0]["label"] == "sideways"
    assert result["segments"][0]["vol_ann"] == 0.0
    assert result["segments"][0]["slope_ann"] == 0.0


def test_interior_nan_still_yields_complete_labels():
    values = _trend()
    values[100] = np.nan
    values[250] = np.nan

    result = detect_regimes(_df(values), k_max=4, max_shuffles=20)

    # Labels are reindexed onto the original index, so nothing is missing.
    assert len(result["labels"]) == len(values)
    assert result["labels"].isna().sum() == 0


def test_single_row():
    result = detect_regimes(_df([100.0]))

    assert result["meta"]["insufficient_data"] is True
    assert len(result["segments"]) == 1


def test_negative_and_zero_prices_are_filtered_not_logged():
    values = _trend(n=300)
    values[5] = 0.0
    values[7] = -1.0

    result = detect_regimes(_df(values), k_max=4, max_shuffles=20)

    assert result["segments"]
    assert all(np.isfinite(s["slope_ann"]) for s in result["segments"])


def test_no_change_points_found_is_one_segment():
    result = detect_regimes(_df(_trend(n=300)), k_max=1, max_shuffles=20)

    assert len(result["segments"]) >= 1
    assert result["meta"]["insufficient_data"] is False


# --- parameter validation ---------------------------------------------------


@pytest.mark.parametrize(
    ("kwargs", "needle"),
    [
        ({"min_segment": 1}, "min_segment"),
        ({"k_max": 0}, "k_max"),
        ({"lamb": -1.0}, "lamb"),
        ({"max_shuffles": 0}, "max_shuffles"),
        ({"sideways_band": -0.1}, "sideways_band"),
        ({"periods_per_year": 0}, "periods_per_year"),
        ({"price_col": "Nope"}, "price_col"),
        ({"method": "nonsense"}, "method"),
    ],
)
def test_bad_params_raise_value_error(kwargs, needle):
    with pytest.raises(ValueError, match=needle):
        detect_regimes(_df(_trend(n=200)), **kwargs)


def test_binseg_names_the_missing_package():
    with pytest.raises(ValueError, match="ruptures"):
        detect_regimes(_df(_trend(n=200)), method="binseg")


def test_fluss_names_the_missing_package():
    with pytest.raises(ValueError, match="stumpy"):
        detect_regimes(_df(_trend(n=200)), method="fluss")


def test_hmm_explains_it_cannot_be_fitted():
    # The reference documentation suggests HMMSegmenter(n_states=2), which is
    # not a real signature -- aeon only does Viterbi decoding of a supplied
    # model. Say so rather than letting an aeon internal error surface.
    with pytest.raises(ValueError, match="Viterbi"):
        detect_regimes(_df(_trend(n=200)), method="hmm")


# --- feature validation -----------------------------------------------------


@pytest.mark.parametrize(
    ("kwargs", "needle"),
    [
        ({"vol_window": 1}, "vol_window"),
        ({"clip_sigma": 0.0}, "clip_sigma"),
        ({"scale": "bogus"}, "scale"),
    ],
)
def test_bad_feature_params_raise(kwargs, needle):
    with pytest.raises(ValueError, match=needle):
        build_regime_features(pd.Series(_trend(n=100)), **kwargs)


def test_features_empty_for_short_input():
    assert build_regime_features(pd.Series([100.0, 101.0])).empty


def test_features_empty_for_constant_input():
    # Zero volatility means log(vol) is undefined for every bar.
    assert build_regime_features(pd.Series([100.0] * 100)).empty


def test_scale_none_leaves_magnitudes_alone():
    close = pd.Series(_trend(n=200))

    unscaled = build_regime_features(close, scale="none")

    # Log returns are O(1e-3); unit variance would mean scaling happened.
    assert unscaled["ret"].std() < 0.1


def test_clip_sigma_none_is_accepted():
    features = build_regime_features(pd.Series(_trend(n=200)), clip_sigma=None)

    assert not features.empty
