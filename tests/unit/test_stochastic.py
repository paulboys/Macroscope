"""Tests for the Stochastic Oscillator indicator."""

import numpy as np
import pandas as pd
import pytest

from stockcharts.indicators.stochastic import compute_stochastic

# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------


def test_stochastic_invalid_k_period():
    s = pd.Series([100, 101, 102])
    with pytest.raises(ValueError, match="k_period"):
        compute_stochastic(s, s, s, k_period=0)


def test_stochastic_invalid_d_period():
    s = pd.Series([100, 101, 102])
    with pytest.raises(ValueError, match="d_period"):
        compute_stochastic(s, s, s, d_period=0)


def test_stochastic_invalid_smooth_k():
    s = pd.Series([100, 101, 102])
    with pytest.raises(ValueError, match="smooth_k"):
        compute_stochastic(s, s, s, smooth_k=0)


# ---------------------------------------------------------------------------
# Short series / edge cases
# ---------------------------------------------------------------------------


def test_stochastic_short_series():
    """When data is shorter than k_period, result should be all NaN."""
    high = pd.Series([101, 102, 103])
    low = pd.Series([99, 98, 97])
    close = pd.Series([100, 101, 100])
    result = compute_stochastic(high, low, close, k_period=14)
    assert result.shape == (3, 2)
    assert result["pctK"].isna().all()
    assert result["pctD"].isna().all()


def test_stochastic_constant_prices():
    """When all prices are identical, denominator is zero → NaN (no crash)."""
    n = 30
    flat = pd.Series([50.0] * n)
    result = compute_stochastic(flat, flat, flat, k_period=14)
    assert len(result) == n
    # All values should be NaN (division by zero handled gracefully)
    assert result["pctK"].isna().all()


# ---------------------------------------------------------------------------
# Normal operation
# ---------------------------------------------------------------------------


def test_stochastic_output_shape_and_columns():
    np.random.seed(0)
    n = 50
    close = pd.Series(100 + np.cumsum(np.random.randn(n) * 0.5))
    high = close + np.abs(np.random.randn(n) * 0.3)
    low = close - np.abs(np.random.randn(n) * 0.3)
    result = compute_stochastic(high, low, close)
    assert list(result.columns) == ["pctK", "pctD"]
    assert len(result) == n


def test_stochastic_values_in_range():
    """Valid %K and %D values must be in [0, 100]."""
    np.random.seed(1)
    n = 100
    close = pd.Series(50 + np.cumsum(np.random.randn(n) * 1.0))
    high = close + np.abs(np.random.randn(n))
    low = close - np.abs(np.random.randn(n))
    result = compute_stochastic(high, low, close, k_period=14, d_period=3, smooth_k=3)

    valid_k = result["pctK"].dropna()
    valid_d = result["pctD"].dropna()

    assert (valid_k >= 0).all() and (valid_k <= 100).all()
    assert (valid_d >= 0).all() and (valid_d <= 100).all()


def test_stochastic_d_lags_k():
    """%D should have more leading NaN values than %K (it's a further smoothing)."""
    np.random.seed(2)
    n = 60
    close = pd.Series(100 + np.cumsum(np.random.randn(n) * 0.3))
    high = close + 0.5
    low = close - 0.5
    result = compute_stochastic(high, low, close, k_period=14, d_period=3, smooth_k=3)

    first_valid_k = result["pctK"].first_valid_index()
    first_valid_d = result["pctD"].first_valid_index()
    assert first_valid_d > first_valid_k


def test_stochastic_fast_vs_slow():
    """smooth_k=1 (fast) should produce values earlier than smooth_k=3 (slow)."""
    np.random.seed(3)
    n = 40
    close = pd.Series(100 + np.cumsum(np.random.randn(n) * 0.5))
    high = close + 0.5
    low = close - 0.5

    fast = compute_stochastic(high, low, close, k_period=14, d_period=3, smooth_k=1)
    slow = compute_stochastic(high, low, close, k_period=14, d_period=3, smooth_k=3)

    fast_nans = fast["pctK"].isna().sum()
    slow_nans = slow["pctK"].isna().sum()
    assert fast_nans < slow_nans


def test_stochastic_preserves_index():
    """Result index should match input index."""
    idx = pd.date_range("2024-01-01", periods=30, freq="D")
    close = pd.Series(range(30), index=idx, dtype=float)
    high = close + 1
    low = close - 1
    result = compute_stochastic(high, low, close, k_period=5, d_period=3, smooth_k=1)
    assert (result.index == idx).all()
