"""The cache must not hand back bars outside the window that was requested.

Before this, fetch_ohlc's cache fast-path returned the stored frame whole and
before any validation, so asking for a historical window could yield later
bars -- which silently contaminates any point-in-time analysis.
"""

import pandas as pd
import pytest

from stockcharts.data.fetch import _lookback_start, _window_slice, fetch_ohlc


def _frame(start="2015-01-01", periods=2000):
    idx = pd.bdate_range(start, periods=periods)
    return pd.DataFrame(
        {
            "Open": 100.0,
            "High": 101.0,
            "Low": 99.0,
            "Close": 100.0,
            "Volume": 1_000_000,
        },
        index=idx,
    )


# --- _window_slice ----------------------------------------------------------


def test_slice_honours_both_bounds():
    out = _window_slice(_frame(), None, "2016-01-01", "2016-06-30")

    assert out.index.min() >= pd.Timestamp("2016-01-01")
    assert out.index.max() <= pd.Timestamp("2016-06-30")


def test_slice_honours_end_alone():
    # The whole point: an "as of" request with no start must still truncate.
    out = _window_slice(_frame(), None, None, "2016-06-30")

    assert out.index.max() <= pd.Timestamp("2016-06-30")
    assert len(out) < 2000


def test_slice_honours_start_alone():
    out = _window_slice(_frame(), None, "2020-01-01", None)

    assert out.index.min() >= pd.Timestamp("2020-01-01")


def test_slice_honours_lookback_when_no_dates():
    full = _frame()

    out = _window_slice(full, "1y", None, None)

    assert len(out) < len(full)
    assert out.index.max() == full.index.max()


def test_max_and_none_lookback_do_not_truncate():
    full = _frame()

    assert len(_window_slice(full, "max", None, None)) == len(full)
    assert len(_window_slice(full, None, None, None)) == len(full)


def test_explicit_dates_win_over_lookback():
    out = _window_slice(_frame(), "1y", "2016-01-01", "2016-03-31")

    assert out.index.max() <= pd.Timestamp("2016-03-31")


def test_slice_of_empty_frame_is_empty():
    assert _window_slice(pd.DataFrame(), "1y", None, None).empty


@pytest.mark.parametrize(
    ("lookback", "expect_cutoff"),
    [("max", False), (None, False), ("1y", True), ("5y", True), ("ytd", True), ("nonsense", False)],
)
def test_lookback_start_cutoffs(lookback, expect_cutoff):
    cutoff = _lookback_start(lookback, pd.Timestamp("2026-06-30"))

    assert (cutoff is not None) is expect_cutoff


def test_ytd_cuts_at_january_first():
    assert _lookback_start("ytd", pd.Timestamp("2026-06-30")) == pd.Timestamp("2026-01-01")


# --- end to end through the cache ------------------------------------------


def test_fresh_cache_is_sliced_to_the_requested_window(monkeypatch, tmp_path):
    """A fresh cache must be trimmed, not returned whole."""
    cached = _frame()
    monkeypatch.setattr("stockcharts.data.fetch.load_cached", lambda *a, **k: cached)
    monkeypatch.setattr("stockcharts.data.fetch._is_cache_fresh", lambda *a, **k: True)

    out = fetch_ohlc("AAPL", start="2016-01-01", end="2016-06-30")

    assert not out.empty
    assert out.index.max() <= pd.Timestamp("2016-06-30")


def test_fresh_cache_does_not_leak_bars_after_end(monkeypatch):
    """The leak this fix closes: no bar later than the requested end."""
    cached = _frame()
    monkeypatch.setattr("stockcharts.data.fetch.load_cached", lambda *a, **k: cached)
    monkeypatch.setattr("stockcharts.data.fetch._is_cache_fresh", lambda *a, **k: True)

    out = fetch_ohlc("AAPL", end="2016-06-30")

    assert out.index.max() <= pd.Timestamp("2016-06-30")
    assert len(out) < len(cached)


def test_fresh_cache_respects_lookback(monkeypatch):
    cached = _frame()
    monkeypatch.setattr("stockcharts.data.fetch.load_cached", lambda *a, **k: cached)
    monkeypatch.setattr("stockcharts.data.fetch._is_cache_fresh", lambda *a, **k: True)

    out = fetch_ohlc("AAPL", lookback="1y")

    assert len(out) < len(cached)


def test_validation_runs_before_the_cache(monkeypatch):
    """A warm cache must not be able to mask an invalid parameter."""
    monkeypatch.setattr("stockcharts.data.fetch.load_cached", lambda *a, **k: _frame())
    monkeypatch.setattr("stockcharts.data.fetch._is_cache_fresh", lambda *a, **k: True)

    with pytest.raises(ValueError, match="Unsupported lookback"):
        fetch_ohlc("AAPL", lookback="7y")

    with pytest.raises(ValueError, match="Unsupported interval"):
        fetch_ohlc("AAPL", interval="1h")


def test_end_alone_is_forwarded_to_the_downloader(monkeypatch):
    """end-only used to be dropped, leaving period=None."""
    from stockcharts.data.fetch import _validate_and_build_download_kwargs

    kwargs = _validate_and_build_download_kwargs(
        interval="1d", lookback=None, start=None, end="2024-06-30", auto_adjust=False
    )

    assert kwargs.get("end") == "2024-06-30"
    assert "period" not in kwargs


def test_start_alone_is_forwarded_to_the_downloader():
    from stockcharts.data.fetch import _validate_and_build_download_kwargs

    kwargs = _validate_and_build_download_kwargs(
        interval="1d", lookback=None, start="2024-01-01", end=None, auto_adjust=False
    )

    assert kwargs.get("start") == "2024-01-01"
    assert "period" not in kwargs
