import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import plotly.graph_objects as go

from stockcharts.charts.spans import (
    REGIME_SPAN_COLORS,
    label_runs,
    shade_spans_mpl,
    shade_spans_plotly,
)


def _series(values, start="2026-01-01"):
    idx = pd.date_range(start, periods=len(values), freq="D")
    return pd.Series(values, index=idx)


# --- label_runs -------------------------------------------------------------


def test_single_run():
    spans = label_runs(_series(["bull"] * 5))

    assert len(spans) == 1
    assert spans[0][0] == pd.Timestamp("2026-01-01")
    assert spans[0][2] == "bull"


def test_alternating_runs_are_merged_not_per_bar():
    spans = label_runs(_series(["bull"] * 3 + ["bear"] * 4 + ["bull"] * 2))

    # Three runs, not nine bars -- this is the whole point of the primitive.
    assert [s[2] for s in spans] == ["bull", "bear", "bull"]
    assert spans[0][0] == pd.Timestamp("2026-01-01")
    assert spans[1][0] == pd.Timestamp("2026-01-04")
    assert spans[2][0] == pd.Timestamp("2026-01-08")


def test_spans_tile_with_no_gap_or_overlap():
    spans = label_runs(_series(["bull"] * 3 + ["bear"] * 3 + ["sideways"] * 3))

    for earlier, later in zip(spans, spans[1:], strict=False):
        assert earlier[1] == later[0]


def test_final_span_extends_past_last_bar():
    labels = _series(["bull"] * 3 + ["bear"] * 3)

    extended = label_runs(labels, extend_to_end=True)
    plain = label_runs(labels, extend_to_end=False)

    # The last bar must be covered; this is the off-by-one that leaves the
    # final bar unshaded in the existing per-bar beta loop.
    assert extended[-1][1] > labels.index[-1]
    assert plain[-1][1] == labels.index[-1]


def test_leading_nan_is_dropped():
    labels = _series([None, None, "bull", "bull", "bear"])

    spans = label_runs(labels)

    assert [s[2] for s in spans] == ["bull", "bear"]
    assert spans[0][0] == pd.Timestamp("2026-01-03")


def test_empty_and_all_nan_return_no_spans():
    assert label_runs(pd.Series(dtype=object)) == []
    assert label_runs(_series([None, None, None])) == []


def test_non_datetime_index_does_not_crash():
    labels = pd.Series(["bull", "bull", "bear"], index=[0, 1, 2])

    spans = label_runs(labels)

    assert [s[2] for s in spans] == ["bull", "bear"]


def test_single_bar_series():
    spans = label_runs(_series(["bull"]))

    assert len(spans) == 1
    assert spans[0][2] == "bull"


# --- matplotlib renderer ----------------------------------------------------


def test_shade_spans_mpl_draws_one_patch_per_span():
    fig, ax = plt.subplots()
    spans = label_runs(_series(["bull"] * 3 + ["bear"] * 3))

    before = len(ax.patches)
    drawn = shade_spans_mpl(ax, spans)

    assert drawn == 2
    assert len(ax.patches) == before + 2
    plt.close(fig)


def test_shade_spans_mpl_skips_unknown_labels():
    fig, ax = plt.subplots()

    drawn = shade_spans_mpl(
        ax, [(pd.Timestamp("2026-01-01"), pd.Timestamp("2026-01-02"), "not-a-regime")]
    )

    # A typo shows up as a missing band, never as a wrongly coloured one.
    assert drawn == 0
    assert len(ax.patches) == 0
    plt.close(fig)


def test_shade_spans_mpl_legend_labels_each_regime_once():
    fig, ax = plt.subplots()
    spans = label_runs(_series(["bull"] * 2 + ["bear"] * 2 + ["bull"] * 2))

    shade_spans_mpl(ax, spans, legend=True)
    handles, labels = ax.get_legend_handles_labels()

    assert sorted(labels) == ["bear", "bull"]
    plt.close(fig)


# --- Plotly renderer --------------------------------------------------------


def test_shade_spans_plotly_adds_one_shape_per_span():
    fig = go.Figure()
    spans = label_runs(_series(["bull"] * 3 + ["bear"] * 3 + ["bull"] * 2))

    drawn = shade_spans_plotly(fig, spans)

    assert drawn == 3
    assert len(fig.layout.shapes) == 3


def test_shade_spans_plotly_puts_bands_below_traces():
    fig = go.Figure()

    shade_spans_plotly(fig, label_runs(_series(["bull"] * 3)))

    assert all(shape.layer == "below" for shape in fig.layout.shapes)


def test_shade_spans_plotly_skips_unknown_labels():
    fig = go.Figure()

    drawn = shade_spans_plotly(
        fig, [(pd.Timestamp("2026-01-01"), pd.Timestamp("2026-01-02"), "bogus")]
    )

    assert drawn == 0
    assert len(fig.layout.shapes) == 0


def test_colour_map_covers_every_regime_label():
    for label in ("bull", "bear", "sideways", "insufficient-data"):
        assert label in REGIME_SPAN_COLORS
