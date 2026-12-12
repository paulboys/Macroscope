"""Dash web application for StockCharts screener dashboard.

Provides a single-page browser app where users can:
- Select a screening method (Heiken Ashi, RSI Divergence, Beta Regime, RSI Percentile)
- Configure parameters (batch size, lookback, period, price/volume filters, direction)
- Run scans and view results in a sortable/filterable table
- Click any row to load a TradingView-style interactive chart

Usage:
    stockcharts-app                 # starts on http://localhost:8050
    stockcharts-app --port 8080     # custom port
    stockcharts-app --no-browser    # don't auto-open browser
"""

from __future__ import annotations

import argparse
import os
import threading
import webbrowser
from dataclasses import asdict
from typing import Any, Literal, cast

import diskcache
import pandas as pd
from dash import (
    Dash,
    DiskcacheManager,
    Input,
    Output,
    State,
    dash_table,
    dcc,
    html,
)

from stockcharts.charts.heiken_ashi import heiken_ashi
from stockcharts.charts.interactive import (
    build_interactive_figure,
    get_interactive_config,
    get_post_script,
)
from stockcharts.data.cache import cache_stats, clear_cache
from stockcharts.data.fetch import fetch_ohlc
from stockcharts.data.warmer import start_warmer, warmer_status

# Dash builds dash_table.DataTable dynamically, so type checkers disagree on whether
# it exists; going through an untyped alias keeps every mypy version happy.
_dash_table: Any = dash_table

# Background callback manager (uses a local disk cache for task state)
_bg_cache = diskcache.Cache(os.path.join(os.path.dirname(__file__), ".bg_cache"))
background_manager = DiskcacheManager(_bg_cache)

# ---------------------------------------------------------------------------
# Dark theme (shared with the macro dashboard)
# ---------------------------------------------------------------------------
from stockcharts.theme import (  # noqa: E402
    ACCENT,
    BG,
    CARD_BG,
    DROPDOWN_STYLE,
    GREEN,
    INPUT_STYLE,
    MUTED,
    RED,
    TEXT,
    _card,
    _label,
)

# ---------------------------------------------------------------------------
# Layout helpers
# ---------------------------------------------------------------------------

METHODS = [
    {"label": "Heiken Ashi Reversals", "value": "ha"},
    {"label": "RSI Divergence", "value": "rsi_div"},
    {"label": "Beta Regime", "value": "beta"},
    {"label": "RSI Historic Percentile", "value": "rsi_pct"},
]

LOOKBACK_OPTIONS = [
    {"label": "1 Month", "value": "1mo"},
    {"label": "3 Months", "value": "3mo"},
    {"label": "6 Months", "value": "6mo"},
    {"label": "1 Year", "value": "1y"},
    {"label": "2 Years", "value": "2y"},
    {"label": "5 Years", "value": "5y"},
    {"label": "10 Years", "value": "10y"},
    {"label": "Max", "value": "max"},
]

PERIOD_OPTIONS = [
    {"label": "Daily", "value": "1d"},
    {"label": "Weekly", "value": "1wk"},
    {"label": "Monthly", "value": "1mo"},
]

DIRECTION_OPTIONS = [
    {"label": "All", "value": "all"},
    {"label": "Bullish / Green / Risk-On", "value": "bull"},
    {"label": "Bearish / Red / Risk-Off", "value": "bear"},
]


def build_layout() -> html.Div:
    """Return the full Dash layout."""
    sidebar = html.Div(
        [
            html.H2(
                "📊 StockCharts",
                style={"color": GREEN, "margin": "0 0 4px 0", "fontSize": "22px"},
            ),
            html.P(
                "Screener Dashboard",
                style={"color": MUTED, "margin": "0 0 20px 0", "fontSize": "13px"},
            ),
            # Method selector
            _card(
                [
                    _label("Screening Method"),
                    dcc.Dropdown(
                        id="method",
                        options=METHODS,
                        value="ha",
                        clearable=False,
                        style=DROPDOWN_STYLE,
                    ),
                ]
            ),
            # Common parameters
            _card(
                [
                    _label("Lookback Period"),
                    dcc.Dropdown(
                        id="lookback",
                        options=LOOKBACK_OPTIONS,
                        value="3mo",
                        clearable=False,
                        style=DROPDOWN_STYLE,
                    ),
                    _label("Aggregation"),
                    dcc.Dropdown(
                        id="period",
                        options=PERIOD_OPTIONS,
                        value="1d",
                        clearable=False,
                        style=DROPDOWN_STYLE,
                    ),
                    _label("Direction"),
                    dcc.Dropdown(
                        id="direction",
                        options=DIRECTION_OPTIONS,
                        value="all",
                        clearable=False,
                        style=DROPDOWN_STYLE,
                    ),
                ]
            ),
            # Filters
            _card(
                [
                    _label("Min Price ($)"),
                    dcc.Input(
                        id="min-price",
                        type="number",
                        value=5,
                        min=0,
                        step=1,
                        style=INPUT_STYLE,
                    ),
                    _label("Min Avg Volume"),
                    dcc.Input(
                        id="min-volume",
                        type="number",
                        value=500000,
                        min=0,
                        step=100000,
                        style=INPUT_STYLE,
                    ),
                    _label("Batch Size"),
                    dcc.Input(
                        id="batch-size",
                        type="number",
                        value=50,
                        min=1,
                        max=200,
                        step=10,
                        style=INPUT_STYLE,
                    ),
                    _label("Ticker Limit (0 = all)"),
                    dcc.Input(
                        id="ticker-limit",
                        type="number",
                        value=100,
                        min=0,
                        step=50,
                        style=INPUT_STYLE,
                    ),
                    _label("Asset Type"),
                    dcc.Dropdown(
                        id="asset-type",
                        options=[
                            {"label": "Equities", "value": "equity"},
                            {"label": "ETFs", "value": "etf"},
                        ],
                        value="equity",
                        clearable=False,
                        style=DROPDOWN_STYLE,
                    ),
                ]
            ),
            # Method-specific: HA
            html.Div(
                id="ha-options",
                children=_card(
                    [
                        _label("HA Options"),
                        dcc.Checklist(
                            id="ha-changed-only",
                            options=[{"label": " Changed Only (reversal)", "value": "yes"}],
                            value=[],
                            style={"color": TEXT, "fontSize": "13px"},
                        ),
                    ]
                ),
            ),
            # Method-specific: RSI divergence
            html.Div(
                id="rsi-div-options",
                style={"display": "none"},
                children=_card(
                    [
                        _label("RSI Period"),
                        dcc.Input(
                            id="rsi-period", type="number", value=14, min=2, style=INPUT_STYLE
                        ),
                        _label("Swing Window"),
                        dcc.Input(
                            id="swing-window", type="number", value=5, min=2, style=INPUT_STYLE
                        ),
                    ]
                ),
            ),
            # Method-specific: Beta regime
            html.Div(
                id="beta-options",
                style={"display": "none"},
                children=_card(
                    [
                        _label("Benchmark Ticker"),
                        dcc.Input(id="benchmark", type="text", value="SPY", style=INPUT_STYLE),
                        _label("MA Period"),
                        dcc.Input(
                            id="ma-period", type="number", value=200, min=10, style=INPUT_STYLE
                        ),
                    ]
                ),
            ),
            # Method-specific: RSI percentile
            html.Div(
                id="rsi-pct-options",
                style={"display": "none"},
                children=_card(
                    [
                        _label("RSI Period"),
                        dcc.Input(
                            id="rsi-pct-period", type="number", value=14, min=2, style=INPUT_STYLE
                        ),
                        _label("Extremity % (show bottom & top N%)"),
                        dcc.Input(
                            id="max-percentile",
                            type="number",
                            value=15,
                            min=0,
                            max=100,
                            style=INPUT_STYLE,
                        ),
                    ]
                ),
            ),
            # Run button
            html.Button(
                "▶  Run Screen",
                id="run-btn",
                n_clicks=0,
                style={
                    "width": "100%",
                    "padding": "12px",
                    "backgroundColor": ACCENT,
                    "color": "white",
                    "border": "none",
                    "borderRadius": "6px",
                    "fontSize": "15px",
                    "fontWeight": "bold",
                    "cursor": "pointer",
                    "marginTop": "8px",
                },
            ),
            html.Button(
                "✖  Cancel",
                id="cancel-btn",
                n_clicks=0,
                style={
                    "width": "100%",
                    "padding": "8px",
                    "backgroundColor": "#363a45",
                    "color": RED,
                    "border": "none",
                    "borderRadius": "4px",
                    "fontSize": "12px",
                    "cursor": "pointer",
                    "marginTop": "4px",
                    "display": "none",
                },
            ),
            # Progress bar for background screening
            html.Div(
                html.Div(
                    id="screen-progress-bar",
                    style={
                        "height": "100%",
                        "width": "0%",
                        "backgroundColor": ACCENT,
                        "borderRadius": "3px",
                        "transition": "width 0.3s ease",
                    },
                ),
                id="screen-progress-container",
                style={
                    "height": "6px",
                    "backgroundColor": "#2a2e39",
                    "borderRadius": "3px",
                    "marginTop": "6px",
                    "display": "none",
                },
            ),
            # Status
            html.Div(id="status", style={"color": MUTED, "fontSize": "12px", "marginTop": "10px"}),
            # Chart-specific controls (independent of screener)
            html.Hr(style={"borderColor": "#363a45", "margin": "16px 0 12px 0"}),
            _card(
                [
                    html.Div(
                        "📈 Chart Settings",
                        style={
                            "color": GREEN,
                            "fontSize": "14px",
                            "fontWeight": "bold",
                            "marginBottom": "8px",
                        },
                    ),
                    _label("Chart Interval"),
                    dcc.Dropdown(
                        id="chart-interval",
                        options=[
                            {"label": "Daily", "value": "1d"},
                            {"label": "Weekly", "value": "1wk"},
                        ],
                        value="1d",
                        clearable=False,
                        style=DROPDOWN_STYLE,
                    ),
                    _label("Chart Lookback"),
                    dcc.Dropdown(
                        id="chart-lookback",
                        options=[
                            {"label": "1 Month", "value": "1mo"},
                            {"label": "3 Months", "value": "3mo"},
                            {"label": "6 Months", "value": "6mo"},
                            {"label": "1 Year", "value": "1y"},
                            {"label": "2 Years", "value": "2y"},
                            {"label": "5 Years", "value": "5y"},
                            {"label": "Max", "value": "max"},
                        ],
                        value="1y",
                        clearable=False,
                        style=DROPDOWN_STYLE,
                    ),
                    _label("Candle Type"),
                    dcc.Dropdown(
                        id="candle-type",
                        options=[
                            {"label": "Normal (OHLC)", "value": "normal"},
                            {"label": "Heiken Ashi", "value": "ha"},
                        ],
                        value="normal",
                        clearable=False,
                        style=DROPDOWN_STYLE,
                    ),
                    dcc.Checklist(
                        id="vol-profile",
                        options=[{"label": " Volume Profile", "value": "on"}],
                        value=[],
                        style={"color": TEXT, "fontSize": "13px", "marginTop": "8px"},
                    ),
                    dcc.Checklist(
                        id="stoch-toggle",
                        options=[{"label": " Stochastic Oscillator", "value": "on"}],
                        value=[],
                        style={"color": TEXT, "fontSize": "13px", "marginTop": "4px"},
                    ),
                    # Stochastic parameters (shown inline, compact)
                    html.Div(
                        id="stoch-params",
                        children=[
                            html.Div(
                                [
                                    html.Div(
                                        [
                                            _label("%K Period"),
                                            dcc.Input(
                                                id="stoch-k",
                                                type="number",
                                                value=14,
                                                min=2,
                                                max=50,
                                                step=1,
                                                style={**INPUT_STYLE, "width": "60px"},
                                            ),
                                        ],
                                        style={"display": "inline-block", "marginRight": "8px"},
                                    ),
                                    html.Div(
                                        [
                                            _label("%D Period"),
                                            dcc.Input(
                                                id="stoch-d",
                                                type="number",
                                                value=3,
                                                min=1,
                                                max=20,
                                                step=1,
                                                style={**INPUT_STYLE, "width": "60px"},
                                            ),
                                        ],
                                        style={"display": "inline-block", "marginRight": "8px"},
                                    ),
                                    html.Div(
                                        [
                                            _label("Smooth K"),
                                            dcc.Input(
                                                id="stoch-smooth",
                                                type="number",
                                                value=3,
                                                min=1,
                                                max=20,
                                                step=1,
                                                style={**INPUT_STYLE, "width": "60px"},
                                            ),
                                        ],
                                        style={"display": "inline-block"},
                                    ),
                                ],
                                style={"marginTop": "6px"},
                            ),
                        ],
                        style={"display": "none"},  # hidden until toggle is checked
                    ),
                ]
            ),
            # Hidden stores
            dcc.Store(id="chart-html-store", data=""),
            dcc.Store(id="screen-results-store", data=None),
            # Cache management
            html.Hr(style={"borderColor": "#363a45", "margin": "16px 0 12px 0"}),
            _card(
                [
                    html.Div(
                        "💾 Cache",
                        style={
                            "color": GREEN,
                            "fontSize": "14px",
                            "fontWeight": "bold",
                            "marginBottom": "8px",
                        },
                    ),
                    html.Div(
                        id="cache-status",
                        style={"color": MUTED, "fontSize": "12px", "marginBottom": "4px"},
                    ),
                    html.Div(
                        id="warmer-status",
                        style={"color": MUTED, "fontSize": "11px", "marginBottom": "8px"},
                    ),
                    html.Button(
                        "🗑️  Clear Cache",
                        id="clear-cache-btn",
                        n_clicks=0,
                        style={
                            "width": "100%",
                            "padding": "6px",
                            "backgroundColor": "#363a45",
                            "color": TEXT,
                            "border": "none",
                            "borderRadius": "4px",
                            "fontSize": "12px",
                            "cursor": "pointer",
                        },
                    ),
                ]
            ),
            # Disclaimer
            html.P(
                "Educational tool — not financial advice.",
                style={
                    "color": "#555",
                    "fontSize": "10px",
                    "marginTop": "20px",
                    "textAlign": "center",
                },
            ),
        ],
        style={
            "width": "300px",
            "minWidth": "300px",
            "backgroundColor": CARD_BG,
            "padding": "20px",
            "height": "100vh",
            "overflowY": "auto",
            "borderRight": "1px solid #363a45",
        },
    )

    main_panel = html.Div(
        [
            # Chart area
            html.Div(
                id="chart-container",
                children=[
                    html.Div(
                        "Run a screen, then click a row to view the chart.",
                        style={
                            "color": MUTED,
                            "textAlign": "center",
                            "padding": "80px 20px",
                            "fontSize": "16px",
                        },
                    ),
                ],
                style={
                    "backgroundColor": BG,
                    "borderRadius": "6px",
                    "marginBottom": "12px",
                    "minHeight": "450px",
                },
            ),
            # Results table (wrapped in Loading spinner)
            dcc.Loading(
                id="loading-results",
                type="default",
                color=ACCENT,
                children=[
                    html.Div(
                        id="table-container",
                        children=[
                            _dash_table.DataTable(
                                id="results-table",
                                columns=[],
                                data=[],
                                page_size=20,
                                sort_action="native",
                                filter_action="native",
                                row_selectable="single",
                                style_table={"overflowX": "auto"},
                                style_header={
                                    "backgroundColor": CARD_BG,
                                    "color": TEXT,
                                    "fontWeight": "bold",
                                    "border": "1px solid #363a45",
                                },
                                style_data={
                                    "backgroundColor": BG,
                                    "color": TEXT,
                                    "border": "1px solid #1e222d",
                                },
                                style_cell={
                                    "fontSize": "13px",
                                    "padding": "8px 12px",
                                    "textAlign": "left",
                                },
                                style_data_conditional=[
                                    {
                                        "if": {"row_index": "odd"},
                                        "backgroundColor": "#191d28",
                                    },
                                    {
                                        "if": {"state": "selected"},
                                        "backgroundColor": "#2a3a5c",
                                        "border": f"1px solid {ACCENT}",
                                    },
                                ],
                                style_filter={
                                    "backgroundColor": "#2a2e39",
                                    "color": TEXT,
                                },
                            ),
                        ],
                        style={"backgroundColor": BG, "borderRadius": "6px", "padding": "8px"},
                    ),
                ],
            ),
        ],
        style={
            "flex": "1",
            "padding": "16px",
            "overflowY": "auto",
            "height": "100vh",
        },
    )

    return html.Div(
        [sidebar, main_panel],
        style={
            "display": "flex",
            "backgroundColor": BG,
            "fontFamily": "'Segoe UI', -apple-system, sans-serif",
            "margin": "0",
            "padding": "0",
            "height": "100vh",
            "overflow": "hidden",
        },
    )


# ---------------------------------------------------------------------------
# Screener runners
# ---------------------------------------------------------------------------


def _run_ha_screen(
    lookback: str,
    period: str,
    direction: str,
    min_price: float | None,
    min_volume: float | None,
    batch_size: int,
    ticker_limit: int | None,
    changed_only: bool,
    asset_type: str = "equity",
) -> pd.DataFrame:
    from stockcharts.screener.nasdaq import get_nasdaq_tickers
    from stockcharts.screener.screener import screen_nasdaq

    color_filter = cast(
        'Literal["green", "red", "all"]',
        {"bull": "green", "bear": "red"}.get(direction, "all"),
    )
    limit = ticker_limit if ticker_limit and ticker_limit > 0 else None
    ticker_filter = get_nasdaq_tickers(limit=limit, asset_type=asset_type)
    results = screen_nasdaq(
        color_filter=color_filter,
        period=period,
        lookback=lookback,
        changed_only=changed_only,
        min_volume=min_volume or 0,
        min_price=min_price,
        ticker_filter=ticker_filter,
        batch_size=batch_size,
        verbose=False,
    )
    if not results:
        return pd.DataFrame()
    return pd.DataFrame([asdict(r) for r in results])


def _run_rsi_div_screen(
    lookback: str,
    period: str,
    direction: str,
    min_price: float | None,
    min_volume: float | None,
    batch_size: int,
    ticker_limit: int | None,
    rsi_period: int,
    swing_window: int,
    asset_type: str = "equity",
) -> pd.DataFrame:
    from stockcharts.screener.nasdaq import get_nasdaq_tickers
    from stockcharts.screener.rsi_divergence import screen_rsi_divergence

    div_type = {"bull": "bullish", "bear": "bearish"}.get(direction, "all")
    limit = ticker_limit if ticker_limit and ticker_limit > 0 else None
    tickers = get_nasdaq_tickers(limit=limit, asset_type=asset_type)

    results = screen_rsi_divergence(
        tickers=tickers,
        period=lookback,
        interval=period,
        rsi_period=rsi_period,
        divergence_type=div_type,
        min_price=min_price,
        min_volume=min_volume,
        swing_window=swing_window,
        batch_size=batch_size,
        verbose=False,
    )
    if not results:
        return pd.DataFrame()
    rows = []
    for r in results:
        d = asdict(r)
        # Drop complex tuple fields for table display
        d.pop("bullish_indices", None)
        d.pop("bearish_indices", None)
        rows.append(d)
    return pd.DataFrame(rows)


def _run_beta_screen(
    lookback: str,
    period: str,
    direction: str,
    min_price: float | None,
    min_volume: float | None,
    batch_size: int,
    ticker_limit: int | None,
    benchmark: str,
    ma_period: int,
    asset_type: str = "equity",
) -> pd.DataFrame:
    from stockcharts.screener.beta_regime import screen_beta_regime
    from stockcharts.screener.nasdaq import get_nasdaq_tickers

    regime_filter = cast(
        'Literal["risk-on", "risk-off", "all"]',
        {"bull": "risk-on", "bear": "risk-off"}.get(direction, "all"),
    )
    limit = ticker_limit if ticker_limit and ticker_limit > 0 else None
    tickers = get_nasdaq_tickers(limit=limit, asset_type=asset_type)

    results = screen_beta_regime(
        tickers=tickers,
        benchmark=benchmark,
        interval=period,
        ma_period=ma_period,
        regime_filter=regime_filter,
        min_price=min_price,
        min_volume=min_volume,
        lookback=lookback,
        batch_size=batch_size,
        verbose=False,
    )
    if not results:
        return pd.DataFrame()
    return pd.DataFrame([asdict(r) for r in results])


def _run_rsi_pct_screen(
    lookback: str,
    period: str,
    direction: str,
    min_price: float | None,
    min_volume: float | None,
    batch_size: int,
    ticker_limit: int | None,
    rsi_period: int,
    max_percentile: float | None,
    asset_type: str = "equity",
) -> pd.DataFrame:
    from stockcharts.screener.nasdaq import get_nasdaq_tickers
    from stockcharts.screener.rsi_percentile import screen_rsi_percentile

    limit = ticker_limit if ticker_limit and ticker_limit > 0 else None
    tickers = get_nasdaq_tickers(limit=limit, asset_type=asset_type)

    threshold = max_percentile if max_percentile is not None else 15

    if direction == "bull":
        # Oversold only: percentile ≤ threshold
        results = screen_rsi_percentile(
            tickers=tickers,
            interval=period,
            lookback=lookback,
            rsi_period=rsi_period,
            min_price=min_price,
            min_volume=min_volume,
            max_percentile=threshold,
            min_percentile=None,
            signal_filter="oversold",
            batch_size=batch_size,
            verbose=False,
        )
    elif direction == "bear":
        # Overbought only: percentile ≥ (100 - threshold)
        results = screen_rsi_percentile(
            tickers=tickers,
            interval=period,
            lookback=lookback,
            rsi_period=rsi_period,
            min_price=min_price,
            min_volume=min_volume,
            max_percentile=None,
            min_percentile=100 - threshold,
            signal_filter="overbought",
            batch_size=batch_size,
            verbose=False,
        )
    else:
        # Both extremes: percentile ≤ threshold OR percentile ≥ (100 - threshold)
        results = screen_rsi_percentile(
            tickers=tickers,
            interval=period,
            lookback=lookback,
            rsi_period=rsi_period,
            min_price=min_price,
            min_volume=min_volume,
            max_percentile=None,
            min_percentile=None,
            signal_filter="all",
            batch_size=batch_size,
            verbose=False,
        )
        upper = 100 - threshold
        results = [r for r in results if r.rsi_percentile <= threshold or r.rsi_percentile >= upper]

    if not results:
        return pd.DataFrame()
    return pd.DataFrame([asdict(r) for r in results])


# ---------------------------------------------------------------------------
# App factory
# ---------------------------------------------------------------------------


def create_app() -> Dash:
    """Create and configure the Dash application."""
    app = Dash(
        __name__,
        title="StockCharts Dashboard",
        suppress_callback_exceptions=True,
    )
    app.layout = build_layout()

    # --- Show/hide method-specific options ---
    @app.callback(
        Output("ha-options", "style"),
        Output("rsi-div-options", "style"),
        Output("beta-options", "style"),
        Output("rsi-pct-options", "style"),
        Input("method", "value"),
    )
    def toggle_method_options(method: str) -> tuple:  # noqa: ANN202
        show = {"display": "block"}
        hide = {"display": "none"}
        return (
            show if method == "ha" else hide,
            show if method == "rsi_div" else hide,
            show if method == "beta" else hide,
            show if method == "rsi_pct" else hide,
        )

    # --- Show/hide stochastic parameter inputs ---
    @app.callback(
        Output("stoch-params", "style"),
        Input("stoch-toggle", "value"),
    )
    def toggle_stoch_params(stoch_val: list[str] | None) -> dict[str, str]:
        if "on" in (stoch_val or []):
            return {"display": "block"}
        return {"display": "none"}

    # --- Cache status (updates after screen runs or cache clear) ---
    @app.callback(
        Output("cache-status", "children"),
        Input("run-btn", "n_clicks"),
        Input("clear-cache-btn", "n_clicks"),
        prevent_initial_call=False,
    )
    def update_cache_status(run_clicks: int, clear_clicks: int) -> str:
        stats = cache_stats()
        if stats["files"] == 0:
            return "No cached data"
        return f"{stats['tickers']} tickers • {stats['size_mb']} MB"

    # --- Clear cache ---
    @app.callback(
        Output("cache-status", "children", allow_duplicate=True),
        Input("clear-cache-btn", "n_clicks"),
        prevent_initial_call=True,
    )
    def clear_cache_callback(n_clicks: int) -> str:
        if not n_clicks:
            from dash.exceptions import PreventUpdate

            raise PreventUpdate
        deleted = clear_cache()
        return f"Cleared {deleted} files"

    # --- Run screener (background callback — non-blocking) ---
    # Outputs go to a dcc.Store so the visible table is never wiped
    # mid-run.  A separate instant callback propagates the store to
    # the DataTable only when new results arrive.
    @app.callback(
        Output("screen-results-store", "data"),
        Output("status", "children"),
        Input("run-btn", "n_clicks"),
        State("method", "value"),
        State("lookback", "value"),
        State("period", "value"),
        State("direction", "value"),
        State("min-price", "value"),
        State("min-volume", "value"),
        State("batch-size", "value"),
        State("ticker-limit", "value"),
        State("asset-type", "value"),
        # HA-specific
        State("ha-changed-only", "value"),
        # RSI div
        State("rsi-period", "value"),
        State("swing-window", "value"),
        # Beta
        State("benchmark", "value"),
        State("ma-period", "value"),
        # RSI percentile
        State("rsi-pct-period", "value"),
        State("max-percentile", "value"),
        background=True,
        manager=background_manager,
        running=[
            # While running: show cancel button, hide run button, show progress bar
            (
                Output("run-btn", "style"),
                {"display": "none"},
                {
                    "width": "100%",
                    "padding": "12px",
                    "backgroundColor": ACCENT,
                    "color": "white",
                    "border": "none",
                    "borderRadius": "6px",
                    "fontSize": "15px",
                    "fontWeight": "bold",
                    "cursor": "pointer",
                    "marginTop": "8px",
                },
            ),
            (
                Output("cancel-btn", "style"),
                {
                    "width": "100%",
                    "padding": "8px",
                    "backgroundColor": "#363a45",
                    "color": RED,
                    "border": "none",
                    "borderRadius": "4px",
                    "fontSize": "12px",
                    "cursor": "pointer",
                    "marginTop": "4px",
                    "display": "block",
                },
                {"display": "none"},
            ),
            (
                Output("screen-progress-container", "style"),
                {
                    "height": "6px",
                    "backgroundColor": "#2a2e39",
                    "borderRadius": "3px",
                    "marginTop": "6px",
                    "display": "block",
                },
                {
                    "height": "6px",
                    "backgroundColor": "#2a2e39",
                    "borderRadius": "3px",
                    "marginTop": "6px",
                    "display": "none",
                },
            ),
            (Output("status", "children", allow_duplicate=True), "⏳ Screening in progress…", ""),
        ],
        cancel=[Input("cancel-btn", "n_clicks")],
        progress=[Output("screen-progress-bar", "style")],
        progress_default={
            "height": "100%",
            "width": "0%",
            "backgroundColor": ACCENT,
            "borderRadius": "3px",
            "transition": "width 0.3s ease",
        },
        prevent_initial_call=True,
    )
    def run_screen(  # noqa: ANN201
        set_progress: Any,
        n_clicks: Any,
        method: Any,
        lookback: Any,
        period: Any,
        direction: Any,
        min_price: Any,
        min_volume: Any,
        batch_size: Any,
        ticker_limit: Any,
        asset_type: Any,
        ha_changed: Any,
        rsi_period: Any,
        swing_window: Any,
        benchmark: Any,
        ma_period: Any,
        rsi_pct_period: Any,
        max_percentile: Any,
    ) -> tuple:
        from dash.exceptions import PreventUpdate

        # Helper to update the progress bar width
        def _progress(pct: int) -> None:
            set_progress(
                {
                    "height": "100%",
                    "width": f"{pct}%",
                    "backgroundColor": ACCENT,
                    "borderRadius": "3px",
                    "transition": "width 0.3s ease",
                }
            )

        if not n_clicks:
            raise PreventUpdate

        _progress(5)  # show immediate feedback

        try:
            _progress(10)
            if method == "ha":
                df = _run_ha_screen(
                    lookback,
                    period,
                    direction,
                    min_price,
                    min_volume,
                    batch_size or 50,
                    ticker_limit,
                    changed_only="yes" in (ha_changed or []),
                    asset_type=asset_type or "equity",
                )
            elif method == "rsi_div":
                df = _run_rsi_div_screen(
                    lookback,
                    period,
                    direction,
                    min_price,
                    min_volume,
                    batch_size or 50,
                    ticker_limit,
                    rsi_period or 14,
                    swing_window or 5,
                    asset_type=asset_type or "equity",
                )
            elif method == "beta":
                df = _run_beta_screen(
                    lookback,
                    period,
                    direction,
                    min_price,
                    min_volume,
                    batch_size or 50,
                    ticker_limit,
                    benchmark or "SPY",
                    ma_period or 200,
                    asset_type=asset_type or "equity",
                )
            elif method == "rsi_pct":
                df = _run_rsi_pct_screen(
                    lookback,
                    period,
                    direction,
                    min_price,
                    min_volume,
                    batch_size or 50,
                    ticker_limit,
                    rsi_pct_period or 14,
                    max_percentile,
                    asset_type=asset_type or "equity",
                )
            else:
                return None, "Unknown method."

            _progress(90)

            if df.empty:
                _progress(100)
                return None, "No results found. Try adjusting filters."

            # Round numeric columns for display
            for col in df.select_dtypes(include=["float64", "float32"]).columns:
                df[col] = df[col].round(2)

            columns = [{"name": c, "id": c} for c in df.columns]
            data = df.to_dict("records")
            _progress(100)
            return {"columns": columns, "data": data}, f"✅ {len(data)} results found."

        except Exception as e:
            return None, f"❌ Error: {e}"

    # --- Propagate screen results store → DataTable ---
    # This instant callback only fires when the store actually changes
    # (i.e. when the background job finishes with results).  The table
    # is never a direct output of the background callback, so it is
    # never wiped mid-run.
    @app.callback(
        Output("results-table", "columns"),
        Output("results-table", "data"),
        Input("screen-results-store", "data"),
        prevent_initial_call=True,
    )
    def update_table_from_store(store_data: dict[str, Any] | None) -> tuple:  # noqa: ANN201
        if not store_data:
            from dash.exceptions import PreventUpdate

            raise PreventUpdate
        return store_data["columns"], store_data["data"]

    # --- Chart on row click (or chart-settings change) ---
    @app.callback(
        Output("chart-container", "children"),
        Output("chart-html-store", "data"),
        Input("results-table", "selected_rows"),
        Input("chart-interval", "value"),
        Input("chart-lookback", "value"),
        Input("candle-type", "value"),
        Input("vol-profile", "value"),
        Input("stoch-toggle", "value"),
        Input("stoch-k", "value"),
        Input("stoch-d", "value"),
        Input("stoch-smooth", "value"),
        State("results-table", "data"),
        prevent_initial_call=True,
    )
    def show_chart(  # noqa: ANN201
        selected_rows: Any,
        chart_interval: Any,
        chart_lookback: Any,
        candle_type: Any,
        vol_profile: Any,
        stoch_toggle: Any,
        stoch_k: Any,
        stoch_d: Any,
        stoch_smooth: Any,
        table_data: Any,
    ) -> Any:
        if not selected_rows or not table_data:
            return html.Div(
                "Click a row to view chart.",
                style={"color": MUTED, "textAlign": "center", "padding": "80px"},
            ), ""

        row = table_data[selected_rows[0]]
        ticker = row.get("ticker") or row.get("Ticker") or ""
        if not ticker:
            return html.Div("No ticker found.", style={"color": RED, "padding": "40px"}), ""

        interval = chart_interval or "1d"
        lookback = chart_lookback or "1y"

        try:
            # Always fetch the full history so the user can pan/scroll
            # back beyond the visible window.
            data = fetch_ohlc(ticker, interval=interval, lookback="max")
            if data is None or data.empty:
                return html.Div(
                    f"No data for {ticker}.", style={"color": RED, "padding": "40px"}
                ), ""

            ha_data = heiken_ashi(data)
            ctype = candle_type or "normal"
            vp = "on" in (vol_profile or [])
            stoch_on = "on" in (stoch_toggle or [])
            fig = build_interactive_figure(
                ticker,
                ha_data,
                data,
                interval,
                candle_type=ctype,
                show_volume_profile=vp,
                lookback=lookback,
                show_stochastic=stoch_on,
                stoch_k=int(stoch_k or 14),
                stoch_d=int(stoch_d or 3),
                stoch_smooth=int(stoch_smooth or 3),
            )
            # Responsive: fill container, no fixed pixel size
            fig.update_layout(width=None, height=None, autosize=True)

            # Default-zoom the x-axis to the chart-lookback window.
            # The full dataset is still there — the user can pan left to
            # reveal earlier history.
            import pandas as pd  # noqa: F811 – already imported at module level

            _lookback_map = {
                "1mo": pd.DateOffset(months=1),
                "3mo": pd.DateOffset(months=3),
                "6mo": pd.DateOffset(months=6),
                "1y": pd.DateOffset(years=1),
                "2y": pd.DateOffset(years=2),
                "5y": pd.DateOffset(years=5),
            }
            offset = _lookback_map.get(lookback)
            if offset is not None and len(data) > 0:
                end_dt = data.index[-1]
                start_dt = end_dt - offset
                date_range = [start_dt.isoformat(), end_dt.isoformat()]
                # Scope to subplot axes only — leave xaxis3 (volume
                # profile overlay) untouched.
                fig.update_layout(
                    xaxis_range=date_range,
                    xaxis2_range=date_range,
                )
            # else "max" — show everything (Plotly autorange default)

            config = get_interactive_config()
            post_js = get_post_script(ticker, interval, candle_type=ctype)

            # Render as a self-contained HTML page inside an iframe.
            # This lets Plotly's post_script execute natively — the same
            # proven JS that works in standalone HTML files — with no
            # Dash clientside-callback workarounds needed.
            chart_html = fig.to_html(
                full_html=True,
                include_plotlyjs="cdn",
                config=config,
                post_script=[post_js],
            )

            # Inject responsive styles into the iframe HTML so the chart
            # fills the iframe at native resolution (no pixelation).
            responsive_css = (
                "<style>"
                "html,body{margin:0;padding:0;width:100%;height:100%;overflow:hidden}"
                ".plotly-graph-div{width:100%!important;height:100%!important}"
                "</style>"
            )
            chart_html = chart_html.replace("</head>", responsive_css + "</head>", 1)

            # Inject a pop-out button into the chart HTML itself
            popout_btn = (
                '<div style="position:fixed;top:8px;right:8px;z-index:10000;">'
                '<button onclick="window.open().document.write(document.documentElement.outerHTML)" '
                'style="background:#2962ff;color:#fff;border:none;border-radius:4px;'
                'padding:5px 12px;font:12px monospace;cursor:pointer;opacity:0.85;" '
                'onmouseover="this.style.opacity=1" onmouseout="this.style.opacity=0.85" '
                'title="Open chart in new tab">⛶ Pop Out</button></div>'
            )
            chart_html = chart_html.replace("<body>", "<body>" + popout_btn, 1)

            iframe = html.Iframe(
                srcDoc=chart_html,
                style={
                    "width": "100%",
                    "height": "600px",
                    "border": "none",
                    "borderRadius": "6px",
                },
            )
            return iframe, chart_html

        except Exception as e:
            return html.Div(
                f"Error loading chart for {ticker}: {e}",
                style={"color": RED, "padding": "40px"},
            ), ""

    # --- Warmer status (updates alongside cache status) ---
    @app.callback(
        Output("warmer-status", "children"),
        Input("run-btn", "n_clicks"),
        Input("clear-cache-btn", "n_clicks"),
        prevent_initial_call=False,
    )
    def update_warmer_status(run_clicks: int, clear_clicks: int) -> str:
        ws = warmer_status()
        if ws["running"]:
            return "🔄 Cache warmer running…"
        if ws["last_run"]:
            return f"🟢 Warmer: {ws['tickers_refreshed']} tickers in {ws['last_duration_s']}s"
        return ""

    return app


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main_app() -> int:
    """Launch the StockCharts dashboard web app.

    Returns:
        int: 0 on success.
    """
    parser = argparse.ArgumentParser(
        description="Launch StockCharts interactive dashboard",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  stockcharts-app                 # default: http://localhost:8050
  stockcharts-app --port 8080     # custom port
  stockcharts-app --no-browser    # don't auto-open
  stockcharts-app --debug         # Dash debug mode (hot reload)
        """,
    )
    parser.add_argument("--port", type=int, default=8050, help="Port (default: 8050)")
    parser.add_argument("--host", default="127.0.0.1", help="Host (default: 127.0.0.1)")
    parser.add_argument("--no-browser", action="store_true", help="Don't auto-open browser")
    parser.add_argument("--debug", action="store_true", help="Enable Dash debug mode")
    parser.add_argument("--no-warmer", action="store_true", help="Disable background cache warmer")
    args = parser.parse_args()

    app = create_app()

    # Start background cache warmer (unless disabled or in Werkzeug reloader child)
    if not args.no_warmer and os.environ.get("WERKZEUG_RUN_MAIN") != "true":
        start_warmer()
        print("🔥 Background cache warmer started")

    if not args.no_browser and os.environ.get("WERKZEUG_RUN_MAIN") != "true":
        url = f"http://{args.host}:{args.port}"
        threading.Timer(1.5, webbrowser.open, args=[url]).start()
        print(f"Opening {url} in your browser...")

    print(
        f"StockCharts Dashboard running on http://{args.host}:{args.port}\nPress Ctrl+C to stop.\n"
    )

    app.run(host=args.host, port=args.port, debug=args.debug)
    return 0


if __name__ == "__main__":
    main_app()
