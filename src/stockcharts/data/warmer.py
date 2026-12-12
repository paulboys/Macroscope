"""Background cache warmer for OHLC data.

Keeps the Parquet cache warm so chart loads are near-instant (<50 ms)
instead of blocking on yfinance network calls.

Two mechanisms:

1. **Startup warm-up** — on app launch, refreshes every ticker already
   in the cache in a background thread.  The user can interact with the
   app immediately; stale tickers are updated silently behind the scenes.

2. **Daily scheduled refresh** — a lightweight timer thread fires at a
   configurable time after US market close (default 5:00 PM ET) and
   re-downloads incremental data for all cached tickers.  On weekends
   the scheduler still runs but ``_is_cache_fresh`` will skip network
   calls because Friday's cache is still valid.

Public API:
    start_warmer()          — launch both mechanisms (idempotent)
    stop_warmer()           — cancel the scheduled timer
    refresh_all_cached()    — one-shot refresh (blocking)
    cached_tickers()        — list (ticker, interval) pairs on disk
    warmer_status()         — dict with last-run info for the UI
"""

from __future__ import annotations

import logging
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Module-level state
# ---------------------------------------------------------------------------

_timer: threading.Timer | None = None
_lock = threading.Lock()
_status: dict = {
    "running": False,
    "last_run": None,
    "last_duration_s": None,
    "tickers_refreshed": 0,
    "errors": 0,
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def cached_tickers(cache_dir: Path | None = None) -> list[tuple[str, str]]:
    """Return ``[(ticker, interval), …]`` for every Parquet file on disk."""
    from stockcharts.data.cache import _DEFAULT_CACHE_DIR

    cdir = cache_dir or _DEFAULT_CACHE_DIR
    if not cdir.exists():
        return []

    pairs: list[tuple[str, str]] = []
    for f in sorted(cdir.glob("*.parquet")):
        stem = f.stem  # e.g. "AAPL_1d"
        parts = stem.rsplit("_", 1)
        if len(parts) == 2:
            pairs.append((parts[0], parts[1]))
    return pairs


def warmer_status() -> dict:
    """Return a snapshot of the warmer's state for the UI."""
    return dict(_status)


# ---------------------------------------------------------------------------
# Core refresh logic
# ---------------------------------------------------------------------------


def refresh_all_cached(
    cache_dir: Path | None = None,
    batch_size: int = 50,
) -> dict:
    """Refresh every ticker in the cache with incremental downloads.

    This is the workhorse function.  It groups cached tickers by
    interval and calls :func:`fetch_ohlc_batch` for each group.
    Already-fresh tickers are skipped automatically by the cache layer.

    Returns:
        Dict with keys ``refreshed``, ``errors``, ``elapsed_s``.
    """
    from stockcharts.data.fetch import fetch_ohlc_batch

    pairs = cached_tickers(cache_dir)
    if not pairs:
        logger.info("Cache warmer: nothing to refresh (cache is empty)")
        return {"refreshed": 0, "errors": 0, "elapsed_s": 0.0}

    # Group by interval so we can batch efficiently
    by_interval: dict[str, list[str]] = {}
    for ticker, interval in pairs:
        by_interval.setdefault(interval, []).append(ticker)

    t0 = time.monotonic()
    total_refreshed = 0
    total_errors = 0

    for interval, tickers in by_interval.items():
        logger.info(
            "Cache warmer: refreshing %d tickers (interval=%s)",
            len(tickers),
            interval,
        )
        try:
            results = fetch_ohlc_batch(
                tickers,
                interval=interval,
                lookback="max",
                use_cache=True,
            )
            total_refreshed += len(results)
            missed = len(tickers) - len(results)
            if missed:
                total_errors += missed
                logger.warning(
                    "Cache warmer: %d/%d tickers failed for interval=%s",
                    missed,
                    len(tickers),
                    interval,
                )
        except Exception:
            logger.exception("Cache warmer: batch refresh failed for interval=%s", interval)
            total_errors += len(tickers)

    elapsed = time.monotonic() - t0
    logger.info(
        "Cache warmer: done — %d tickers refreshed, %d errors, %.1fs",
        total_refreshed,
        total_errors,
        elapsed,
    )
    return {
        "refreshed": total_refreshed,
        "errors": total_errors,
        "elapsed_s": round(elapsed, 1),
    }


# ---------------------------------------------------------------------------
# Background thread wrappers
# ---------------------------------------------------------------------------


def _run_warmer_thread() -> None:
    """Target for the startup background thread."""
    with _lock:
        if _status["running"]:
            return  # another run already in progress
        _status["running"] = True

    try:
        result = refresh_all_cached()
        _status["last_run"] = datetime.now().isoformat(timespec="seconds")
        _status["last_duration_s"] = result["elapsed_s"]
        _status["tickers_refreshed"] = result["refreshed"]
        _status["errors"] = result["errors"]
    except Exception:
        logger.exception("Cache warmer thread failed")
    finally:
        _status["running"] = False


def _schedule_daily() -> None:
    """Schedule the next daily run at ~5:00 PM ET (after market close)."""
    global _timer

    from zoneinfo import ZoneInfo

    et = ZoneInfo("America/New_York")
    now = datetime.now(tz=et)
    target = now.replace(hour=17, minute=0, second=0, microsecond=0)
    if now >= target:
        # Already past 5 PM today — schedule for tomorrow
        target += timedelta(days=1)

    delay = (target - now).total_seconds()
    logger.info(
        "Cache warmer: next scheduled refresh at %s ET (%.0f min from now)",
        target.strftime("%Y-%m-%d %H:%M"),
        delay / 60,
    )

    _timer = threading.Timer(delay, _daily_tick)
    _timer.daemon = True
    _timer.start()


def _daily_tick() -> None:
    """Fired by the daily timer — refresh then reschedule."""
    logger.info("Cache warmer: daily refresh triggered")
    _run_warmer_thread()
    _schedule_daily()  # reschedule for tomorrow


# ---------------------------------------------------------------------------
# Public start / stop
# ---------------------------------------------------------------------------


def start_warmer() -> None:
    """Launch the background cache warmer (idempotent).

    1. Kicks off an immediate refresh in a daemon thread.
    2. Schedules a daily refresh after market close.
    """
    # Immediate startup refresh
    t = threading.Thread(target=_run_warmer_thread, daemon=True, name="cache-warmer")
    t.start()
    logger.info("Cache warmer: startup refresh started in background")

    # Daily scheduler
    _schedule_daily()


def stop_warmer() -> None:
    """Cancel the daily scheduled timer (if running)."""
    global _timer
    if _timer is not None:
        _timer.cancel()
        _timer = None
        logger.info("Cache warmer: daily schedule cancelled")
