"""Check whether a FRED API key works, and whether it is worth having.

The macro dashboard currently reaches FRED through the keyless
``fredgraph.csv`` endpoint, which was measured timing out after 63 seconds on
a single series. This probe answers two questions before any code is changed:

1. Does a key configured on this machine actually authenticate?
2. Is the keyed API meaningfully faster or more reliable than the keyless one?

The key is never printed, never written to a file, and is redacted from every
error message. FRED takes the key as a URL query parameter, which means it
can otherwise leak into tracebacks and logs -- so redaction is not optional
here, and the same care will be needed in the client itself.

Usage:
    python scripts/probe_fred_key.py
    python scripts/probe_fred_key.py --series T10YIE DGS10 T10Y2Y
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import date, timedelta
from pathlib import Path

KEY_VAR = "FRED_API_KEY"

# The documented API, which takes a key.
API_URL = "https://api.stlouisfed.org/fred/series/observations"

# What the client uses today: a CSV meant for the graphing front end.
KEYLESS_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv"

DEFAULT_SERIES = ("T10YIE", "DGS10", "T10Y2Y")

TIMEOUT = 30.0
USER_AGENT = "stockcharts-probe/1.0"


def find_key(env_path: Path | None = None) -> str | None:
    """Read the FRED key from the environment or the repository's .env.

    Args:
        env_path: Explicit .env location; the repository root's by default.

    Returns:
        The key, or None when none is configured.
    """
    from_env = os.environ.get(KEY_VAR, "").strip()
    if from_env:
        return from_env

    path = env_path or Path(__file__).resolve().parent.parent / ".env"
    if not path.exists():
        return None
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped.startswith("#") or "=" not in stripped:
            continue
        name, _, raw = stripped.partition("=")
        if name.strip() == KEY_VAR:
            value = raw.strip().strip("'\"`")
            if value:
                return value
    return None


def redact(text: str, key: str | None) -> str:
    """Remove a key from text before it is shown.

    Args:
        text: Text that may contain the key.
        key: The key to remove, if any.

    Returns:
        The text with the key replaced.
    """
    if not key:
        return text
    return text.replace(key, "<redacted>")


def _get(url: str, key: str | None) -> tuple[float, int | None, bytes | None, str | None]:
    """Fetch a URL, timing it and redacting the key from any error.

    Args:
        url: Full request URL.
        key: Key to redact from error text.

    Returns:
        Elapsed seconds, HTTP status, body, and an error string.
    """
    started = time.perf_counter()
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT) as response:
            body = response.read()
            return time.perf_counter() - started, response.status, body, None
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            detail = exc.read().decode("utf-8", "replace")[:200]
        except Exception:  # noqa: BLE001 - best effort only
            pass
        return (
            time.perf_counter() - started,
            exc.code,
            None,
            redact(f"HTTP {exc.code}: {detail}", key),
        )
    except Exception as exc:  # noqa: BLE001 - every failure is a result here
        return (
            time.perf_counter() - started,
            None,
            None,
            redact(f"{type(exc).__name__}: {exc}", key),
        )


def probe_keyed(series_id: str, key: str, start: date) -> dict[str, object]:
    """Fetch one series through the documented API.

    Args:
        series_id: FRED series identifier.
        key: API key.
        start: Earliest observation wanted.

    Returns:
        A result row.
    """
    query = urllib.parse.urlencode(
        {
            "series_id": series_id,
            "api_key": key,
            "file_type": "json",
            "observation_start": start.isoformat(),
        }
    )
    seconds, status, body, error = _get(f"{API_URL}?{query}", key)

    rows: int | None = None
    latest: str | None = None
    if body is not None:
        try:
            decoded = json.loads(body.decode("utf-8"))
            observations = decoded.get("observations") or []
            rows = len(observations)
            usable = [o for o in observations if o.get("value") not in (".", None, "")]
            if usable:
                latest = f"{usable[-1]['date']} = {usable[-1]['value']}"
        except Exception as exc:  # noqa: BLE001 - a bad body is a result
            error = redact(f"could not parse: {type(exc).__name__}", key)

    return {
        "series": series_id,
        "route": "keyed api",
        "seconds": round(seconds, 2),
        "status": status,
        "rows": rows,
        "latest": latest,
        "error": error,
    }


def probe_keyless(series_id: str, start: date, key: str | None) -> dict[str, object]:
    """Fetch one series through the endpoint the client uses today.

    Args:
        series_id: FRED series identifier.
        start: Earliest observation wanted.
        key: Key to redact from errors, if one is configured.

    Returns:
        A result row.
    """
    query = urllib.parse.urlencode({"id": series_id, "cosd": start.isoformat()})
    seconds, status, body, error = _get(f"{KEYLESS_URL}?{query}", key)

    rows: int | None = None
    latest: str | None = None
    if body is not None:
        lines = [ln for ln in body.decode("utf-8", "replace").splitlines() if ln.strip()]
        rows = max(0, len(lines) - 1)
        for line in reversed(lines[1:]):
            parts = line.split(",")
            if len(parts) >= 2 and parts[1].strip() not in (".", ""):
                latest = f"{parts[0]} = {parts[1]}"
                break

    return {
        "series": series_id,
        "route": "keyless csv",
        "seconds": round(seconds, 2),
        "status": status,
        "rows": rows,
        "latest": latest,
        "error": error,
    }


def _render(rows: list[dict[str, object]]) -> None:
    """Print the results as a table.

    Args:
        rows: Result rows.
    """
    print(f"\n{'series':10}{'route':13}{'secs':>7}{'status':>8}{'rows':>7}  latest / error")
    print("-" * 78)
    for row in rows:
        status = row["status"] if row["status"] is not None else "-"
        rows_text = row["rows"] if row["rows"] is not None else "-"
        tail = row["error"] or row["latest"] or ""
        print(
            f"{row['series']:10}{row['route']:13}{row['seconds']:>7}"
            f"{status:>8}{rows_text:>7}  {tail}"
        )


def main(argv: list[str] | None = None) -> int:
    """Run the probe.

    Args:
        argv: Arguments, defaulting to the process arguments.

    Returns:
        Zero when a key is configured and works, one otherwise.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--series",
        nargs="+",
        default=list(DEFAULT_SERIES),
        help="FRED series identifiers to try",
    )
    parser.add_argument("--days", type=int, default=730, help="how much history to request")
    parser.add_argument(
        "--skip-keyless",
        action="store_true",
        help="do not time the current endpoint for comparison",
    )
    args = parser.parse_args(argv)

    start = date.today() - timedelta(days=args.days)
    key = find_key()

    print(f"FRED key probe   history from {start}   timeout {TIMEOUT:.0f}s")
    if key is None:
        print(
            f"\n{KEY_VAR} is not set, in the environment or in .env.\n"
            f"Add it with:  printf 'FRED_API_KEY=%s\\n' '<your key>' >> .env\n"
            f"Get one free at https://fredaccount.stlouisfed.org/apikeys",
            file=sys.stderr,
        )
        return 1
    print(f"{KEY_VAR}: found, {len(key)} characters")
    if len(key) != 32:
        print(
            f"  note: FRED keys are normally 32 characters; this one is "
            f"{len(key)}. If authentication fails, check for a stray quote "
            f"or newline.",
        )

    rows: list[dict[str, object]] = []
    for series_id in args.series:
        rows.append(probe_keyed(series_id, key, start))
        if not args.skip_keyless:
            rows.append(probe_keyless(series_id, start, key))
    _render(rows)

    keyed = [r for r in rows if r["route"] == "keyed api"]
    keyless = [r for r in rows if r["route"] == "keyless csv"]
    worked = [r for r in keyed if not r["error"] and (r["rows"] or 0) > 0]

    print()
    if not worked:
        print("The key did not authenticate, or every request failed.")
        for row in keyed:
            if row["error"]:
                print(f"  {row['series']}: {row['error']}")
        print(
            "\nIf the status is 400 with 'Bad Request', the key is malformed. "
            "If 403, it is not valid. Either way the value in .env is the "
            "thing to check -- it is never printed here."
        )
        return 1

    keyed_mean = sum(float(r["seconds"]) for r in keyed) / len(keyed)
    print(f"keyed api  : {len(worked)}/{len(keyed)} series returned data, mean {keyed_mean:.2f}s")
    if keyless:
        ok = [r for r in keyless if not r["error"] and (r["rows"] or 0) > 0]
        keyless_mean = sum(float(r["seconds"]) for r in keyless) / len(keyless)
        print(
            f"keyless csv: {len(ok)}/{len(keyless)} series returned data, mean {keyless_mean:.2f}s"
        )
        if keyed_mean < keyless_mean:
            print(
                f"\nThe keyed API is {keyless_mean / max(keyed_mean, 1e-6):.1f}x "
                f"faster here, and is the documented route with a published "
                f"rate limit. Worth wiring into MacroClient."
            )
    print("\nThe key works. No key value was printed by this script.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
