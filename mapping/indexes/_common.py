"""Shared helpers for building index constituent lists as Yahoo Finance tickers."""

from __future__ import annotations

import io
import urllib.request
from pathlib import Path

import pandas as pd
import yfinance as yf

USER_AGENT = "Mozilla/5.0 (compatible; personal-portfolio-script)"
INDEXES_DIR = Path(__file__).parent


def read_wikipedia_table(url: str, column: str) -> pd.DataFrame:
    """Return the first table on a Wikipedia page that has the given column."""
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=30) as response:
        html = response.read().decode("utf-8")

    for table in pd.read_html(io.StringIO(html)):
        if column in table.columns:
            return table
    raise RuntimeError(f"No table with column {column!r} found at {url}")


def _has_prices(ticker: str, period: str) -> bool:
    try:
        return not yf.Ticker(ticker).history(period=period, auto_adjust=True).empty
    except Exception:
        return False


def validate_tickers(tickers: list[str], period: str = "1mo") -> tuple[list[str], list[str]]:
    """Split tickers into (valid, excluded) based on whether Yahoo Finance returns prices.

    A batch download is tried first. Tickers it misses are retried one by one, because
    batch downloads can fail transiently. Duplicates are removed, and the original order is kept.
    """
    unique = list(dict.fromkeys(tickers))
    if not unique:
        return [], []

    prices = yf.download(unique, period=period, auto_adjust=True, progress=False, threads=True)
    close = prices["Close"]
    found = {t for t in unique if t in close.columns and close[t].notna().any()}

    valid = [t for t in unique if t in found or _has_prices(t, period)]
    excluded = [t for t in unique if t not in valid]
    return valid, excluded


def write_excluded(name: str, excluded: list[str]) -> Path | None:
    """Write the excluded tickers to mapping/indexes/_excluded_<name>.py.

    The file is only written when there are excluded tickers. A stale file from an
    earlier run is removed when the list is now empty. Returns None in that case.
    """
    path = INDEXES_DIR / f"_excluded_{name}.py"
    if not excluded:
        path.unlink(missing_ok=True)
        return None

    lines = [
        '"""Tickers removed because Yahoo Finance returned no prices. Regenerated on each run."""',
        "",
        "EXCLUDED_TICKERS = [",
    ]
    lines += [f"    {ticker!r}," for ticker in excluded]
    lines += ["]", ""]
    path.write_text("\n".join(lines), encoding="utf-8")
    return path
