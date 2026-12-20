"""Tools to download, store, update and check daily historical prices from Yahoo Finance.

Prices are stored as one Parquet file per ticker in data/prices/.
Gaps are measured against each ticker's exchange trading calendar.
"""

from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import pandas_market_calendars as mcal
import yfinance as yf

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
PRICE_DIR = DATA_DIR / "prices"
METADATA_PATH = DATA_DIR / "metadata.json"

START_DATE = "2015-01-01"
PRICE_COLUMNS = ["Open", "High", "Low", "Close", "Volume"]
REFETCH_DAYS = 7  # overlap on incremental updates, so corrected prices are picked up

# Yahoo Finance ticker suffix -> exchange calendar code
EXCHANGE_CALENDARS = {
    ".PA": "XPAR",  # Euronext Paris
    ".AS": "XAMS",  # Euronext Amsterdam
    ".BR": "XBRU",  # Euronext Brussels
    ".LS": "XLIS",  # Euronext Lisbon
    ".IR": "XDUB",  # Euronext Dublin
    ".MI": "XMIL",  # Borsa Italiana
    ".MC": "XMAD",  # Bolsa de Madrid
    ".ST": "XSTO",  # Nasdaq Stockholm
    ".CO": "XCSE",  # Nasdaq Copenhagen
    ".HE": "XHEL",  # Nasdaq Helsinki
    ".OL": "XOSL",  # Oslo Børs
}


def unique_tickers(universe: dict[str, list[str]]) -> list[str]:
    """Return every ticker in the universe once, in first-seen order."""
    return list(dict.fromkeys(t for tickers in universe.values() for t in tickers))


def calendar_for(ticker: str) -> mcal.MarketCalendar:
    """Return the trading calendar for a ticker, based on its Yahoo suffix."""
    if "." not in ticker:
        raise ValueError(f"Ticker {ticker!r} has no exchange suffix")
    suffix = "." + ticker.rsplit(".", 1)[1]
    if suffix not in EXCHANGE_CALENDARS:
        raise ValueError(f"No exchange calendar configured for suffix {suffix!r} ({ticker!r})")
    return mcal.get_calendar(EXCHANGE_CALENDARS[suffix])


def price_path(ticker: str) -> Path:
    return PRICE_DIR / f"{ticker}.parquet"


def load_prices(ticker: str) -> pd.DataFrame | None:
    """Return the stored prices for a ticker, or None if no file exists yet."""
    path = price_path(ticker)
    return pd.read_parquet(path) if path.exists() else None


def save_prices(ticker: str, prices: pd.DataFrame) -> Path:
    PRICE_DIR.mkdir(parents=True, exist_ok=True)
    path = price_path(ticker)
    prices.to_parquet(path)
    return path


def download_prices(ticker: str, start: str, end: str) -> pd.DataFrame:
    """Download adjusted daily OHLCV for [start, end) from Yahoo Finance.

    The index is a timezone-naive date. An empty frame is returned when Yahoo has no data.
    """
    raw = yf.Ticker(ticker).history(start=start, end=end, auto_adjust=True)
    if raw.empty:
        return pd.DataFrame(columns=PRICE_COLUMNS, index=pd.DatetimeIndex([], name="date"))

    prices = raw[PRICE_COLUMNS].copy()
    prices.index = pd.DatetimeIndex(prices.index).tz_localize(None).normalize()
    prices.index.name = "date"
    return prices[~prices.index.duplicated(keep="last")]


def update_prices(ticker: str, end: date | None = None) -> pd.DataFrame:
    """Create or extend the price file for a ticker, and return the stored prices.

    The first download starts at START_DATE. Later calls only fetch from a few days before
    the last stored date, and merge the result into the existing file.
    """
    end_exclusive = ((end or date.today()) + timedelta(days=1)).isoformat()  # yfinance end is exclusive
    existing = load_prices(ticker)

    if existing is None or existing.empty:
        combined = download_prices(ticker, START_DATE, end_exclusive)
    else:
        start = (existing.index.max() - timedelta(days=REFETCH_DAYS)).date().isoformat()
        new = download_prices(ticker, start, end_exclusive)
        combined = pd.concat([existing, new])
        combined = combined[~combined.index.duplicated(keep="last")].sort_index()

    save_prices(ticker, combined)
    return combined


def find_gaps(ticker: str, prices: pd.DataFrame) -> dict:
    """Describe the missing trading sessions between the first and last stored date."""
    if prices.empty:
        return {
            "first_date": None,
            "last_date": None,
            "rows": 0,
            "expected_sessions": 0,
            "missing_sessions": 0,
            "unexpected_dates": 0,
            "gaps": [],
            "summary": "No price data",
        }

    calendar = calendar_for(ticker)
    first, last = prices.index.min(), prices.index.max()
    sessions = pd.DatetimeIndex(calendar.valid_days(start_date=first, end_date=last))
    sessions = sessions.tz_localize(None).normalize()

    is_missing = ~sessions.isin(prices.index)
    unexpected = prices.index.difference(sessions)

    gaps, run = [], []
    for session, missing in zip(sessions, is_missing):
        if missing:
            run.append(session)
        elif run:
            gaps.append(run)
            run = []
    if run:
        gaps.append(run)

    gap_records = [
        {"start": g[0].date().isoformat(), "end": g[-1].date().isoformat(), "sessions": len(g)}
        for g in gaps
    ]
    total_missing = int(is_missing.sum())
    summary = f"{len(gap_records)} gap(s), {total_missing} missing session(s)"
    if gap_records:
        longest = max(gap_records, key=lambda g: g["sessions"])
        summary += (
            f", longest {longest['sessions']} session(s) "
            f"from {longest['start']} to {longest['end']}"
        )

    return {
        "first_date": first.date().isoformat(),
        "last_date": last.date().isoformat(),
        "rows": len(prices),
        "expected_sessions": len(sessions),
        "missing_sessions": total_missing,
        "unexpected_dates": len(unexpected),
        "gaps": gap_records,
        "summary": summary,
    }


def write_metadata(payload: dict) -> Path:
    """Write the metadata file as readable JSON in data/metadata.json."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    METADATA_PATH.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return METADATA_PATH
