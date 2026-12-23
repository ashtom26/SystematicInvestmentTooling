"""Download, store, update and check daily raw prices from Yahoo Finance.

Files: one Parquet per ticker in data/raw_prices/, in the listing currency, with columns
    Open, High, Low, Close  split-adjusted, not dividend-adjusted (Yahoo convention)
    Adj Close               split- and dividend-adjusted; use for total returns only
    Volume                  split-adjusted
    Dividends, Stock Splits on their ex-date (0 otherwise)

Look-ahead note: Yahoo rewrites past Adj Close after every new dividend, and past
Open/High/Low/Close/Volume after every new split. Incremental updates therefore compare
the re-fetched overlap with the stored rows. If they differ, the ticker is re-downloaded
in full, so a file never mixes two adjustment bases.

Gaps are measured against each ticker's exchange trading calendar.
"""

from __future__ import annotations

import json
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pandas_market_calendars as mcal
import yfinance as yf

PROJECT_ROOT = Path(__file__).resolve().parents[1]  # the financial_modeling_101 folder
DATA_DIR = PROJECT_ROOT / "data"
RAW_PRICE_DIR = DATA_DIR / "raw_prices"
RAW_METADATA_PATH = DATA_DIR / "raw_prices_metadata.json"

START_DATE = "2015-01-01"
RAW_COLUMNS = ["Open", "High", "Low", "Close", "Adj Close", "Volume", "Dividends", "Stock Splits"]
REFETCH_DAYS = 10  # overlap re-fetched on incremental updates and compared with stored rows
OVERLAP_RTOL = 1e-6  # relative tolerance when comparing re-fetched and stored overlap rows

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


def end_exclusive(end: date | None) -> str:
    """Exclusive end date for Yahoo requests.

    By default this is today, so only completed sessions are stored. Today's bar can be
    partial while markets are open, and would change on the next fetch.
    """
    return (end + timedelta(days=1)).isoformat() if end else date.today().isoformat()


def unique_tickers(universe: dict[str, list[str]]) -> list[str]:
    """Return every ticker in the universe once, in first-seen order."""
    return list(dict.fromkeys(t for tickers in universe.values() for t in tickers))


def index_membership(universe: dict[str, list[str]]) -> dict[str, list[str]]:
    """Map each ticker to the indices it belongs to."""
    membership: dict[str, list[str]] = {}
    for index_name, tickers in universe.items():
        for ticker in tickers:
            membership.setdefault(ticker, []).append(index_name)
    return membership


def calendar_for(ticker: str) -> mcal.MarketCalendar:
    """Return the trading calendar for a ticker, based on its Yahoo suffix."""
    if "." not in ticker:
        raise ValueError(f"Ticker {ticker!r} has no exchange suffix")
    suffix = "." + ticker.rsplit(".", 1)[1]
    if suffix not in EXCHANGE_CALENDARS:
        raise ValueError(f"No exchange calendar configured for suffix {suffix!r} ({ticker!r})")
    return mcal.get_calendar(EXCHANGE_CALENDARS[suffix])


def raw_price_path(ticker: str) -> Path:
    return RAW_PRICE_DIR / f"{ticker}.parquet"


DATE_STR_SUFFIX = "_str"  # readable copies of date columns, for parquet viewers only


def write_parquet(frame: pd.DataFrame, path: Path) -> None:
    """Write a date-indexed frame, adding ISO text copies of its dates (date_str, fx_date_str).

    Parquet stores dates as timestamps, which some viewers show as epoch numbers. The text
    columns are for reading only; read_parquet() drops them so code always uses timestamps.
    """
    out = frame.copy()
    out["date" + DATE_STR_SUFFIX] = out.index.strftime("%Y-%m-%d")
    for col in [c for c in frame.columns if pd.api.types.is_datetime64_any_dtype(frame[c])]:
        out[col + DATE_STR_SUFFIX] = out[col].dt.strftime("%Y-%m-%d")
    out.to_parquet(path)


def read_parquet(path: Path) -> pd.DataFrame:
    """Read a frame written by write_parquet(), without the text date columns."""
    frame = pd.read_parquet(path)
    return frame.drop(columns=[c for c in frame.columns if c.endswith(DATE_STR_SUFFIX)])


def load_raw_prices(ticker: str) -> pd.DataFrame | None:
    """Return the stored raw prices for a ticker, or None if no file exists yet."""
    path = raw_price_path(ticker)
    return read_parquet(path) if path.exists() else None


def save_raw_prices(ticker: str, prices: pd.DataFrame) -> Path:
    RAW_PRICE_DIR.mkdir(parents=True, exist_ok=True)
    path = raw_price_path(ticker)
    write_parquet(prices, path)
    return path


def download_raw_prices(ticker: str, start: str, end: str) -> pd.DataFrame:
    """Download raw daily data for [start, end) from Yahoo Finance (end is exclusive).

    The index is the timezone-naive trading date. An empty frame is returned when Yahoo
    has no data.
    """
    raw = yf.Ticker(ticker).history(start=start, end=end, auto_adjust=False, actions=True)
    if raw.empty:
        return pd.DataFrame(columns=RAW_COLUMNS, index=pd.DatetimeIndex([], name="date"))

    missing = [c for c in RAW_COLUMNS if c not in raw.columns]
    if missing:
        raise RuntimeError(f"{ticker}: Yahoo response lacks columns {missing}")

    prices = raw[RAW_COLUMNS].copy()
    prices.index = pd.DatetimeIndex(prices.index).tz_localize(None).normalize()
    prices.index.name = "date"
    return prices[~prices.index.duplicated(keep="last")].sort_index()


def _overlap_matches(existing: pd.DataFrame, new: pd.DataFrame) -> bool:
    """True if the re-fetched rows agree with the stored rows on their common dates."""
    common = existing.index.intersection(new.index)
    if len(common) == 0:
        return False  # no overlap to verify against, so do not trust an append
    for column in ["Close", "Adj Close", "Volume", "Dividends", "Stock Splits"]:
        a = existing.loc[common, column].to_numpy(dtype=float)
        b = new.loc[common, column].to_numpy(dtype=float)
        if not np.allclose(a, b, rtol=OVERLAP_RTOL, atol=0.0, equal_nan=True):
            return False
    return True


def update_raw_prices(
    ticker: str, end: date | None = None, full_refresh: bool = False
) -> tuple[pd.DataFrame, str]:
    """Create or extend the raw price file for a ticker.

    Returns (stored prices, action). Action is one of:
        full          no usable file existed, or full_refresh was requested
        incremental   overlap verified, new rows appended
        refresh       the file schema was outdated, or the overlap changed (new dividend
                      or split, or a Yahoo revision), so the whole history was re-downloaded

    Raises RuntimeError, leaving the stored file unchanged, if Yahoo returns no data for a
    ticker that already has stored prices (a failed request, or a delisting that removed
    the history on Yahoo's side).
    """
    stop = end_exclusive(end)
    stored = load_raw_prices(ticker)
    existing = None if full_refresh else stored

    if existing is None or existing.empty:
        prices, action = download_raw_prices(ticker, START_DATE, stop), "full"
    elif list(existing.columns) != RAW_COLUMNS:
        prices, action = download_raw_prices(ticker, START_DATE, stop), "refresh"
    else:
        start = (existing.index.max() - timedelta(days=REFETCH_DAYS)).date().isoformat()
        new = download_raw_prices(ticker, start, stop)
        if not new.empty and _overlap_matches(existing, new):
            combined = pd.concat([existing[existing.index < new.index.min()], new])
            prices, action = combined.sort_index(), "incremental"
        else:
            prices, action = download_raw_prices(ticker, START_DATE, stop), "refresh"

    if prices.empty and stored is not None and not stored.empty:
        raise RuntimeError(f"{ticker}: Yahoo returned no data ({action}); stored prices kept")
    save_raw_prices(ticker, prices)
    return prices, action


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


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _write_json(path: Path, payload: dict) -> Path:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def run_raw_price_step(
    tickers: list[str], membership: dict[str, list[str]], full_refresh: bool = False
) -> dict[str, dict]:
    """Update raw prices for the tickers and merge their entries into the raw metadata file.

    Entries for tickers not in this run are kept, so partial runs never erase metadata.
    """
    entries: dict[str, dict] = {}
    for i, ticker in enumerate(tickers, start=1):
        print(f"  raw [{i}/{len(tickers)}] {ticker}", flush=True)
        entry: dict = {"indexes": membership.get(ticker, [])}
        try:
            prices, action = update_raw_prices(ticker, full_refresh=full_refresh)
            status = "ok" if not prices.empty else "no_data"
            entry |= {
                "status": status,
                "update": action,
                "dividends": int((prices["Dividends"] != 0).sum()) if status == "ok" else 0,
                "splits": int((prices["Stock Splits"] != 0).sum()) if status == "ok" else 0,
                **find_gaps(ticker, prices),
            }
        except Exception as exc:  # keep going so one bad ticker does not stop the run
            entry |= {"status": "error", "error": str(exc)}
        entries[ticker] = entry

    metadata = _load_json(RAW_METADATA_PATH)
    merged = metadata.get("tickers", {}) | entries
    _write_json(
        RAW_METADATA_PATH,
        {
            "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "requested_start": START_DATE,
            "price_directory": "data/raw_prices",
            "currency": "listing currency (see data/eur_prices for EUR)",
            "tickers_count": len(merged),
            "tickers": merged,
        },
    )
    return entries
