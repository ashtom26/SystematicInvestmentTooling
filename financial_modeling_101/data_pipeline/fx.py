"""Cache daily FX rates from Yahoo Finance.

Files: data/fx/EUR<CCY>.parquet with one column, `rate`, in units of <CCY> per 1 EUR
(Yahoo pair EUR<CCY>=X). A local price converts to EUR as price / rate.
Conversion itself, with its look-ahead rule, is in data_pipeline.eur_prices.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import yfinance as yf

from financial_modeling_101.data_pipeline.prices import (
    DATA_DIR,
    _load_json,
    _write_json,
    end_exclusive,
    read_parquet,
    write_parquet,
)

FX_DIR = DATA_DIR / "fx"
FX_METADATA_PATH = DATA_DIR / "fx_metadata.json"
FX_START_DATE = "2014-12-01"  # a month before the price history, so the first prices have a prior rate
REFETCH_DAYS = 7  # the latest bars may be partial or revised, so they are re-fetched

# Yahoo ticker suffix -> listing currency (checked against Yahoo on 2026-12-20)
CURRENCY_BY_SUFFIX = {
    ".PA": "EUR", ".AS": "EUR", ".BR": "EUR", ".LS": "EUR", ".IR": "EUR",
    ".MI": "EUR", ".MC": "EUR", ".HE": "EUR",
    ".ST": "SEK", ".CO": "DKK", ".OL": "NOK",
}
FX_PAIRS = {"SEK": "EURSEK=X", "DKK": "EURDKK=X", "NOK": "EURNOK=X"}


def currency_for(ticker: str) -> str:
    """Return the listing currency of a ticker, based on its Yahoo suffix."""
    if "." not in ticker:
        raise ValueError(f"Ticker {ticker!r} has no exchange suffix")
    suffix = "." + ticker.rsplit(".", 1)[1]
    if suffix not in CURRENCY_BY_SUFFIX:
        raise ValueError(f"No currency configured for suffix {suffix!r} ({ticker!r})")
    return CURRENCY_BY_SUFFIX[suffix]


def fx_path(currency: str) -> Path:
    return FX_DIR / f"EUR{currency}.parquet"


def load_fx(currency: str) -> pd.DataFrame | None:
    """Return the cached rates for a currency, or None if not cached yet."""
    path = fx_path(currency)
    return read_parquet(path) if path.exists() else None


def download_fx(currency: str, start: str, end: str) -> pd.DataFrame:
    """Download daily EUR<CCY> closes for [start, end). Index is a timezone-naive date."""
    raw = yf.Ticker(FX_PAIRS[currency]).history(start=start, end=end, auto_adjust=False)
    if raw.empty:
        return pd.DataFrame(columns=["rate"], index=pd.DatetimeIndex([], name="date"))

    fx = raw[["Close"]].rename(columns={"Close": "rate"})
    fx.index = pd.DatetimeIndex(fx.index).tz_localize(None).normalize()
    fx.index.name = "date"
    return fx[~fx.index.duplicated(keep="last")].sort_index()


def update_fx(currency: str, end: date | None = None, full_refresh: bool = False) -> pd.DataFrame:
    """Create or extend the cached rates for a currency, and return them.

    Raises RuntimeError, leaving the cache unchanged, if a full download returns nothing
    while rates are already cached.
    """
    stop = end_exclusive(end)  # completed bars only, as for prices
    stored = load_fx(currency)
    existing = None if full_refresh else stored

    if existing is None or existing.empty:
        combined = download_fx(currency, FX_START_DATE, stop)
        if combined.empty and stored is not None and not stored.empty:
            raise RuntimeError(f"EUR{currency}: Yahoo returned no data; cached rates kept")
    else:
        start = (existing.index.max() - timedelta(days=REFETCH_DAYS)).date().isoformat()
        new = download_fx(currency, start, stop)
        if new.empty:
            combined = existing
        else:
            combined = pd.concat([existing[existing.index < new.index.min()], new]).sort_index()

    FX_DIR.mkdir(parents=True, exist_ok=True)
    write_parquet(combined, fx_path(currency))
    return combined


def fx_summary(fx: pd.DataFrame) -> dict:
    """Describe a cached FX series: date range, rows and missing weekdays."""
    if fx.empty:
        return {"first_date": None, "last_date": None, "rows": 0, "missing_weekdays": []}
    weekdays = pd.bdate_range(fx.index.min(), fx.index.max())
    missing = weekdays.difference(fx.index)
    return {
        "first_date": fx.index.min().date().isoformat(),
        "last_date": fx.index.max().date().isoformat(),
        "rows": len(fx),
        "missing_weekdays": [d.date().isoformat() for d in missing],
    }


def run_fx_step(currencies: list[str] | None = None, full_refresh: bool = False) -> dict[str, dict]:
    """Update cached FX rates and merge their entries into data/fx_metadata.json."""
    entries: dict[str, dict] = {}
    for currency in currencies or list(FX_PAIRS):
        pair = FX_PAIRS[currency]
        print(f"  fx {currency} ({pair})", flush=True)
        try:
            fx = update_fx(currency, full_refresh=full_refresh)
            entries[currency] = {"pair": pair, "status": "ok", **fx_summary(fx)}
        except Exception as exc:  # keep going so one pair does not stop the run
            entries[currency] = {"pair": pair, "status": "error", "error": str(exc)}

    metadata = _load_json(FX_METADATA_PATH)
    _write_json(
        FX_METADATA_PATH,
        {
            "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "requested_start": FX_START_DATE,
            "fx_directory": "data/fx",
            "rate_definition": "units of currency per 1 EUR; EUR price = local price / rate",
            "currencies": metadata.get("currencies", {}) | entries,
        },
    )
    return entries
