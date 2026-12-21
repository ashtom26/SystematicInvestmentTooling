"""Tools to cache daily FX rates from Yahoo Finance and convert prices to EUR.

FX rates are stored as data/fx/EUR<CCY>.parquet with one column, `rate`, which is
units of <CCY> per 1 EUR (Yahoo pair EUR<CCY>=X). EUR price = local price / rate.

Look-ahead: a Yahoo FX daily bar dated d may close after the stock exchange close on d.
By default, to_eur() therefore uses the last FX rate strictly before the stock date.
Pass same_day_fx=True for end-of-day valuation, accepting a few hours of look-ahead.
"""

from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import yfinance as yf

from sandbox.data_loader.historical_data_loader import DATA_DIR

FX_DIR = DATA_DIR / "fx"
FX_METADATA_PATH = DATA_DIR / "fx_metadata.json"
FX_START_DATE = "2014-12-01"  # a month before the price history, so the first prices have a prior rate
REFETCH_DAYS = 7

# Yahoo ticker suffix -> listing currency (checked against Yahoo on 2026-12-20)
CURRENCY_BY_SUFFIX = {
    ".PA": "EUR", ".AS": "EUR", ".BR": "EUR", ".LS": "EUR", ".IR": "EUR",
    ".MI": "EUR", ".MC": "EUR", ".HE": "EUR",
    ".ST": "SEK", ".CO": "DKK", ".OL": "NOK",
}
FX_PAIRS = {"SEK": "EURSEK=X", "DKK": "EURDKK=X", "NOK": "EURNOK=X"}
PRICE_FIELDS = ["Open", "High", "Low", "Close"]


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
    return pd.read_parquet(path) if path.exists() else None


def download_fx(currency: str, start: str, end: str) -> pd.DataFrame:
    """Download daily EUR<CCY> closes for [start, end). Index is a timezone-naive date."""
    raw = yf.Ticker(FX_PAIRS[currency]).history(start=start, end=end, auto_adjust=False)
    if raw.empty:
        return pd.DataFrame(columns=["rate"], index=pd.DatetimeIndex([], name="date"))

    fx = raw[["Close"]].rename(columns={"Close": "rate"})
    fx.index = pd.DatetimeIndex(fx.index).tz_localize(None).normalize()
    fx.index.name = "date"
    return fx[~fx.index.duplicated(keep="last")]


def update_fx(currency: str, end: date | None = None) -> pd.DataFrame:
    """Create or extend the cached rates for a currency, and return them."""
    end_exclusive = ((end or date.today()) + timedelta(days=1)).isoformat()
    existing = load_fx(currency)

    if existing is None or existing.empty:
        combined = download_fx(currency, FX_START_DATE, end_exclusive)
    else:
        start = (existing.index.max() - timedelta(days=REFETCH_DAYS)).date().isoformat()
        new = download_fx(currency, start, end_exclusive)
        combined = pd.concat([existing, new])
        combined = combined[~combined.index.duplicated(keep="last")].sort_index()

    FX_DIR.mkdir(parents=True, exist_ok=True)
    combined.to_parquet(fx_path(currency))
    return combined


def to_eur(prices: pd.DataFrame, ticker: str, same_day_fx: bool = False) -> pd.DataFrame:
    """Return a copy of prices with Open/High/Low/Close in EUR, plus an `fx_rate` column.

    Each stock date uses the last cached FX rate strictly before that date (or on it,
    if same_day_fx=True). Never a later one. Rows with no prior rate get NaN prices.
    Volume is left unchanged.
    """
    currency = currency_for(ticker)
    out = prices.copy()
    if currency == "EUR":
        out["fx_rate"] = 1.0
        return out

    fx = load_fx(currency)
    if fx is None or fx.empty:
        raise RuntimeError(f"No cached FX for {currency}; run the FX loader first")

    left = out.reset_index().rename(columns={out.index.name or "index": "date"})
    merged = pd.merge_asof(
        left.sort_values("date"),
        fx["rate"].rename("fx_rate").reset_index().sort_values("date"),
        on="date",
        direction="backward",
        allow_exact_matches=same_day_fx,
    ).set_index("date")

    for column in PRICE_FIELDS:
        if column in merged.columns:
            merged[column] = merged[column] / merged["fx_rate"]
    return merged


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


def write_fx_metadata(payload: dict) -> Path:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    FX_METADATA_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return FX_METADATA_PATH
