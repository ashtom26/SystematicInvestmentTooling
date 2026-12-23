"""Baseline features per stock, computed from data/eur_prices.

Every feature at row t uses only rows <= t of the same stock (no look-ahead), on the stock's
own trading days. Output: features/<ticker>.parquet, indexed by date, with these columns:

    ret_{x}d                log return of Adj Close over x rows, x in RETURN_HORIZONS
    close_ewma_dev_{h}      (P - EWMA_h(P)) / EWMA_h(P), with P = Adj Close
    volume_ewma_dev_{h}     same with P = Volume
    range_ewma_dev_{h}      same with P = High - Low
    rsi_{n}                 Wilder's RSI on Adj Close, period n

EWMA_h uses span h: alpha = 2 / (h + 1), recursive (pandas adjust=False). A feature is NaN
until its window has h rows (min_periods), so early rows are not biased by a short history.
Adj Close is used for returns, RSI and the Close EWMA: it has no drops on ex-dividend days,
and Yahoo's backward re-scaling cancels in every ratio, so it carries no look-ahead.

Rows with zero volume are dropped first (clean_prices). In data/eur_prices they all have
flat OHLC: holiday rows, trading suspensions and placeholder history (e.g. STLAP.PA before
2021-01-18). They would add fake zero returns and pull the volume and range EWMAs down.

Unadjusted corporate actions (mapping/corporate_action_breaks.py) split a stock's history
into segments. Features are computed per segment, so each restarts its warm-up after a break
and no return or EWMA spans one.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from financial_modeling_101.data_pipeline.prices import PROJECT_ROOT, read_parquet, write_parquet
from financial_modeling_101.mapping.corporate_action_breaks import CORPORATE_ACTION_BREAKS

FEATURES_DIR = PROJECT_ROOT / "features"
FEATURES_METADATA_PATH = FEATURES_DIR / "features_metadata.json"

PRICE_COLUMN = "Adj Close"
RETURN_HORIZONS = (1, 5, 10)
EWMA_SPANS = (5, 10, 100)
RSI_PERIOD = 14

FEATURE_COLUMNS = (
    [f"ret_{x}d" for x in RETURN_HORIZONS]
    + [f"{name}_ewma_dev_{h}" for name in ("close", "volume", "range") for h in EWMA_SPANS]
    + [f"rsi_{RSI_PERIOD}"]
)


def features_path(ticker: str) -> Path:
    return FEATURES_DIR / f"{ticker}.parquet"


def clean_prices(prices: pd.DataFrame) -> pd.DataFrame:
    """Drop stale rows (zero volume). Features and modeling targets both use the cleaned rows."""
    return prices[prices["Volume"] > 0]


def segment_ids(index: pd.DatetimeIndex, ticker: str | None) -> np.ndarray:
    """Segment number per row: 0 before the stock's first corporate-action break, +1 at each break."""
    breaks = pd.DatetimeIndex(CORPORATE_ACTION_BREAKS.get(ticker, []) if ticker else [])
    return np.searchsorted(breaks.sort_values().to_numpy(), index.to_numpy(), side="right")


def ewma_deviation(series: pd.Series, span: int) -> pd.Series:
    """(x_t - EWMA_span(x)_t) / EWMA_span(x)_t; NaN where the EWMA is zero or not yet defined."""
    ewma = series.ewm(span=span, adjust=False, min_periods=span).mean()
    return (series - ewma) / ewma.where(ewma != 0)


def rsi(price: pd.Series, period: int = RSI_PERIOD) -> pd.Series:
    """Wilder's RSI: 100 - 100 / (1 + RS), RS = smoothed gains / smoothed losses, alpha = 1/period."""
    change = price.diff()
    gain = change.clip(lower=0).ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    loss = (-change).clip(lower=0).ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    out = 100 - 100 / (1 + gain / loss)
    return out.where(loss != 0, 100.0).where(gain.notna())  # no losses in the window -> 100


def compute_features(prices: pd.DataFrame, ticker: str | None = None) -> pd.DataFrame:
    """Feature frame from one stock's EUR prices: rows kept by clean_prices, computed per segment."""
    prices = clean_prices(prices)
    segments = segment_ids(prices.index, ticker)
    parts = [_segment_features(prices[segments == k]) for k in np.unique(segments)]
    return pd.concat(parts) if parts else _segment_features(prices)


def _segment_features(prices: pd.DataFrame) -> pd.DataFrame:
    price = prices[PRICE_COLUMN]
    log_price = np.log(price)
    sources = {
        "close": price,
        "volume": prices["Volume"].astype(float),
        "range": prices["High"] - prices["Low"],
    }
    out = pd.DataFrame(index=prices.index)
    for x in RETURN_HORIZONS:
        out[f"ret_{x}d"] = log_price - log_price.shift(x)
    for name, series in sources.items():
        for h in EWMA_SPANS:
            out[f"{name}_ewma_dev_{h}"] = ewma_deviation(series, h)
    out[f"rsi_{RSI_PERIOD}"] = rsi(price)
    return out[FEATURE_COLUMNS].astype("float32")


def save_features(ticker: str, features: pd.DataFrame) -> None:
    FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    write_parquet(features, features_path(ticker))


def load_features(ticker: str) -> pd.DataFrame | None:
    """Stored features for a ticker (without the text date column), or None."""
    path = features_path(ticker)
    return read_parquet(path) if path.exists() else None
