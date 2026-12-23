"""Convert raw prices to EUR with cached FX rates, without look-ahead.

Input:  data/raw_prices/<ticker>.parquet (listing currency) and data/fx/EUR<CCY>.parquet
Output: data/eur_prices/<ticker>.parquet with columns
    Open, High, Low, Close   split-adjusted prices in EUR (Yahoo convention)
    Adj Close                split- and dividend-adjusted, in EUR; use for total returns only
    Close Unadjusted         the actual traded close in EUR (splits undone); use for share sizing
    Dividends                in EUR, on the ex-date
    Stock Splits, Volume     unchanged
    fx_rate, fx_date         the rate used and its date (always strictly before the row date)
    date_str, fx_date_str    ISO text copies of the dates, for viewers (dropped by load_eur_prices)

FX rule: a row dated t uses the last cached FX close dated strictly before t. A Yahoo FX
bar for day t can close after the European stock close, so a same-day rate would carry
a few hours of future information. The rule is enforced with a hard check on every file.

`Close Unadjusted` multiplies Close by the product of the split ratios dated after t.
This rebuilds the price the market actually showed on t. It uses no information about
t's future returns.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from financial_modeling_101.data_pipeline.fx import currency_for, load_fx
from financial_modeling_101.data_pipeline.prices import (
    DATA_DIR,
    _load_json,
    _write_json,
    load_raw_prices,
    read_parquet,
    write_parquet,
)

EUR_PRICE_DIR = DATA_DIR / "eur_prices"
EUR_METADATA_PATH = DATA_DIR / "eur_prices_metadata.json"
PRICE_COLUMNS = ["Open", "High", "Low", "Close", "Adj Close", "Close Unadjusted", "Dividends"]


def eur_price_path(ticker: str) -> Path:
    return EUR_PRICE_DIR / f"{ticker}.parquet"


def load_eur_prices(ticker: str) -> pd.DataFrame | None:
    """Return the stored EUR prices for a ticker, or None if not converted yet."""
    path = eur_price_path(ticker)
    return read_parquet(path) if path.exists() else None


def unadjusted_close(raw: pd.DataFrame) -> pd.Series:
    """Undo Yahoo's split adjustment: Close_t * product of split ratios dated after t."""
    ratios = raw["Stock Splits"].where(raw["Stock Splits"] > 0, 1.0)
    factor_from_t = ratios[::-1].cumprod()[::-1]  # product over splits dated >= t
    factor_after_t = factor_from_t.shift(-1, fill_value=1.0)  # product over splits dated > t
    return raw["Close"] * factor_after_t


def convert_to_eur(raw: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """Return the EUR version of a raw price frame. Raises if any FX rate is not strictly prior."""
    out = raw.copy()
    out["Close Unadjusted"] = unadjusted_close(raw)
    currency = currency_for(ticker)

    if currency == "EUR":
        out["fx_rate"] = 1.0
        out["fx_date"] = out.index
        return out[[*PRICE_COLUMNS, "Stock Splits", "Volume", "fx_rate", "fx_date"]]

    fx = load_fx(currency)
    if fx is None or fx.empty:
        raise RuntimeError(f"No cached FX for {currency}; run the fx step first")

    rates = fx[["rate"]].rename(columns={"rate": "fx_rate"})
    rates["fx_date"] = rates.index
    left = out.reset_index().sort_values("date")
    merged = pd.merge_asof(
        left,
        rates.reset_index(drop=True).sort_values("fx_date"),
        left_on="date",
        right_on="fx_date",
        direction="backward",
        allow_exact_matches=False,  # strictly before: never the same day, never later
    ).set_index("date")

    for column in PRICE_COLUMNS:
        merged[column] = merged[column] / merged["fx_rate"]

    # Hard look-ahead guard: every rate must come from a strictly earlier date
    dated = merged["fx_date"].notna()
    if not (merged.loc[dated, "fx_date"] < merged.index[dated]).all():
        raise AssertionError(f"{ticker}: an FX rate is not strictly before its price date")
    return merged[[*PRICE_COLUMNS, "Stock Splits", "Volume", "fx_rate", "fx_date"]]


def run_eur_step(tickers: list[str]) -> dict[str, dict]:
    """Convert raw prices to EUR and merge entries into data/eur_prices_metadata.json."""
    EUR_PRICE_DIR.mkdir(parents=True, exist_ok=True)
    entries: dict[str, dict] = {}
    for i, ticker in enumerate(tickers, start=1):
        print(f"  eur [{i}/{len(tickers)}] {ticker}", flush=True)
        try:
            raw = load_raw_prices(ticker)
            if raw is None or raw.empty:
                entries[ticker] = {"status": "no_raw_data"}
                continue
            eur = convert_to_eur(raw, ticker)
            write_parquet(eur, eur_price_path(ticker))
            lag_days = (eur.index - pd.DatetimeIndex(eur["fx_date"])).days
            entries[ticker] = {
                "status": "ok",
                "currency": currency_for(ticker),
                "first_date": eur.index.min().date().isoformat(),
                "last_date": eur.index.max().date().isoformat(),
                "rows": len(eur),
                "rows_without_fx": int(eur["fx_rate"].isna().sum()),
                "max_fx_lag_days": int(lag_days.max()) if eur["fx_date"].notna().any() else None,
            }
        except Exception as exc:  # keep going so one bad ticker does not stop the run
            entries[ticker] = {"status": "error", "error": str(exc)}

    metadata = _load_json(EUR_METADATA_PATH)
    merged = metadata.get("tickers", {}) | entries
    _write_json(
        EUR_METADATA_PATH,
        {
            "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "price_directory": "data/eur_prices",
            "fx_rule": "row dated t uses the last FX close dated strictly before t",
            "returns_column": "Adj Close (total return, EUR)",
            "sizing_column": "Close Unadjusted (traded price, EUR)",
            "tickers_count": len(merged),
            "tickers": merged,
        },
    )
    return entries
