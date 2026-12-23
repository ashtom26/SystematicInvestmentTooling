"""Compute baseline features for the universe: data/eur_prices -> features/<ticker>.parquet.

Examples, from the repository root (run the data pipeline first):
    uv run python -m financial_modeling_101.features_engineer.run_features                          # all stocks
    uv run python -m financial_modeling_101.features_engineer.run_features --indexes "CAC 40" AEX   # some indices
    uv run python -m financial_modeling_101.features_engineer.run_features --tickers AI.PA NOVO-B.CO

Each run recomputes the chosen tickers in full (a few seconds for the whole universe).
features/features_metadata.json is merged, so partial runs keep other tickers' entries.
"""

from __future__ import annotations

import argparse
import time
from datetime import datetime, timezone

from financial_modeling_101.data_pipeline.eur_prices import load_eur_prices
from financial_modeling_101.data_pipeline.prices import _load_json, _write_json
from financial_modeling_101.data_pipeline.run_pipeline import resolve_tickers
from financial_modeling_101.data_pipeline.universe import INDEX_BUILDERS, load_universe
from financial_modeling_101.features_engineer.features import (
    EWMA_SPANS,
    FEATURE_COLUMNS,
    FEATURES_METADATA_PATH,
    PRICE_COLUMN,
    RETURN_HORIZONS,
    RSI_PERIOD,
    compute_features,
    save_features,
)


def run(indexes: list[str] | None = None, tickers: list[str] | None = None) -> dict[str, dict]:
    """Compute and save features for the chosen tickers (default: whole universe)."""
    unknown = [i for i in indexes or [] if i not in INDEX_BUILDERS]
    if unknown:
        raise ValueError(f"Unknown index name(s) {unknown}; choose from {list(INDEX_BUILDERS)}")
    chosen = resolve_tickers(load_universe(), indexes, tickers)
    print(f"{len(chosen)} ticker(s) selected")

    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    entries: dict[str, dict] = {}
    for ticker in chosen:
        prices = load_eur_prices(ticker)
        if prices is None or prices.empty:
            entries[ticker] = {"status": "missing_eur_prices", "updated_at": now}
            print(f"  {ticker}: no EUR prices, run the data pipeline first")
            continue
        features = compute_features(prices, ticker)
        save_features(ticker, features)
        complete = features.dropna()
        entries[ticker] = {
            "status": "ok",
            "rows": len(features),
            "complete_rows": len(complete),
            "first_complete_date": complete.index.min().date().isoformat() if len(complete) else None,
            "last_date": features.index.max().date().isoformat(),
            "updated_at": now,
        }

    metadata = _load_json(FEATURES_METADATA_PATH)
    metadata["config"] = {
        "price_column": PRICE_COLUMN,
        "return_horizons": list(RETURN_HORIZONS),
        "ewma_spans": list(EWMA_SPANS),
        "rsi_period": RSI_PERIOD,
        "columns": FEATURE_COLUMNS,
    }
    metadata.setdefault("tickers", {}).update(entries)
    _write_json(FEATURES_METADATA_PATH, metadata)
    return entries


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--indexes", nargs="+", help=f"index names, from {list(INDEX_BUILDERS)}")
    parser.add_argument("--tickers", nargs="+", help="explicit tickers (override --indexes)")
    args = parser.parse_args()

    started = time.perf_counter()
    entries = run(args.indexes, args.tickers)
    ok = [e for e in entries.values() if e["status"] == "ok"]
    print(f"features: ok={len(ok)} | missing={len(entries) - len(ok)} | columns={len(FEATURE_COLUMNS)}")
    print(f"done in {time.perf_counter() - started:.0f}s")


if __name__ == "__main__":
    main()
