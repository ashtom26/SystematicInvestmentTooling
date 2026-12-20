"""Load daily prices for every ticker in stock_universe and write data/metadata.json.

Run from the project root:
    uv run python -m sandbox.data_loader.run_historical_loader
"""

from __future__ import annotations

from datetime import datetime, timezone

from mapping.stock_universe import stock_universe
from sandbox.data_loader.historical_data_loader import (
    START_DATE,
    find_gaps,
    update_prices,
    write_metadata,
)


def index_membership(universe: dict[str, list[str]]) -> dict[str, list[str]]:
    """Map each ticker to the indices it belongs to."""
    membership: dict[str, list[str]] = {}
    for index_name, tickers in universe.items():
        for ticker in tickers:
            membership.setdefault(ticker, []).append(index_name)
    return membership


def main() -> None:
    membership = index_membership(stock_universe)
    tickers = list(membership)
    entries: dict[str, dict] = {}

    for i, ticker in enumerate(tickers, start=1):
        print(f"[{i}/{len(tickers)}] {ticker}", flush=True)
        entry: dict = {"indexes": membership[ticker]}
        try:
            prices = update_prices(ticker)
            status = "ok" if not prices.empty else "no_data"
            entry |= {"status": status, **find_gaps(ticker, prices)}
        except Exception as exc:  # keep going so one bad ticker does not stop the run
            entry |= {"status": "error", "error": str(exc)}
        entries[ticker] = entry

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "requested_start": START_DATE,
        "price_directory": "data/prices",
        "tickers_count": len(tickers),
        "tickers": entries,
    }
    path = write_metadata(payload)

    statuses = [e["status"] for e in entries.values()]
    print()
    print(f"ok: {statuses.count('ok')}  no_data: {statuses.count('no_data')}  error: {statuses.count('error')}")
    for ticker, entry in entries.items():
        if entry["status"] == "error":
            print(f"  error {ticker}: {entry['error']}")
    print(f"metadata written to {path}")


if __name__ == "__main__":
    main()
