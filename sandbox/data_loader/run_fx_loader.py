"""Cache EUR FX rates for every non-EUR currency in the universe and write data/fx_metadata.json.

Run from the project root:
    uv run python -m sandbox.data_loader.run_fx_loader
"""

from __future__ import annotations

from datetime import datetime, timezone

from sandbox.data_loader.fx_data_loader import (
    FX_PAIRS,
    FX_START_DATE,
    fx_summary,
    update_fx,
    write_fx_metadata,
)


def main() -> None:
    entries: dict[str, dict] = {}
    for currency, pair in FX_PAIRS.items():
        print(f"{currency} ({pair})", flush=True)
        try:
            entries[currency] = {"pair": pair, "status": "ok", **fx_summary(update_fx(currency))}
        except Exception as exc:  # keep going so one pair does not stop the run
            entries[currency] = {"pair": pair, "status": "error", "error": str(exc)}

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "requested_start": FX_START_DATE,
        "fx_directory": "data/fx",
        "rate_definition": "units of currency per 1 EUR; EUR price = local price / rate",
        "lookahead_rule": "to_eur() uses the last rate strictly before the stock date by default",
        "currencies": entries,
    }
    path = write_fx_metadata(payload)
    for currency, entry in entries.items():
        print(f"  {currency}: {entry['status']} {entry.get('first_date')} -> {entry.get('last_date')}")
    print(f"FX metadata written to {path}")


if __name__ == "__main__":
    main()
