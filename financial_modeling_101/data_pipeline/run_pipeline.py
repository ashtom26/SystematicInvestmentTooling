"""Run the data pipeline: universe -> raw -> fx -> eur.

Steps
    universe  re-scrape index constituents and rewrite mapping/stock_universe.py
    raw       download or update raw prices in data/raw_prices/
    fx        update cached FX rates in data/fx/
    eur       convert raw prices to EUR in data/eur_prices/ (FX strictly before each date)

Examples, from the repository root:
    uv run python -m financial_modeling_101.data_pipeline.run_pipeline                               # all steps
    uv run python -m financial_modeling_101.data_pipeline.run_pipeline --steps raw                   # raw prices only
    uv run python -m financial_modeling_101.data_pipeline.run_pipeline --steps fx eur                # EUR prices only
    uv run python -m financial_modeling_101.data_pipeline.run_pipeline --indexes "CAC 40" AEX        # some indices
    uv run python -m financial_modeling_101.data_pipeline.run_pipeline --tickers AI.PA NOVO-B.CO --steps raw fx eur
    uv run python -m financial_modeling_101.data_pipeline.run_pipeline --steps raw fx --full-refresh # re-download all

Metadata files in data/ are merged, so partial runs never erase other tickers' entries.
"""

from __future__ import annotations

import argparse
import time
from collections import Counter

from financial_modeling_101.data_pipeline.eur_prices import run_eur_step
from financial_modeling_101.data_pipeline.fx import FX_PAIRS, currency_for, run_fx_step
from financial_modeling_101.data_pipeline.prices import index_membership, run_raw_price_step, unique_tickers
from financial_modeling_101.data_pipeline.universe import INDEX_BUILDERS, load_universe, run_universe_step

STEPS = ["universe", "raw", "fx", "eur"]


def resolve_tickers(
    universe: dict[str, list[str]], indexes: list[str] | None, tickers: list[str] | None
) -> list[str]:
    """Explicit tickers win; otherwise all tickers of the chosen indices (default: all)."""
    if tickers:
        return list(dict.fromkeys(tickers))
    chosen = {name: universe[name] for name in (indexes or universe)}
    return unique_tickers(chosen)


def run(
    steps: list[str] | None = None,
    indexes: list[str] | None = None,
    tickers: list[str] | None = None,
    full_refresh: bool = False,
) -> dict[str, dict]:
    """Run the chosen steps in pipeline order. Returns each step's per-item entries."""
    steps = [s for s in STEPS if s in (steps or STEPS)]
    unknown = [i for i in indexes or [] if i not in INDEX_BUILDERS]
    if unknown:
        raise ValueError(f"Unknown index name(s) {unknown}; choose from {list(INDEX_BUILDERS)}")

    results: dict[str, dict] = {}
    if "universe" in steps and not tickers:
        print("[universe]")
        run_universe_step(indexes)

    universe = load_universe()
    selected = resolve_tickers(universe, indexes, tickers)
    membership = index_membership(universe)
    print(f"{len(selected)} ticker(s) selected; steps: {', '.join(steps)}")

    if "raw" in steps:
        print("[raw]")
        results["raw"] = run_raw_price_step(selected, membership, full_refresh=full_refresh)
    if "fx" in steps:
        needed = sorted({currency_for(t) for t in selected} & set(FX_PAIRS))
        print(f"[fx] {', '.join(needed) or 'none needed'}")
        results["fx"] = run_fx_step(needed, full_refresh=full_refresh) if needed else {}
    if "eur" in steps:
        print("[eur]")
        results["eur"] = run_eur_step(selected)
    return results


def _report(results: dict[str, dict]) -> None:
    for step, entries in results.items():
        statuses = Counter(e.get("status") for e in entries.values())
        line = f"{step}: " + ", ".join(f"{k}={v}" for k, v in sorted(statuses.items()))
        if step == "raw":
            actions = Counter(e.get("update") for e in entries.values() if e.get("update"))
            line += " | updates: " + ", ".join(f"{k}={v}" for k, v in sorted(actions.items()))
        print(line)
        for item, entry in entries.items():
            if entry.get("status") not in ("ok",):
                print(f"  {item}: {entry.get('status')} {entry.get('error', '')}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run the price data pipeline.")
    parser.add_argument("--steps", nargs="+", choices=STEPS, default=STEPS, help="steps to run")
    parser.add_argument("--indexes", nargs="+", help=f"index names, from {list(INDEX_BUILDERS)}")
    parser.add_argument("--tickers", nargs="+", help="explicit tickers; overrides --indexes")
    parser.add_argument(
        "--full-refresh", action="store_true", help="re-download raw prices and FX from scratch"
    )
    args = parser.parse_args(argv)

    started = time.perf_counter()
    results = run(args.steps, args.indexes, args.tickers, args.full_refresh)
    print()
    _report(results)
    print(f"done in {time.perf_counter() - started:.0f}s")


if __name__ == "__main__":
    main()
