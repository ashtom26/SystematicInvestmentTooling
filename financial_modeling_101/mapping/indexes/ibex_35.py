"""IBEX 35 (Spain) constituents, from Wikipedia, as Yahoo Finance tickers."""

from financial_modeling_101.mapping.indexes._constituent_scraping import (
    read_wikipedia_table,
    validate_tickers,
    write_excluded,
)

URL = "https://en.wikipedia.org/wiki/IBEX_35"
NAME = "ibex_35"


def get_ibex35_tickers() -> list[str]:
    """Return IBEX 35 tickers that Yahoo Finance can fetch, e.g. 'SAN.MC'."""
    table = read_wikipedia_table(URL, "Ticker")
    valid, excluded = validate_tickers(table["Ticker"].tolist())
    write_excluded(NAME, excluded)
    return valid


if __name__ == "__main__":
    tickers = get_ibex35_tickers()
    print(len(tickers), "tickers")
    print(tickers)
