"""Euronext 100 constituents, from Wikipedia, as Yahoo Finance tickers."""

from financial_modeling_101.mapping.indexes._constituent_scraping import (
    read_wikipedia_table,
    validate_tickers,
    write_excluded,
)

URL = "https://en.wikipedia.org/wiki/Euronext_100"
NAME = "euronext_100"


def get_euronext100_tickers() -> list[str]:
    """Return Euronext 100 tickers that Yahoo Finance can fetch, e.g. 'ASML.AS'."""
    table = read_wikipedia_table(URL, "Ticker")
    valid, excluded = validate_tickers(table["Ticker"].tolist())
    write_excluded(NAME, excluded)
    return valid


if __name__ == "__main__":
    tickers = get_euronext100_tickers()
    print(len(tickers), "tickers")
    print(tickers)
