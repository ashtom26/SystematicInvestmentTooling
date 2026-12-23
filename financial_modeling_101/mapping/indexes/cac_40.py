"""CAC 40 constituents, from Wikipedia, as Yahoo Finance tickers."""

from financial_modeling_101.mapping.indexes._constituent_scraping import (
    read_wikipedia_table,
    validate_tickers,
    write_excluded,
)

URL = "https://en.wikipedia.org/wiki/CAC_40"
NAME = "cac_40"


def get_cac40_tickers() -> list[str]:
    """Return CAC 40 tickers that Yahoo Finance can fetch, e.g. 'AI.PA'."""
    table = read_wikipedia_table(URL, "Ticker")
    valid, excluded = validate_tickers(table["Ticker"].tolist())
    write_excluded(NAME, excluded)
    return valid


if __name__ == "__main__":
    tickers = get_cac40_tickers()
    print(len(tickers), "tickers")
    print(tickers)
