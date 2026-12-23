"""AEX (Amsterdam) constituents, from Wikipedia, as Yahoo Finance tickers."""

from financial_modeling_101.mapping.indexes._constituent_scraping import (
    read_wikipedia_table,
    validate_tickers,
    write_excluded,
)

URL = "https://en.wikipedia.org/wiki/AEX_index"
NAME = "aex"


def get_aex_tickers() -> list[str]:
    """Return AEX tickers that Yahoo Finance can fetch, e.g. 'ASML.AS'."""
    table = read_wikipedia_table(URL, "Ticker")
    valid, excluded = validate_tickers(table["Ticker"].tolist())
    write_excluded(NAME, excluded)
    return valid


if __name__ == "__main__":
    tickers = get_aex_tickers()
    print(len(tickers), "tickers")
    print(tickers)
