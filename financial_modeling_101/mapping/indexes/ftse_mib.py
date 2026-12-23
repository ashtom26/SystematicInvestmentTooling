"""FTSE MIB (Italy) constituents, from Wikipedia, as Yahoo Finance tickers."""

from financial_modeling_101.mapping.indexes._constituent_scraping import (
    read_wikipedia_table,
    validate_tickers,
    write_excluded,
)

URL = "https://en.wikipedia.org/wiki/FTSE_MIB"
NAME = "ftse_mib"


def get_ftse_mib_tickers() -> list[str]:
    """Return FTSE MIB tickers that Yahoo Finance can fetch, e.g. 'ENI.MI'."""
    table = read_wikipedia_table(URL, "Ticker")
    valid, excluded = validate_tickers(table["Ticker"].tolist())
    write_excluded(NAME, excluded)
    return valid


if __name__ == "__main__":
    tickers = get_ftse_mib_tickers()
    print(len(tickers), "tickers")
    print(tickers)
