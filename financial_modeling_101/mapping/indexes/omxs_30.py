"""OMX Stockholm 30 constituents, from Wikipedia, as Yahoo Finance tickers."""

from financial_modeling_101.mapping.indexes._constituent_scraping import (
    read_wikipedia_table,
    validate_tickers,
    write_excluded,
)

URL = "https://en.wikipedia.org/wiki/OMX_Stockholm_30"
NAME = "omxs_30"


def get_omxs30_tickers() -> list[str]:
    """Return OMXS30 tickers that Yahoo Finance can fetch, e.g. 'ERIC-B.ST'."""
    table = read_wikipedia_table(URL, "Ticker")
    valid, excluded = validate_tickers(table["Ticker"].tolist())
    write_excluded(NAME, excluded)
    return valid


if __name__ == "__main__":
    tickers = get_omxs30_tickers()
    print(len(tickers), "tickers")
    print(tickers)
