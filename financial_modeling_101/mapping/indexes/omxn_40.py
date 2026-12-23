"""OMX Nordic 40 constituents, from Wikipedia, as Yahoo Finance tickers."""

from financial_modeling_101.mapping.indexes._constituent_scraping import (
    read_wikipedia_table,
    validate_tickers,
    write_excluded,
)

URL = "https://en.wikipedia.org/wiki/OMX_Nordic_40"
NAME = "omxn_40"

# Yahoo Finance suffix for each exchange listed in the Wikipedia table
EXCHANGE_SUFFIX = {
    "Nasdaq Stockholm": ".ST",
    "Nasdaq Copenhagen": ".CO",
    "Nasdaq Helsinki": ".HE",
}


def get_omxn40_tickers() -> list[str]:
    """Return OMXN40 tickers that Yahoo Finance can fetch, e.g. 'ATCO-A.ST'."""
    table = read_wikipedia_table(URL, "Symbol")
    raw = []
    for symbol, exchange in zip(table["Symbol"], table["Stock exchange"]):
        suffix = EXCHANGE_SUFFIX.get(str(exchange).strip())
        if suffix is None:
            raise ValueError(f"No Yahoo suffix configured for exchange {exchange!r} ({symbol!r})")
        raw.append(f"{symbol.strip().replace(' ', '-')}{suffix}")

    valid, excluded = validate_tickers(raw)
    write_excluded(NAME, excluded)
    return valid


if __name__ == "__main__":
    tickers = get_omxn40_tickers()
    print(len(tickers), "tickers")
    print(tickers)
