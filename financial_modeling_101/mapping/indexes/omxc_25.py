"""OMX Copenhagen 25 constituents, from Wikipedia, as Yahoo Finance tickers."""

from financial_modeling_101.mapping.indexes._constituent_scraping import (
    read_wikipedia_table,
    validate_tickers,
    write_excluded,
)

URL = "https://en.wikipedia.org/wiki/OMX_Copenhagen_25"
NAME = "omxc_25"
SUFFIX = ".CO"  # Nasdaq Copenhagen
# Symbols whose Yahoo ticker does not follow the default rule (NDA is Nordea's Copenhagen line)
OVERRIDES = {"NDA": "NDA-DK.CO"}


def get_omxc25_tickers() -> list[str]:
    """Return OMXC25 tickers that Yahoo Finance can fetch, e.g. 'MAERSK-B.CO'."""
    table = read_wikipedia_table(URL, "Ticker symbol")
    raw = []
    for symbol in table["Ticker symbol"]:
        key = symbol.strip()
        raw.append(OVERRIDES.get(key, f"{key.replace(' ', '-')}{SUFFIX}"))
    valid, excluded = validate_tickers(raw)
    write_excluded(NAME, excluded)
    return valid


if __name__ == "__main__":
    tickers = get_omxc25_tickers()
    print(len(tickers), "tickers")
    print(tickers)
