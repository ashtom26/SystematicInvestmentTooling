import pandas as pd

url = "https://live.euronext.com/en/product/indices/FR0003500008-XPAR/company-information"

tables = pd.read_html(url)

for i, table in enumerate(tables):
    print(f"\nTABLE {i}")
    print(table.head())

# Find the table containing the index components
components = next(table for table in tables if "Component" in table.columns)
print(components)

# Euronext mnemonic -> Yahoo Finance ticker
# Most CAC 40 Paris listings can be represented as MNEMO.PA.
tickers = components["Component"].str.replace(r"\s+", " ", regex=True).str.strip()
print(tickers.tolist())
