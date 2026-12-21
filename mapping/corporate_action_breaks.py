"""Dates where a stock's Adj Close jumps because of a corporate action Yahoo did not adjust
(spin-off, merger, rights issue, recapitalization). Found as daily moves beyond 40% in
data/eur_prices and checked by hand; real market moves of that size are not listed
(ADYEN.AS 2023-08-17, ARGX.BR 2017-12-11, GRF.MC 2024-02-29, ZEAL.CO 2026-03-06).

features_engineer and modeling treat each date as the start of a new series: features
restart their warm-up there, and no return, feature or target spans the date.
"""

CORPORATE_ACTION_BREAKS: dict[str, list[str]] = {
    "VIV.PA": ["2024-12-09"],  # December 2024 split into four listed companies (-78%)
    "BMPS.MI": ["2017-10-25", "2022-10-13", "2022-10-14"],  # 2017 recapitalization; October 2022 capital increase
    "SPM.MI": ["2022-06-28", "2022-07-12", "2022-07-13"],  # mid-2022 capital increase
    "ORSTED.CO": ["2025-09-08"],  # September 2025 rights issue (-45%)
}
