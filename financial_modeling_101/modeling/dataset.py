"""Model-ready panel: features/<ticker>.parquet plus forward targets from data/eur_prices.

Rows are (ticker, date) pairs on each stock's own trading days, stored ticker by ticker in
date order, so that the rows of one stock are contiguous (sequence models slice windows).
Rows with a missing feature (EWMA/RSI warm-up) are dropped; `position` counts rows since the
last dropped one, so a window never spans the warm-up gap after a corporate-action break.

Targets, at row t of a stock with log Adj Close p and daily log returns r:
    fwd_ret_{h}d   p_{t+h} - p_t, minus its cross-sectional mean on date t if demean_returns
    fwd_vol_{h}d   sqrt(sum_{k=1..h} r_{t+k}^2)
Targets use the rows kept by features_engineer.clean_prices and never span a corporate-action
break (mapping/corporate_action_breaks.py). target_end is the date of row t+h. Demeaning and
ranking mix all stocks of a date, so purging uses the latest target_end on the row's date
(Dataset.labelled): no training label depends on a return inside a later window. With
DataConfig.end set, targets that end after `end` are masked.

return_transform="rank" trains on the cross-sectional normal score of fwd_ret,
Phi^-1((rank - 0.5) / n) per date. Y holds the training targets; Y_eval always holds the
untransformed ones, which evaluation compares predictions with.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from datetime import date
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field
from scipy.stats import norm

from financial_modeling_101.data_pipeline.eur_prices import load_eur_prices
from financial_modeling_101.data_pipeline.run_pipeline import resolve_tickers
from financial_modeling_101.data_pipeline.universe import load_universe
from financial_modeling_101.features_engineer.features import (
    FEATURE_COLUMNS,
    PRICE_COLUMN,
    clean_prices,
    load_features,
    segment_ids,
)

TargetName = Literal["fwd_ret", "fwd_vol"]


class DataConfig(BaseModel):
    """Which stocks, dates, features and targets go into the panel."""

    model_config = ConfigDict(frozen=True)

    indexes: list[str] | None = None  # None = all indices in mapping/stock_universe.py
    tickers: list[str] | None = None  # explicit tickers override indexes
    start: date = date(2015, 1, 1)
    end: date | None = None  # None = last available date
    features: list[str] = Field(default_factory=lambda: list(FEATURE_COLUMNS))
    targets: list[TargetName] = Field(default_factory=lambda: ["fwd_ret"])
    horizon: int = Field(5, ge=1)  # trading days ahead
    demean_returns: bool = True  # only the cross-sectional ordering matters for stock selection
    return_transform: Literal["none", "rank"] = "none"  # training target for fwd_ret


@dataclass
class Dataset:
    config: DataConfig
    X: np.ndarray  # (n, n_features) float32
    Y: np.ndarray  # (n, n_targets) float32 training targets, NaN where not yet known
    Y_eval: np.ndarray  # (n, n_targets) float32 untransformed targets, for evaluation
    dates: np.ndarray  # (n,) datetime64[ns]
    tickers: np.ndarray  # (n,) str
    target_end: np.ndarray  # (n,) datetime64[ns], NaT where unknown
    position: np.ndarray  # (n,) rows of the same ticker since its last dropped row (window length available)
    feature_names: list[str]
    target_names: list[str]
    calendar: pd.DatetimeIndex = field(init=False)
    date_target_end: np.ndarray = field(init=False)  # (n,) latest target_end among the row's date

    def __post_init__(self) -> None:
        self.calendar = pd.DatetimeIndex(np.unique(self.dates))
        ends = pd.Series(self.target_end).groupby(self.dates).transform("max")
        self.date_target_end = ends.to_numpy("datetime64[ns]")

    def rows_between(self, start, end) -> np.ndarray:
        """Row numbers with start <= date <= end."""
        start, end = np.datetime64(pd.Timestamp(start)), np.datetime64(pd.Timestamp(end))
        return np.flatnonzero((self.dates >= start) & (self.dates <= end))

    def labelled(self, rows: np.ndarray, before) -> np.ndarray:
        """Rows whose targets are all known and whose date's targets all end strictly before `before`.

        The cross-sectional demeaning and rank transform make a row's label depend on every
        stock of its date, so the purge uses the latest target_end on that date.
        """
        known = ~np.isnan(self.Y[rows]).any(axis=1)
        ends_before = self.date_target_end[rows] < np.datetime64(pd.Timestamp(before))
        return rows[known & ends_before]

    def frame(self, rows: np.ndarray, predictions: np.ndarray) -> pd.DataFrame:
        """Predictions and realized (untransformed) targets for the given rows, indexed by (date, ticker)."""
        index = pd.MultiIndex.from_arrays([self.dates[rows], self.tickers[rows]], names=["date", "ticker"])
        out = pd.DataFrame(predictions, index=index, columns=[f"pred_{t}" for t in self.target_names])
        for j, name in enumerate(self.target_names):
            out[name] = self.Y_eval[rows, j]
        return out

    def fingerprint(self) -> str:
        """Hash of the panel's content, so cached results are reused only on identical data."""
        digest = hashlib.sha1()
        for array in (self.X, self.Y, self.Y_eval, self.dates, self.target_end, self.tickers.astype("U")):
            digest.update(np.ascontiguousarray(array).tobytes())
        return digest.hexdigest()[:12]

    def summary(self) -> str:
        known = (~np.isnan(self.Y).any(axis=1)).sum()
        return (
            f"{len(self.X):,} rows | {len(np.unique(self.tickers))} tickers | "
            f"{self.calendar[0].date()} -> {self.calendar[-1].date()} | "
            f"{len(self.feature_names)} features | targets {self.target_names} ({known:,} labelled)"
        )


def target_columns(config: DataConfig) -> list[str]:
    return [f"{name}_{config.horizon}d" for name in config.targets]


def _targets(prices: pd.DataFrame, horizon: int, ticker: str) -> pd.DataFrame:
    """Forward targets on the cleaned rows, computed within each corporate-action segment."""
    prices = clean_prices(prices)
    segments = segment_ids(prices.index, ticker)
    parts = []
    for k in np.unique(segments):
        seg = prices[segments == k]
        log_price = np.log(seg[PRICE_COLUMN])
        daily = log_price.diff()
        out = pd.DataFrame(index=seg.index)
        out[f"fwd_ret_{horizon}d"] = log_price.shift(-horizon) - log_price
        out[f"fwd_vol_{horizon}d"] = np.sqrt((daily**2).rolling(horizon).sum().shift(-horizon))
        out["target_end"] = pd.Series(seg.index, index=seg.index).shift(-horizon)
        parts.append(out)
    return pd.concat(parts)


def _normal_scores(values: pd.Series) -> pd.Series:
    """Per-date normal scores of the ranks: Phi^-1((rank - 0.5) / n), NaN kept."""
    grouped = values.groupby(level="date")
    return pd.Series(norm.ppf((grouped.rank() - 0.5) / grouped.transform("count")), index=values.index)


def load_dataset(config: DataConfig | None = None) -> Dataset:
    """Assemble the panel for the configured universe from features/ and data/eur_prices/."""
    config = config or DataConfig()
    tickers = resolve_tickers(load_universe(), config.indexes, config.tickers)
    targets = target_columns(config)
    start = pd.Timestamp(config.start)
    end = pd.Timestamp(config.end) if config.end else None

    blocks = []
    for ticker in tickers:
        features = load_features(ticker)
        prices = load_eur_prices(ticker)
        if features is None or prices is None:
            print(f"  {ticker}: missing features or EUR prices, skipped")
            continue
        block = features[config.features].join(_targets(prices, config.horizon, ticker)[[*targets, "target_end"]])
        block = block.loc[(block.index >= start) & ((block.index <= end) if end is not None else True)]
        complete = block[config.features].notna().all(axis=1)
        block = block.assign(run=(~complete).cumsum())[complete]  # a new run starts after every dropped row
        if end is not None:  # no target may use prices after `end`
            block.loc[block["target_end"] > end, [*targets, "target_end"]] = np.nan
        block.insert(0, "ticker", ticker)
        blocks.append(block)
    if not blocks:
        raise ValueError("No data: run data_pipeline.run_pipeline and features_engineer.run_features first")
    panel = pd.concat(blocks)
    panel.index.name = "date"

    evaluation = panel[targets].copy()
    if "fwd_ret" in config.targets:
        col = f"fwd_ret_{config.horizon}d"
        if config.demean_returns:
            panel[col] = panel[col] - panel.groupby(level="date")[col].transform("mean")
            evaluation[col] = panel[col]
        if config.return_transform == "rank":
            panel[col] = _normal_scores(panel[col])

    position = panel.groupby(["ticker", "run"], sort=False).cumcount().to_numpy()
    return Dataset(
        config=config,
        X=panel[config.features].to_numpy(np.float32),
        Y=panel[targets].to_numpy(np.float32),
        Y_eval=evaluation.to_numpy(np.float32),
        dates=panel.index.to_numpy("datetime64[ns]"),
        tickers=panel["ticker"].to_numpy(str),
        target_end=pd.to_datetime(panel["target_end"]).to_numpy("datetime64[ns]"),
        position=position,
        feature_names=list(config.features),
        target_names=targets,
    )
