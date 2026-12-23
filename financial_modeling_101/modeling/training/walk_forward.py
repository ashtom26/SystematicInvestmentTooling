"""Walk-forward training: refit a fresh model on a rolling (or expanding) window, predict the
next block of dates, move forward by that block, repeat. Test blocks do not overlap, so
every date after the first training window gets exactly one out-of-sample prediction.

Window lengths are counted in trading days of the panel's calendar (union of all stocks' days).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import date

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from financial_modeling_101.modeling.dataset import Dataset
from financial_modeling_101.modeling.training.simple_training import Model, TrainWindow, train_on_window


class WalkForwardConfig(BaseModel):
    """Walk-forward scheme. Defaults: 3-year rolling training window, refit every quarter."""

    model_config = ConfigDict(frozen=True)

    start: date = date(2015, 1, 1)  # earliest date any training window may use
    end: date | None = None  # last test date; None = last date in the data
    train_window: int = Field(756, ge=20)  # trading days per training window (validation included)
    forward_horizon: int = Field(63, ge=1)  # trading days predicted per fold; folds advance by this much
    expanding: bool = False  # True: every training window starts at `start` (train_window = first length)
    valid_fraction: float = Field(0.1, ge=0, lt=0.5)  # end of each training window used for early stopping
    max_folds: int | None = Field(None, ge=1)  # keep only the last N folds (quick tests)


@dataclass
class WalkForwardResult:
    models: list[Model]
    predictions: pd.DataFrame  # one row per (date, ticker), with a `fold` column
    folds: list[dict]


def make_folds(calendar: pd.DatetimeIndex, config: WalkForwardConfig) -> list[TrainWindow]:
    """Training/test windows on the trading calendar."""
    end = pd.Timestamp(config.end) if config.end else calendar[-1]
    days = calendar[(calendar >= pd.Timestamp(config.start)) & (calendar <= end)]
    folds = []
    first_test = config.train_window
    while first_test < len(days):
        train_lo = 0 if config.expanding else first_test - config.train_window
        last_test = min(first_test + config.forward_horizon, len(days)) - 1
        folds.append(
            TrainWindow(
                train_start=days[train_lo].date(),
                train_end=days[first_test - 1].date(),
                test_start=days[first_test].date(),
                test_end=days[last_test].date(),
                valid_fraction=config.valid_fraction,
            )
        )
        first_test += config.forward_horizon
    if not folds:
        raise ValueError(f"Not enough dates: {len(days)} available, train_window={config.train_window}")
    return folds[-config.max_folds :] if config.max_folds else folds


def run_walk_forward(
    model_factory: Callable[[], Model], data: Dataset, config: WalkForwardConfig, verbose: bool = True
) -> WalkForwardResult:
    """Fit a new model per fold and collect the out-of-sample predictions."""
    folds = make_folds(data.calendar, config)
    models, frames, infos = [], [], []
    for k, window in enumerate(folds):
        result = train_on_window(model_factory(), data, window)
        result.predictions["fold"] = k
        models.append(result.model)
        frames.append(result.predictions)
        infos.append({"fold": k, **result.info})
        if verbose:
            i = result.info
            print(
                f"  fold {k + 1}/{len(folds)}: train {i['train_start']} -> {i['train_end']} ({i['n_train']:,} rows), "
                f"test {i['test_start']} -> {i['test_end']} ({i['n_test']:,} rows)"
            )
    return WalkForwardResult(models=models, predictions=pd.concat(frames), folds=infos)
