"""Train any model on one time window and predict the following test window.

A model plugs in by implementing the `Model` protocol: fit on row numbers of a Dataset,
predict for row numbers, save to a folder. Rows are passed rather than sliced frames so
that sequence models can look back before the first training date; features at or before
a row's date are always known at that date.

Leakage control (purging): a training row is kept only if the targets of its date (all
stocks: demeaning and ranking mix them) end strictly before the validation window starts,
and a validation row only if they end strictly before the test window starts. With 5-day
targets this drops the last 5-7 dates before each cut (exchange holidays differ).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Protocol

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, model_validator

from financial_modeling_101.modeling.dataset import Dataset


class Model(Protocol):
    """What a model must provide to be trained by simple_training and walk_forward."""

    def fit(self, data: Dataset, train: np.ndarray, valid: np.ndarray | None) -> None:
        """Fit on rows `train`; `valid` (may be None) is for early stopping only."""

    def predict(self, data: Dataset, rows: np.ndarray) -> np.ndarray:
        """Array (len(rows), n_targets); NaN where the model cannot predict a row."""

    def save(self, directory: Path) -> None:
        """Write whatever is needed to reload the fitted model."""


class TrainWindow(BaseModel):
    """One training window and the test window that follows it. Dates are inclusive."""

    model_config = ConfigDict(frozen=True)

    train_start: date
    train_end: date
    test_start: date | None = None  # None = first trading day after train_end
    test_end: date | None = None  # None = last date in the data
    valid_fraction: float = Field(0.1, ge=0, lt=0.5)  # last part of the training window, for early stopping

    @model_validator(mode="after")
    def _check_order(self) -> TrainWindow:
        if self.train_end <= self.train_start:
            raise ValueError("train_end must be after train_start")
        if self.test_start is not None and self.test_start <= self.train_end:
            raise ValueError("test_start must be after train_end")
        if self.test_start and self.test_end and self.test_end < self.test_start:
            raise ValueError("test_end must not be before test_start")
        return self


@dataclass
class Split:
    train: np.ndarray
    valid: np.ndarray | None
    test: np.ndarray
    info: dict


@dataclass
class WindowResult:
    model: Model
    predictions: pd.DataFrame  # index (date, ticker); pred_<target> and realized <target> columns
    info: dict


def split_rows(data: Dataset, window: TrainWindow) -> Split:
    """Row numbers for training, validation and test, with purging at each cut."""
    calendar = data.calendar
    train_dates = calendar[(calendar >= pd.Timestamp(window.train_start)) & (calendar <= pd.Timestamp(window.train_end))]
    if len(train_dates) < 2:
        raise ValueError(f"No data in the training window {window.train_start} -> {window.train_end}")
    after = calendar[calendar > train_dates[-1]]
    test_start = pd.Timestamp(window.test_start) if window.test_start else (after[0] if len(after) else None)
    test_end = pd.Timestamp(window.test_end) if window.test_end else calendar[-1]
    test = data.rows_between(test_start, test_end) if test_start is not None else np.array([], dtype=int)
    cut = test_start if test_start is not None else train_dates[-1] + pd.Timedelta(days=1)

    n_valid = int(len(train_dates) * window.valid_fraction)
    if n_valid > 0:
        valid_start = train_dates[-n_valid]
        valid = data.labelled(data.rows_between(valid_start, train_dates[-1]), before=cut)
        train = data.labelled(data.rows_between(train_dates[0], train_dates[-n_valid - 1]), before=valid_start)
    else:
        valid_start, valid = None, None
        train = data.labelled(data.rows_between(train_dates[0], train_dates[-1]), before=cut)

    info = {
        "train_start": str(train_dates[0].date()),
        "train_end": str(train_dates[-1].date()),
        "valid_start": str(valid_start.date()) if valid_start is not None else None,
        "test_start": str(test_start.date()) if test_start is not None else None,
        "test_end": str(test_end.date()) if test_start is not None else None,
        "n_train": int(len(train)),
        "n_valid": int(len(valid)) if valid is not None else 0,
        "n_test": int(len(test)),
    }
    return Split(train=train, valid=valid, test=test, info=info)


def train_on_window(model: Model, data: Dataset, window: TrainWindow) -> WindowResult:
    """Fit `model` on the window's training rows and predict its test rows."""
    split = split_rows(data, window)
    if len(split.train) == 0:
        raise ValueError(f"No labelled training rows in {split.info}")
    model.fit(data, split.train, split.valid)
    if len(split.test):
        predictions = data.frame(split.test, model.predict(data, split.test))
    else:
        predictions = data.frame(split.test, np.empty((0, len(data.target_names)), dtype=np.float32))
    return WindowResult(model=model, predictions=predictions, info=split.info)
