"""LightGBM regressor on the tabular features at date t (no history beyond what the features hold).

One booster per target. With validation rows, early stopping monitors the mean daily rank IC
on them (default) or the L2 loss; the model keeps at least `min_trees` trees, because on
noisy returns the validation score often peaks after one or two trees by chance.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

import lightgbm as lgb
import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from financial_modeling_101.modeling.dataset import Dataset
from financial_modeling_101.modeling.evaluation import RankICScorer


class LightGBMConfig(BaseModel):
    """Booster parameters. Defaults are conservative: returns are mostly noise."""

    model_config = ConfigDict(frozen=True)

    objective: str = "regression"  # L2; "huber" is more robust to return outliers
    learning_rate: float = Field(0.03, gt=0)
    num_boost_round: int = Field(2000, ge=1)  # upper bound; early stopping picks the number
    early_stopping_rounds: int = Field(100, ge=1)
    early_stopping_metric: Literal["rank_ic", "l2"] = "rank_ic"
    min_trees: int = Field(50, ge=1)  # floor on the number of trees used, whatever early stopping picks
    num_leaves: int = Field(31, ge=2)
    min_data_in_leaf: int = Field(500, ge=1)  # large leaves average out noise
    feature_fraction: float = Field(0.8, gt=0, le=1)
    bagging_fraction: float = Field(0.8, gt=0, le=1)
    bagging_freq: int = Field(1, ge=0)
    lambda_l2: float = Field(1.0, ge=0)
    seed: int = 0
    num_threads: int = 0  # 0 = LightGBM default (all cores)

    def params(self) -> dict:
        skip = {"num_boost_round", "early_stopping_rounds", "early_stopping_metric", "min_trees"}
        metric = "None" if self.early_stopping_metric == "rank_ic" else "l2"
        params = self.model_dump(exclude=skip)
        return {**params, "metric": metric, "verbose": -1, "deterministic": True, "force_row_wise": True}


class LightGBMModel:
    def __init__(self, config: LightGBMConfig | None = None) -> None:
        self.config = config or LightGBMConfig()
        self.boosters: dict[str, lgb.Booster] = {}
        self.iterations: dict[str, int] = {}  # trees used per target
        self.target_names: list[str] = []
        self.feature_names: list[str] = []

    def fit(self, data: Dataset, train: np.ndarray, valid: np.ndarray | None) -> None:
        self.target_names, self.feature_names = data.target_names, data.feature_names
        for j, target in enumerate(data.target_names):
            train_set = lgb.Dataset(data.X[train], data.Y[train, j], feature_name=data.feature_names, free_raw_data=True)
            kwargs = {}
            if valid is not None and len(valid):
                valid_set = lgb.Dataset(data.X[valid], data.Y[valid, j], reference=train_set)
                kwargs = {
                    "valid_sets": [valid_set],
                    "callbacks": [lgb.early_stopping(self.config.early_stopping_rounds, verbose=False)],
                }
                if self.config.early_stopping_metric == "rank_ic":
                    scorer = RankICScorer(data.dates[valid], data.Y[valid, j])
                    kwargs["feval"] = lambda preds, _, scorer=scorer: ("rank_ic", scorer(preds), True)
            booster = lgb.train(
                self.config.params(), train_set, num_boost_round=self.config.num_boost_round,
                keep_training_booster=True, **kwargs,  # keep the trees past the best iteration for min_trees
            )
            used = max(booster.best_iteration or booster.num_trees(), self.config.min_trees)
            booster.free_dataset()  # walk-forward keeps every fold's booster in memory
            self.boosters[target], self.iterations[target] = booster, min(used, booster.num_trees())

    def predict(self, data: Dataset, rows: np.ndarray) -> np.ndarray:
        X = data.X[rows]
        return np.column_stack(
            [self.boosters[t].predict(X, num_iteration=self.iterations[t]) for t in self.target_names]
        ).astype(np.float32)

    def importance(self) -> dict[str, dict[str, float]]:
        """Total gain per feature, per target."""
        return {
            t: dict(zip(self.feature_names, b.feature_importance("gain", iteration=self.iterations[t]).astype(float).tolist()))
            for t, b in self.boosters.items()
        }

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        for target, booster in self.boosters.items():
            booster.save_model(directory / f"{target}.txt", num_iteration=self.iterations[target])
        summary = {
            t: {"best_iteration": b.best_iteration, "used_trees": self.iterations[t], "trained_trees": b.num_trees()}
            for t, b in self.boosters.items()
        }
        (directory / "trees.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        (directory / "importance.json").write_text(json.dumps(self.importance(), indent=2), encoding="utf-8")


def load_importance(run_directory: Path) -> dict[str, dict[str, float]]:
    """Gain importance summed over all folds of a cached run, per target."""
    total: dict[str, dict[str, float]] = {}
    for path in sorted((run_directory / "models").glob("fold_*/importance.json")):
        for target, gains in json.loads(path.read_text(encoding="utf-8")).items():
            for feature, gain in gains.items():
                total.setdefault(target, {}).setdefault(feature, 0.0)
                total[target][feature] += gain
    return total
