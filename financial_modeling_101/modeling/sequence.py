"""Shared training loop for sequence models (xLSTM, Mamba) on CPU.

A sample is the window of the last `lookback` feature vectors of one stock, ending at row t
(its own trading days only), and its targets at t. A row needs `lookback - 1` consecutive
earlier rows of the same stock (Dataset.position); rows without them get NaN predictions.

Network: Linear(features -> d_model) -> backbone (B, L, d) -> LayerNorm -> last step ->
Dropout -> Linear(d -> n_targets). Features and targets are standardized with training-row
statistics only; the loss is the MSE averaged over targets, so one network serves one or
several targets. Early stopping monitors the validation rank IC (mean over targets, default)
or the validation loss, and restores the best epoch.
"""

from __future__ import annotations

import copy
import time
from collections.abc import Callable
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from pydantic import BaseModel, ConfigDict, Field
from torch import nn

from financial_modeling_101.modeling.dataset import Dataset
from financial_modeling_101.modeling.evaluation import RankICScorer

Z_CLIP = 10.0  # standardized features are clipped to [-Z_CLIP, Z_CLIP]


class SequenceTrainingConfig(BaseModel):
    """Training settings shared by all sequence models."""

    model_config = ConfigDict(frozen=True)

    lookback: int = Field(60, ge=2)  # trading days per input window
    batch_size: int = Field(512, ge=1)
    max_epochs: int = Field(10, ge=1)
    patience: int = Field(2, ge=1)  # epochs without validation improvement before stopping
    early_stopping_metric: Literal["rank_ic", "loss"] = "rank_ic"
    learning_rate: float = Field(1e-3, gt=0)
    weight_decay: float = Field(1e-4, ge=0)
    dropout: float = Field(0.1, ge=0, lt=1)
    samples_per_epoch: int | None = Field(100_000, ge=1)  # random training rows per epoch (CPU budget); None = all
    seed: int = 0
    num_threads: int | None = None  # torch CPU threads; None = torch default


class SequenceNet(nn.Module):
    def __init__(self, n_features: int, n_targets: int, d_model: int, backbone: nn.Module, dropout: float) -> None:
        super().__init__()
        self.embed = nn.Linear(n_features, d_model)
        self.backbone = backbone
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(d_model, n_targets))

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: (B, L, F)
        h = self.backbone(self.embed(x))  # (B, L, d)
        return self.head(self.norm(h[:, -1]))  # (B, n_targets)


class SequenceModel:
    """Implements modeling.training.simple_training.Model for any (B, L, d) -> (B, L, d) backbone."""

    def __init__(
        self, training: SequenceTrainingConfig, d_model: int, build_backbone: Callable[[], nn.Module], name: str
    ) -> None:
        self.training, self.d_model, self.build_backbone, self.name = training, d_model, build_backbone, name
        self.net: SequenceNet | None = None
        self.history: list[dict] = []

    # --- data -------------------------------------------------------------------------------
    def _eligible(self, data: Dataset, rows: np.ndarray) -> np.ndarray:
        return rows[data.position[rows] >= self.training.lookback - 1]

    def _windows(self, rows: np.ndarray) -> torch.Tensor:
        offsets = np.arange(-self.training.lookback + 1, 1)
        return torch.from_numpy(self._x[rows[:, None] + offsets])  # (B, L, F); rows of one stock are contiguous

    def _prepare(self, data: Dataset, train: np.ndarray) -> None:
        x_train = data.X[train]
        self.x_mean, self.x_std = np.nanmean(x_train, axis=0), np.nanstd(x_train, axis=0) + 1e-8
        self.y_mean, self.y_std = data.Y[train].mean(axis=0), data.Y[train].std(axis=0) + 1e-8
        self._standardize(data)

    def _standardize(self, data: Dataset) -> None:
        x = np.clip((data.X - self.x_mean) / self.x_std, -Z_CLIP, Z_CLIP)
        self._x = np.nan_to_num(x).astype(np.float32)

    # --- Model protocol -----------------------------------------------------------------------
    def fit(self, data: Dataset, train: np.ndarray, valid: np.ndarray | None) -> None:
        cfg = self.training
        torch.manual_seed(cfg.seed)
        rng = np.random.default_rng(cfg.seed)
        if cfg.num_threads:
            torch.set_num_threads(cfg.num_threads)
        train = self._eligible(data, train)
        valid = self._eligible(data, valid) if valid is not None else np.array([], dtype=int)
        self._prepare(data, train)
        y = ((data.Y - self.y_mean) / self.y_std).astype(np.float32)

        self.net = SequenceNet(len(data.feature_names), len(data.target_names), self.d_model, self.build_backbone(), cfg.dropout)
        optimizer = torch.optim.AdamW(self.net.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
        best_score, best_state, stale = -np.inf, None, 0
        self.history = []
        # Loss of always predicting the training mean: the bar a useful network must beat.
        baseline = float((y[valid] ** 2).mean()) if len(valid) else np.nan
        scorers = [RankICScorer(data.dates[valid], y[valid, j]) for j in range(y.shape[1])] if len(valid) else []
        for epoch in range(cfg.max_epochs):
            started = time.perf_counter()
            self.net.train()
            n = min(len(train), cfg.samples_per_epoch or len(train))
            order = rng.choice(train, size=n, replace=False)
            train_loss = 0.0
            for i in range(0, n, cfg.batch_size):
                batch = order[i : i + cfg.batch_size]
                loss = nn.functional.mse_loss(self.net(self._windows(batch)), torch.from_numpy(y[batch]))
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                optimizer.step()
                train_loss += loss.item() * len(batch)
            valid_loss, valid_ic = self._validate(valid, y, scorers) if len(valid) else (np.nan, np.nan)
            self.history.append(
                {
                    "epoch": epoch,
                    "train_loss": train_loss / n,
                    "valid_loss": valid_loss,
                    "valid_constant_loss": baseline,
                    "valid_rank_ic": valid_ic,
                    "seconds": time.perf_counter() - started,
                }
            )
            print(
                f"    {self.name} epoch {epoch + 1}: train {train_loss / n:.4f} | valid {valid_loss:.4f} "
                f"(constant {baseline:.4f}) | valid rank IC {valid_ic:+.4f} | {time.perf_counter() - started:.0f}s"
            )
            if not len(valid):
                continue
            score = valid_ic if cfg.early_stopping_metric == "rank_ic" else -valid_loss
            if score > best_score + 1e-6:
                best_score, best_state, stale = score, copy.deepcopy(self.net.state_dict()), 0
            else:
                stale += 1
                if stale >= cfg.patience:
                    break
        if best_state is not None:
            self.net.load_state_dict(best_state)

    @torch.no_grad()
    def _validate(self, rows: np.ndarray, y: np.ndarray, scorers: list[RankICScorer]) -> tuple[float, float]:
        """Validation MSE (standardized units) and mean daily rank IC, averaged over targets."""
        self.net.eval()
        step = 4 * self.training.batch_size
        pred = np.concatenate([self.net(self._windows(rows[i : i + step])).numpy() for i in range(0, len(rows), step)])
        loss = float(((pred - y[rows]) ** 2).mean())
        return loss, float(np.mean([scorer(pred[:, j]) for j, scorer in enumerate(scorers)]))

    @torch.no_grad()
    def predict(self, data: Dataset, rows: np.ndarray) -> np.ndarray:
        self._standardize(data)  # the fitted statistics applied to this dataset
        self.net.eval()
        out = np.full((len(rows), len(data.target_names)), np.nan, dtype=np.float32)
        ok = np.flatnonzero(data.position[rows] >= self.training.lookback - 1)
        for i in range(0, len(ok), 4 * self.training.batch_size):
            idx = ok[i : i + 4 * self.training.batch_size]
            out[idx] = self.net(self._windows(rows[idx])).numpy()
        self._x = None  # free the standardized copy; walk-forward keeps every fold's model
        return out * self.y_std + self.y_mean

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": self.net.state_dict(),
                "x_mean": self.x_mean,
                "x_std": self.x_std,
                "y_mean": self.y_mean,
                "y_std": self.y_std,
                "history": self.history,
            },
            directory / "model.pt",
        )
