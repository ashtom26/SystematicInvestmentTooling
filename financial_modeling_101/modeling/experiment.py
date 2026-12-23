"""Run a model under a training scheme and cache the results on disk.

Layout: data/model_results/<model>/<simple|walk_forward>/<run_id>/
    spec.json            model, data and scheme configs, data end date, creation time
    predictions.parquet  date, date_str, ticker, fold, pred_<target>, <target> (realized)
    metrics.json         out-of-sample metrics, overall and per fold
    models/fold_<k>/     what each fitted model saves

run_id is a hash of the spec (without the creation time), which includes a fingerprint of the
panel's content. The same configuration on the same data loads the cached run instead of
retraining, unless overwrite=True. Code changes are not tracked: retrain with overwrite=True.
Metrics are recomputed from the cached predictions on every load, so they always follow the
current evaluation code.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from pydantic import BaseModel

from financial_modeling_101.data_pipeline.prices import DATA_DIR
from financial_modeling_101.modeling.dataset import Dataset
from financial_modeling_101.modeling.evaluation import format_metrics, summarize
from financial_modeling_101.modeling.training.simple_training import Model, TrainWindow, train_on_window
from financial_modeling_101.modeling.training.walk_forward import WalkForwardConfig, run_walk_forward

RESULTS_DIR = DATA_DIR / "model_results"


@dataclass
class RunResult:
    directory: Path
    predictions: pd.DataFrame
    metrics: dict
    cached: bool


def _spec(model_name: str, model_config: BaseModel, data: Dataset, scheme: TrainWindow | WalkForwardConfig) -> dict:
    return {
        "model": model_name,
        "model_config": model_config.model_dump(mode="json"),
        "data_config": data.config.model_dump(mode="json"),
        "data_last_date": str(data.calendar[-1].date()),
        "data_fingerprint": data.fingerprint(),
        "scheme": "simple" if isinstance(scheme, TrainWindow) else "walk_forward",
        "scheme_config": scheme.model_dump(mode="json"),
    }


def run_directory(spec: dict) -> Path:
    run_id = hashlib.sha1(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:10]
    return RESULTS_DIR / spec["model"] / spec["scheme"] / run_id


def save_predictions(predictions: pd.DataFrame, path: Path) -> None:
    out = predictions.reset_index()
    out.insert(1, "date_str", out["date"].dt.strftime("%Y-%m-%d"))
    out.to_parquet(path, index=False)


def load_predictions(path: Path) -> pd.DataFrame:
    return pd.read_parquet(path).drop(columns="date_str").set_index(["date", "ticker"])


def _metrics(predictions: pd.DataFrame, folds: list[dict], data: Dataset) -> dict:
    """Out-of-sample metrics overall and per fold (fold info dicts get a "metrics" entry)."""
    horizon = data.config.horizon
    for info in folds:
        info["metrics"] = summarize(predictions[predictions["fold"] == info["fold"]], data.target_names, horizon)
    return {"overall": summarize(predictions, data.target_names, horizon), "folds": folds}


def run_experiment(
    model_name: str,
    model_factory: Callable[[], Model],
    model_config: BaseModel,
    data: Dataset,
    scheme: TrainWindow | WalkForwardConfig,
    overwrite: bool = False,
) -> RunResult:
    """Train (or load from cache), evaluate out of sample and save everything."""
    spec = _spec(model_name, model_config, data, scheme)
    directory = run_directory(spec)
    if (directory / "metrics.json").exists() and not overwrite:
        print(f"cached run: {directory}")
        predictions = load_predictions(directory / "predictions.parquet")
        folds = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))["folds"]
        metrics = _metrics(predictions, folds, data)
        (directory / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        print(format_metrics(metrics["overall"]))
        return RunResult(directory, predictions, metrics, cached=True)

    print(f"training {model_name} ({spec['scheme']}) -> {directory}")
    if isinstance(scheme, TrainWindow):
        result = train_on_window(model_factory(), data, scheme)
        models, predictions, folds = [result.model], result.predictions.assign(fold=0), [{"fold": 0, **result.info}]
    else:
        wf = run_walk_forward(model_factory, data, scheme)
        models, predictions, folds = wf.models, wf.predictions, wf.folds

    metrics = _metrics(predictions, folds, data)

    directory.mkdir(parents=True, exist_ok=True)
    for k, model in enumerate(models):
        model.save(directory / "models" / f"fold_{k:03d}")
    save_predictions(predictions, directory / "predictions.parquet")
    spec["created_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    (directory / "spec.json").write_text(json.dumps(spec, indent=2), encoding="utf-8")
    (directory / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(format_metrics(metrics["overall"]))
    return RunResult(directory, predictions, metrics, cached=False)
