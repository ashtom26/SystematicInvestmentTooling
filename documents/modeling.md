# Modeling: adding a time-series foundation model

_Last updated: 2026-12-21_

How to plug a pretrained forecaster (Chronos-2, or Chronos-3) into `modeling/`, next to LightGBM, xLSTM and Mamba. Background and roles: research notes §5 and `C:\Users\thoma\research\foundation_models\foundation_model_summary.html`.

## 1. Which model

| Model id | Size | Package | Notes |
|---|---|---|---|
| `autogluon/chronos-2-small` | 28M | `chronos-forecasting>=2.0` | Start here on CPU |
| `amazon/chronos-2` | 120M | `chronos-forecasting>=2.0` | Paper model; context up to 8,192, horizon up to 1,024 |
| `amazon/chronos-3-tiny` / `-mini` | 25M / 46M | `chronos-forecasting>=3.0` | Released December 2026; README says tiny is fastest on CPU. Not yet reviewed in the notes. |

- **Zero-shot first.** Use the models as published, with no training. Fine-tuning comes later (research notes §5.3, phase 7).
- **CPU.** This machine has no usable GPU. The Chronos-2 card says CPU inference is supported but gives GPU speeds only (about 300 series/s on an A10G).

## 2. Install

```powershell
uv add --optional modeling "chronos-forecasting>=2.0" --no-sync
```

```powershell
uv sync --all-extras --dry-run
```

```powershell
uv sync --all-extras
```

- **Check the dry run first.** Make sure it doesn't replace the installed torch (2.11 cu128). If it does, pin torch in `pyproject.toml` first.
- **Weights.** They download from Hugging Face on first use: about 0.1 GB for the 28M model and 0.5 GB for the 120M one. They are cached in `%USERPROFILE%\.cache\huggingface`.

## 3. Code changes

Add `modeling/chronos/` with `model.py`, `run_chronos.py` and `README.md`, like the other model folders. Nothing in `training/`, `dataset.py` or `experiment.py` has to change, except the optional weekly evaluation below.

```python
class ChronosConfig(BaseModel):
    model_id: str = "autogluon/chronos-2-small"
    series: Literal["log_price", "log_return"] = "log_price"  # what the model sees
    context_length: int = 512                                 # trading days of history per forecast
    quantile_levels: list[float] = [0.1, 0.5, 0.9]
    batch_series: int = 256                                   # series per predict_df call
    device: str = "cpu"

class ChronosModel:                        # implements the Model protocol
    def fit(self, data, train, valid): ... # zero-shot: nothing to fit (fine-tuning later)
    def predict(self, data, rows): ...     # one forecast per row (stock i, date t)
    def save(self, directory): ...         # write the config only (weights are public)
```

The series come from `data/eur_prices` (Adj Close), not from `features/`. `Dataset` already holds the tickers and dates of each row; `predict` loads each stock's prices once and cuts the context at $t$.

**Required change, prediction cost.** Each test row is a separate forecast. A full walk-forward has about 520K rows, which is too many for a CPU. Add an option to predict and evaluate only on weekly rebalance dates (for example, the last trading day of each week): about 105K forecasts. This is one filter on the test rows in `simple_training.split_rows`, enabled by a field in `TrainWindow` / `WalkForwardConfig`.

## 4. Inputs

`Chronos2Pipeline.predict_df` takes a long DataFrame, one row per series and time step:

| Column | Content |
|---|---|
| `id` | one id per (stock, forecast date), e.g. `"AI.PA@2024-03-15"`, so each forecast gets its own context |
| `timestamp` | regular steps; stock calendars have holidays, so use a synthetic business-day range or check how irregular dates are handled |
| `target` | $\ln P$ (default) or the daily log return, the last `context_length` rows up to $t$ |
| past covariates (optional) | extra columns, e.g. the 13 features, or index and FX returns, as "related series" (role D, notes §5.1) |

```python
from chronos import Chronos2Pipeline
pipeline = Chronos2Pipeline.from_pretrained("autogluon/chronos-2-small", device_map="cpu")
pred = pipeline.predict_df(context_df, prediction_length=5, quantile_levels=[0.1, 0.5, 0.9],
                           id_column="id", timestamp_column="timestamp", target="target")
```

There are no known-future covariates for stocks (`future_df=None`).

## 5. Outputs and mapping to the targets

`pred` has one row per `id` and future step, with a point forecast and one column per quantile level. The README doesn't list the column names, so print `pred.columns` on the first run. With `series="log_price"`, take step 5 and subtract $p_t$:

| Target | From the forecast of $p_{t+5}$ |
|---|---|
| `fwd_ret_5d` | $q_{0.5} - p_t$, then demeaned across stocks per date (like the target) |
| `fwd_vol_5d` | $(q_{0.9} - q_{0.1}) / 2.563$, the standard deviation implied for a normal distribution |

- **Forecast the level, not returns.** Forecasting the level $p_{t+5}$ gives quantiles of the 5-day return directly. Quantiles of daily returns don't add up over 5 days.
- **Extra columns.** Keep the full quantiles as extra columns in the predictions file. They are useful later for CVaR.

## 6. Evaluation and pitfalls

- **Same comparison.** Use the same `run_experiment` cache and the same rank IC as LightGBM, xLSTM and Mamba, on identical test dates (weekly filter applied to all models).
- **Leakage.** The Chronos-2 training corpus has no financial series according to its paper, but it was released in October 2025. Report results after that date separately as the clean test.
- **Effort.** About 1 day for `model.py` and the runner, plus the weekly filter. Zero-shot runs take hours on CPU for a full walk-forward, so begin with `max_folds` or a few indices.
- **Stop rule** (notes §5.3): if zero-shot Chronos adds nothing to LightGBM, HAR and GARCH on volatility, stop the foundation-model track.
