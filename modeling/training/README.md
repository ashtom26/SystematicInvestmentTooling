# Training architecture

- `simple_training.py`: train on one window, predict the next.
- `walk_forward.py`: repeat that through time.

Shared pieces live one level up in `modeling/`:
- `dataset.py`: the panel and its targets;
- `evaluation.py`: metrics;
- `experiment.py`: caching;
- `sequence.py`: the CPU trainer for xLSTM and Mamba.

## Data and targets

The panel has one row per stock $i$ and own trading day $t$, holding the 13 features of `features/` (see `features_engineer/README.md`). Rows in the feature warm-up are dropped. With $p_{i,t} = \ln P_{i,t}$ (Adj Close), daily log returns $r_{i,t}$ and horizon $h = 5$:

$$y^{\mathrm{ret}}_{i,t} = (p_{i,t+h} - p_{i,t}) - \frac{1}{|\mathcal{I}_t|}\sum_{j \in \mathcal{I}_t} (p_{j,t+h} - p_{j,t}), \qquad y^{\mathrm{vol}}_{i,t} = \Big(\sum_{k=1}^{h} r_{i,t+k}^2\Big)^{1/2}.$$

$\mathcal{I}_t$ is the set of stocks with a known target on date $t$. The return target is cross-sectionally demeaned (`demean_returns=True`), because stock selection only uses the ordering. Targets never span a corporate-action break (see `features_engineer/README.md`).

**Optional rank target** (`return_transform="rank"`). The model trains on per-date normal scores instead,

$$\tilde y_{i,t} = \Phi^{-1}\Big(\frac{\operatorname{rank}_t(y_{i,t}) - 1/2}{|\mathcal{I}_t|}\Big).$$

These scores bound the influence of outliers and match the rank-IC objective. Evaluation still compares predictions with the untransformed $y$ (`Dataset.Y_eval`). Rank IC is unaffected by the transform, but RMSE is then in mixed units and meaningless. `DataConfig.targets` picks `fwd_ret`, `fwd_vol` or both; sequence models then share one network with two outputs, and LightGBM trains one booster per target.

## Purging

Let $\tau_{i,t}$ be the date of row $t+h$ of stock $i$, i.e. when its target is known, and $\tau_t = \max_j \tau_{j,t}$ over the stocks of date $t$. Demeaning and the rank transform make every label of date $t$ depend on all of them, so with validation and test windows starting at $t_v < t_s$:

- a training row is kept iff $\tau_t < t_v$;
- a validation row is kept iff $\tau_t < t_s$.

No training label therefore depends on a validation or test return. With $h = 5$, this drops the last 5 days before each cut, occasionally 6–7 when exchange holidays differ.

## Simple training

`TrainWindow(train_start, train_end, test_start=None, test_end=None, valid_fraction=0.1)`. The last 10% of the training dates are used for early stopping only. The test window defaults to the day after `train_end` through the last date.

## Walk-forward

On the trading calendar $d_0, d_1, \dots$, with training length $T$ and forward horizon $H$, fold $k$ is:

$$\text{train: } d_{kH}, \dots, d_{T+kH-1} \;\; (\text{expanding: } d_0, \dots), \qquad \text{test: } d_{T+kH}, \dots, d_{T+(k+1)H-1}.$$

Each fold refits a fresh model. Test blocks don't overlap, so each date after $d_{T-1}$ is predicted exactly once.

| `WalkForwardConfig` | Default | Meaning |
|---|---|---|
| `start`, `end` | 2015-01-01, last date | calendar range used |
| `train_window` | 756 | $T$, trading days per training window (about 3 years) |
| `forward_horizon` | 63 | $H$, trading days predicted per fold; folds advance by $H$ |
| `expanding` | False | training windows grow from `start` |
| `valid_fraction` | 0.1 | end of each training window kept for early stopping |
| `max_folds` | None | keep only the last N folds, for quick tests |

## Early stopping

The last `valid_fraction` of each training window (purged) is the validation set. By default, LightGBM rounds and xLSTM/Mamba epochs stop when the mean daily rank IC on it stops improving. LightGBM still keeps at least `min_trees` = 50 trees, because on noisy returns the validation IC often peaks after 1–2 trees by chance. The sequence trainer also logs the validation loss of a constant prediction, the bar a useful network must beat.

## Metrics

The main metric is the daily **rank IC**, the Spearman correlation across stocks:

$$\mathrm{IC}_t = \operatorname{corr}\big(\operatorname{rank}(\hat y_{\cdot,t}),\, \operatorname{rank}(y_{\cdot,t})\big).$$

It is reported with its mean, its hit rate ($\mathrm{IC}_t > 0$) and a t-statistic $\bar{\mathrm{IC}} / \widehat{\mathrm{se}}$. Daily $h$-day targets share $h-1$ days, so consecutive ICs are correlated; $\widehat{\mathrm{se}}$ is the Newey–West standard error with $2h$ lags, over all dates ($h-1$ lags understate it; see `documents/experiments.md`). (Subsampling every $h$-th date instead gave t-stats from 0.1 to 1.6 for one run, depending on the starting day.) Metrics are recomputed from the stored predictions whenever a cached run is loaded. Pearson correlation and RMSE are also reported. Dates with fewer than 10 stocks are skipped.

## Adding a model

Implement three methods (the `Model` protocol in `simple_training.py`):

```python
def fit(self, data: Dataset, train: np.ndarray, valid: np.ndarray | None) -> None: ...
def predict(self, data: Dataset, rows: np.ndarray) -> np.ndarray: ...  # (len(rows), n_targets)
def save(self, directory: Path) -> None: ...
```

Rows are row numbers into `data.X` / `data.Y`. A sequence model can read earlier rows of the same stock: a stock's rows are contiguous and in date order, and `data.position` counts the rows available since the last dropped one (a window never spans the warm-up gap after a corporate-action break). Then call:

```python
run_experiment("my_model", lambda: MyModel(cfg), cfg, data, TrainWindow(...) or WalkForwardConfig(...))
```

## Cache

Results go to `data/model_results/<model>/<simple|walk_forward>/<run_id>/`:
- `spec.json`;
- `predictions.parquet` (with `date_str`);
- `metrics.json`, overall and per fold;
- `models/fold_<k>/`.

`run_id` hashes the model, data and scheme configs plus a fingerprint of the panel's content. Rerunning the same configuration on the same data loads the cache. Code changes are not tracked: set `OVERWRITE = True` in a runner to retrain after editing a model.
