# Filtered Historical Simulation (FHS)

Generates simulated daily return paths for the stock universe. The model is fitted on a training window only (2015–2022). Simulated paths start at the end of the window and use no later data.

Module: [`fhs.py`](fhs.py). Tests and checks are in the [results](#validation-2023-2026-holdout) section.

## Model

**Returns.** For stock $i$ on day $t$, the daily EUR log return is

$$
r_{i,t} = \ln P^{\text{EUR}}_{i,t} - \ln P^{\text{EUR}}_{i,t-1}.
$$

**Volatility filter.** Each stock has a zero-mean GJR-GARCH(1,1) with Student-$t$ innovations, fitted to $100\,r_{i,t}$:

$$
r_{i,t} = \sigma_{i,t} z_{i,t}, \qquad
\sigma_{i,t}^2 = \omega_i + \left(\alpha_i + \gamma_i\,\mathbf{1}_{[r_{i,t-1} < 0]}\right) r_{i,t-1}^2 + \beta_i \sigma_{i,t-1}^2,
$$

with $z_{i,t} \sim t_{\nu_i}$ (standardized). The zero mean avoids extrapolating the training drift.

$\mathbf{1}_{[A]}$ is the indicator: 1 if $A$ is true, else 0. Yesterday's squared return gets weight $\alpha_i$ after an up day and $\alpha_i + \gamma_i$ after a down day. With $\gamma_i > 0$, falls raise volatility more than rises of the same size (leverage effect). GJR stands for Glosten, Jagannathan and Runkle (1993).

**Standardized residuals.** $\hat z_{i,t} = r_{i,t} / \hat\sigma_{i,t}$. These are i.i.d.-like draws that the model filters out of the returns. By default each stock's residuals are demeaned, $\hat z_{i,t} \leftarrow \hat z_{i,t} - \bar{\hat z}_i$. Without this, resampling would carry the training-window average return into every path (`demean=False` keeps that drift).

**Simulation.** For each path $n$ and horizon day $h$:

1. Draw a training day $\tau_{n,h}$, either uniformly or in blocks of length $L$.
2. Take the whole cross-section of standardized residuals on that day, $\hat{\mathbf z}_{\tau_{n,h}} \in \mathbb{R}^{N}$. This keeps the cross-stock correlation without fitting it explicitly.
3. Set $r^{(n)}_{i,h} = \sigma^{(n)}_{i,h}\,\hat z_{i,\tau_{n,h}}$ and update the variance:

$$
\left(\sigma^{(n)}_{i,h+1}\right)^2 = \omega_i + \left(\alpha_i + \gamma_i\,\mathbf{1}_{[r^{(n)}_{i,h} < 0]}\right) \left(r^{(n)}_{i,h}\right)^2 + \beta_i \left(\sigma^{(n)}_{i,h}\right)^2 .
$$

The first step starts from the one-step-ahead variance at the end of the training window.

## Data preparation

- **Source:** `Adj Close` in `data/eur_prices/`, built by `data_pipeline` (run `uv run python -m financial_modeling_101.data_pipeline.run_pipeline` first). These are EUR total returns, with dividends included.
- **FX:** the pipeline converts each price with the last FX rate strictly before its date (no look-ahead). This is enforced with a hard check.
- **Holidays:** exchanges close on different days. A price is carried forward for up to $K = 5$ missing dates. Those days show a zero return. About 2.5% of returns are zero for this reason.
- **Inclusion rules:**
  - *Coverage:* at least 98% of the window has a return. Otherwise the stock has data outages.
  - *Full span:* data starts and ends within $K$ dates of the window edges. Otherwise a late listing would cut the window for every stock; Aena, listed in February 2015, is one example.
  - *Breaks:* returns across a listed corporate-action break (`mapping/corporate_action_breaks.py`) are set to NaN, and those days are dropped. Otherwise, no single-day $|r_{i,t}| > 0.5$ (about ±40% in price): larger moves are usually unadjusted corporate events, and they break the GARCH fit.
  - *Stationarity:* after the fit, persistence $\alpha + \beta + \gamma/2 < 0.999$ and a converged optimizer. Otherwise the simulated variance does not revert over a multi-year horizon (`model.unstable`).

## Validation (2023–2026 holdout)

For each stock and day, the probability integral transform (PIT) is the share of simulated paths below the realized return:

$$
u_{i,h} = \frac{1}{M}\sum_{n=1}^{M} \mathbf{1}_{[r^{(n)}_{i,h} < r^{\text{real}}_{i,h}]},
$$

where $M$ is the number of paths. A well-calibrated model has $\bar u \approx 0.5$, coverage of the 90% band $\approx 0.90$ and coverage of the 50% band $\approx 0.50$.

Results for 194 stocks, 2,049 training days, 1,017 holdout days, 500 paths and block length 5:

| Metric | Target | Result |
|---|---|---|
| Mean PIT $\bar u$ | 0.50 | 0.511 |
| Coverage, 5–95% band | 0.90 | 0.931 |
| Coverage, 25–75% band | 0.50 | 0.532 |
| Simulated / realized volatility, per stock (median) | 1.0 | 1.15 |
| Simulated / realized volatility, equal-weight average | 1.0 | 1.37 (0.0107 vs 0.0078 daily) |

An earlier version, which differed only in not demeaning the residuals, was stable across seeds (1, 2, 3) and block lengths (1, 5, 20). Its 90% coverage stayed within 0.926–0.928.

**Interpretation.**
- **Location** is close to calibrated. $\bar u > 0.5$ because 2023–2026 had a positive drift, while the simulation assumes none.
- **Per-stock bands are slightly too wide.** Simulated volatility is about 15% above realized. The training window includes 2020 and 2022, and the GARCH variance reverts to that higher long-run level.
- **Portfolio volatility is overstated much more** (+37% against +15%). Resampled crisis days from 2020 carry high cross-stock correlation, so the simulated dependence is stronger than in 2023–2026. Keep this in mind for portfolio-level risk.
- This is one realization of about 3.5 years, so it is a sanity check rather than a proof.

## Parameters

| Parameter | Default | Meaning |
|---|---|---|
| `min_coverage` | 0.98 | Minimum share of the window with a return |
| `max_abs_log_return` | 0.5 | Single-day break threshold |
| `MAX_PERSISTENCE` | 0.999 | Fits at or above this persistence are dropped |
| `demean` | True | Remove each stock's training drift from the residuals |
| `MAX_FILL_DAYS` ($K$) | 5 | Longest run of missing dates bridged by carry-forward |
| `block_length` ($L$) | 1 | Length of residual-day blocks; 1 = i.i.d. days |
| `n_paths` | 500 | Simulated paths; memory is $\approx$ `n_paths` × horizon × $N$ × 4 bytes |
| `horizon` | — | Simulated days; set to the length of the holdout to compare |

## Limitations

- **Constant parameters.** GARCH parameters are fixed over the training window. Regime changes are not modelled.
- **Cross-stock dependence is overstated.** Whole days are resampled, so 2020 crisis days, with very high correlation, appear in every path at their historical frequency. Equal-weight volatility is 37% too high on the holdout, against 15% per stock. Portfolio risk and diversification are therefore pessimistic. Possible fixes: DCC-GARCH for time-varying correlation, a training window without 2020, or rescaling paths to a target volatility.
- **Survivorship bias.** The universe is today's index members, so failed or delisted companies are missing. Simulated returns inherit this upward bias.
- **Excluded stocks.** Stocks with incomplete data, unlisted breaks or non-stationary fits are dropped (`model.excluded`, `model.flagged`, `model.unstable`). This narrows the universe.
- **Holiday zeros.** When one exchange is closed, its stocks carry the last price, a zero return. That is about 2.5% of training returns and 2.0% of holdout returns. These zeros lower the fitted volatility slightly and break the joint day structure: a resampled day pairs a zero for one market with real moves for others. Not corrected.
- **Single fit, not walk-forward.** `build_fhs` fits once on the whole training window. For a backtest that rebalances over time, refit on data up to each rebalance date only (an expanding or rolling window). Using one model fitted on later data is look-ahead.
- **Calibration only.** The validation checks marginal calibration of each stock. It does not test portfolio-level results, which need their own backtest.

## Usage

**Runner.** [`run_fhs.py`](run_fhs.py) has `# %%` cells for configuration, fitting, simulating and saving, the calibration check, and a (1, 2) plot. The plot shows the cumulative return fan and the return distribution, real against generated. Run it cell by cell, or from the repository root:

```powershell
uv run python -m financial_modeling_101.scenario_generation.fhs.run_fhs
```

Saved scenarios go to `data/scenarios/*.npz` (`paths`, `tickers`, `dates`, `train_window`). These files are ignored by git.

**API**, from the repository root:

```python
from financial_modeling_101.mapping.stock_universe import stock_universe
from financial_modeling_101.data_pipeline.prices import unique_tickers
from financial_modeling_101.scenario_generation.fhs import build_fhs, simulate, realized_returns, coverage_check

tickers = unique_tickers(stock_universe)
model = build_fhs(tickers, "2015-01-01", "2022-12-31")

real = realized_returns(model.tickers, "2023-01-01", "2026-12-31")
paths = simulate(model, horizon=len(real), n_paths=500, block_length=5, seed=0)
report = coverage_check(paths, real)  # per-stock coverage, mean PIT, volatility
```

`paths` has shape `(n_paths, horizon, n_stocks)` and holds decimal daily log returns.
