"""Filtered historical simulation (FHS) scenario generator.

Method
1. Fit a GJR-GARCH(1,1) with Student-t innovations to each stock's daily EUR total log
   returns (Adj Close in data/eur_prices).
   The mean is zero, so no drift is extrapolated from the training window.
2. Standardize each stock's returns by its fitted volatility: z_t = eps_t / sigma_t.
3. Simulate: each path draws whole days of standardized residuals (all stocks on the same
   day, so cross-correlation is kept), then rolls each stock's GARCH variance forward.

Out-of-sample use: fit on the training window only, then simulate from the end of it.
Simulated paths are not conditioned on any realized data after the training end.

Units: fitted models work in percent (arch convention). Public outputs are decimal log returns.

Example (run from the repository root):
    from financial_modeling_101.scenario_generation.fhs import build_fhs, simulate, coverage_check, realized_returns
    model = build_fhs(tickers, "2015-01-01", "2022-12-31")
    paths = simulate(model, horizon=len(realized), n_paths=500, block_length=5, seed=0)
    report = coverage_check(paths, realized_returns(model.tickers, "2023-01-01", "2026-12-31"))
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from arch import arch_model

from financial_modeling_101.data_pipeline.eur_prices import load_eur_prices
from financial_modeling_101.mapping.corporate_action_breaks import CORPORATE_ACTION_BREAKS

RETURN_COLUMN = "Adj Close"  # EUR total-return basis from data/eur_prices (dividends included)

SCALE = 100.0  # arch is more stable with returns in percent
MAX_FILL_DAYS = 5  # longest run of missing dates bridged by carrying the last price forward
MAX_ABS_LOG_RETURN = 0.5  # single-day moves above this (about ±40% in price) are treated as breaks
MAX_PERSISTENCE = 0.999  # GJR alpha + beta + gamma / 2 at or above this is treated as non-stationary


@dataclass
class FHSModel:
    tickers: list[str]
    params: pd.DataFrame  # index: tickers; omega, alpha, gamma, beta, nu (percent units), persistence, converged
    std_resid: np.ndarray  # T x N standardized residuals, aligned on the training dates
    last_sigma2: np.ndarray  # N, conditional variance on the last training day (percent^2)
    last_eps: np.ndarray  # N, last training residual (percent)
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    excluded: list[str] = field(default_factory=list)  # tickers dropped for incomplete data
    flagged: list[str] = field(default_factory=list)  # tickers dropped for a suspected break
    unstable: list[str] = field(default_factory=list)  # tickers dropped for a non-stationary or failed fit


def eur_returns_frame(tickers: list[str], start: str, end: str) -> pd.DataFrame:
    """Daily EUR total log returns on the union of trading dates, for [start, end].

    Reads data/eur_prices (run the data pipeline first). Exchanges close on different
    holidays, so a stock's price is carried forward over up to MAX_FILL_DAYS missing dates.
    Those days show a zero return. Longer gaps stay NaN. The first return in the window
    uses the last price before `start`, which is past data. Returns that span a listed
    corporate-action break (mapping/corporate_action_breaks.py) are NaN.
    """
    closes = {}
    for ticker in tickers:
        prices = load_eur_prices(ticker)
        if prices is None or prices.empty:
            continue
        closes[ticker] = prices[RETURN_COLUMN]
    close = pd.DataFrame(closes).sort_index().ffill(limit=MAX_FILL_DAYS)
    returns = np.log(close).diff()
    for ticker, dates in CORPORATE_ACTION_BREAKS.items():
        if ticker in returns.columns:  # the first return of each new segment spans the break
            returns.loc[returns.index.isin(pd.DatetimeIndex(dates)), ticker] = np.nan
    return returns.loc[start:end]


def fit_fhs(returns: pd.DataFrame, demean: bool = True) -> FHSModel:
    """Fit a zero-mean GJR-GARCH(1,1)-t to each column of a complete log-return frame.

    With demean=True (default), each stock's standardized residuals are shifted to mean 0.
    Otherwise resampling them would carry the training window's average return into every
    simulated path. Set demean=False to keep that historical drift on purpose.
    """
    if returns.isna().any().any():
        raise ValueError("returns must not contain NaN; use eur_returns_frame() to build them")

    rows = []
    std_resid = []
    last_sigma2 = []
    last_eps = []
    for ticker in returns.columns:
        r = returns[ticker].to_numpy() * SCALE
        result = arch_model(r, mean="Zero", vol="GARCH", p=1, o=1, q=1, dist="t").fit(disp="off")
        cond_vol = np.asarray(result.conditional_volatility)
        resid = np.asarray(result.resid)

        rows.append(
            {
                "omega": result.params["omega"],
                "alpha": result.params["alpha[1]"],
                "gamma": result.params["gamma[1]"],
                "beta": result.params["beta[1]"],
                "nu": result.params["nu"],
                "persistence": result.params["alpha[1]"] + result.params["beta[1]"] + result.params["gamma[1]"] / 2,
                "converged": result.convergence_flag == 0,
            }
        )
        z = resid / cond_vol
        std_resid.append(z - z.mean() if demean else z)
        last_sigma2.append(cond_vol[-1] ** 2)
        last_eps.append(resid[-1])

    return FHSModel(
        tickers=list(returns.columns),
        params=pd.DataFrame(rows, index=returns.columns),
        std_resid=np.column_stack(std_resid),
        last_sigma2=np.array(last_sigma2),
        last_eps=np.array(last_eps),
        train_start=returns.index.min(),
        train_end=returns.index.max(),
    )


def build_fhs(
    tickers: list[str],
    start: str,
    end: str,
    min_coverage: float = 0.98,
    max_abs_log_return: float = MAX_ABS_LOG_RETURN,
    demean: bool = True,
) -> FHSModel:
    """Fit FHS on [start, end] using tickers that pass three checks.

    1. Coverage: at least `min_coverage` of the window has a return (data outages).
    2. Full span: data starts and ends within MAX_FILL_DAYS dates of the window edges.
       A late listing would otherwise cut the start of the window for every stock.
       Failures of 1 or 2 are recorded in `model.excluded`.
    3. Breaks: any single-day |log return| above `max_abs_log_return`. These are usually
       unadjusted corporate events. Recorded in `model.flagged`. Days of listed breaks are
       already NaN (eur_returns_frame), so they do not trigger this check.
    4. Stationarity: after the fit, persistence alpha + beta + gamma / 2 below MAX_PERSISTENCE
       and a converged optimizer. Otherwise the simulated variance does not revert over long
       horizons. Recorded in `model.unstable` and removed from the model.

    Days where a kept ticker is still missing (including listed break days) are dropped.
    """
    frame = eur_returns_frame(tickers, start, end)
    coverage = frame.notna().mean()
    n = len(frame)
    leading = frame.notna().to_numpy().argmax(axis=0)  # rows before the first valid return
    trailing = frame.notna().to_numpy()[::-1].argmax(axis=0)  # rows after the last valid return
    full_span = pd.Series((leading <= MAX_FILL_DAYS) & (trailing <= MAX_FILL_DAYS), index=frame.columns)
    full_span &= frame.notna().any()  # a ticker with no data at all has no span

    flagged = [t for t in frame.columns if frame[t].abs().max() > max_abs_log_return]
    excluded = [t for t in frame.columns if coverage[t] < min_coverage or not full_span[t]]
    kept = [t for t in frame.columns if t not in excluded and t not in flagged]
    returns = frame[kept].dropna(how="any")
    if returns.empty or n == 0:
        raise ValueError(f"No complete return data for {start} to {end}")

    model = fit_fhs(returns, demean=demean)
    stable = (model.params["persistence"] < MAX_PERSISTENCE) & model.params["converged"]
    keep = np.flatnonzero(stable.to_numpy())
    model.tickers = [model.tickers[i] for i in keep]
    model.params = model.params.iloc[keep]
    model.std_resid = model.std_resid[:, keep]
    model.last_sigma2, model.last_eps = model.last_sigma2[keep], model.last_eps[keep]
    model.excluded, model.flagged = excluded, flagged
    model.unstable = stable.index[~stable].tolist()
    return model


def _sample_day_indices(
    rng: np.random.Generator, n_paths: int, horizon: int, n_days: int, block_length: int
) -> np.ndarray:
    """Pick training-day indices for each path and step. Blocks keep short-term clustering."""
    if block_length <= 1:
        return rng.integers(0, n_days, size=(n_paths, horizon))

    n_blocks = -(-horizon // block_length)  # ceiling division
    starts = rng.integers(0, n_days - block_length + 1, size=(n_paths, n_blocks))
    idx = starts[:, :, None] + np.arange(block_length)
    return idx.reshape(n_paths, -1)[:, :horizon]


def simulate(
    model: FHSModel,
    horizon: int,
    n_paths: int = 500,
    block_length: int = 1,
    seed: int | None = None,
) -> np.ndarray:
    """Simulate daily log returns, shape (n_paths, horizon, n_stocks), as float32 decimals.

    The first simulated day follows the training end. Memory grows with
    n_paths * horizon * n_stocks * 4 bytes.
    """
    rng = np.random.default_rng(seed)
    p = model.params
    omega = p["omega"].to_numpy()
    alpha = p["alpha"].to_numpy()
    gamma = p["gamma"].to_numpy()
    beta = p["beta"].to_numpy()
    n_days, n_stocks = model.std_resid.shape

    # One-step-ahead variance from the last training day (GJR recursion)
    e = model.last_eps
    sigma2 = omega + alpha * e**2 + gamma * e**2 * (e < 0) + beta * model.last_sigma2
    sigma2 = np.tile(sigma2, (n_paths, 1))

    day_idx = _sample_day_indices(rng, n_paths, horizon, n_days, block_length)
    out = np.empty((n_paths, horizon, n_stocks), dtype=np.float32)
    for h in range(horizon):
        z = model.std_resid[day_idx[:, h]]  # (n_paths, n_stocks), same days across stocks
        eps = np.sqrt(sigma2) * z
        out[:, h, :] = eps / SCALE
        sigma2 = omega + alpha * eps**2 + gamma * eps**2 * (eps < 0) + beta * sigma2
    return out


def realized_returns(tickers: list[str], start: str, end: str) -> pd.DataFrame:
    """Realized EUR log returns for the model's tickers over [start, end], complete days only.

    Pass `model.tickers`, so the columns match the simulated paths.
    """
    return eur_returns_frame(tickers, start, end)[tickers].dropna(how="any")


def coverage_check(paths: np.ndarray, realized: pd.DataFrame) -> pd.DataFrame:
    """Check whether realized returns fall inside the simulated distribution, per stock.

    For each day and stock, the PIT is the share of simulated paths below the realized return.
    Good calibration gives a mean PIT near 0.5 and coverage near 0.90 (5-95%) and 0.50 (25-75%).
    Simulated volatility is the median across paths of each path's standard deviation.
    """
    if paths.shape[1] != len(realized):
        raise ValueError(f"horizon mismatch: paths {paths.shape[1]} days, realized {len(realized)}")
    if paths.shape[2] != realized.shape[1]:
        raise ValueError("paths and realized must have the same stocks, in the same order")

    real = realized.to_numpy()
    pit = (paths < real[None, :, :]).mean(axis=0)  # (horizon, stocks)
    in90 = (pit >= 0.05) & (pit <= 0.95)
    in50 = (pit >= 0.25) & (pit <= 0.75)

    return pd.DataFrame(
        {
            "coverage_90": in90.mean(axis=0),
            "coverage_50": in50.mean(axis=0),
            "mean_pit": pit.mean(axis=0),
            "realized_vol": real.std(axis=0),
            "simulated_vol_median": np.median(paths.std(axis=1), axis=0),
        },
        index=realized.columns,
    )
