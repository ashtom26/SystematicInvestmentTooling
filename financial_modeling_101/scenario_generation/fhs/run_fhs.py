"""Generate FHS scenarios from data/eur_prices and compare them with realized data.

Run cell by cell (# %%) in PyCharm or VS Code, or as a script from the repository root:
    uv run python -m financial_modeling_101.scenario_generation.fhs.run_fhs
Run the data pipeline first: uv run python -m financial_modeling_101.data_pipeline.run_pipeline
"""

# %% Configuration
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from financial_modeling_101.data_pipeline.prices import DATA_DIR, unique_tickers
from financial_modeling_101.mapping.stock_universe import stock_universe
from financial_modeling_101.scenario_generation.fhs import build_fhs, coverage_check, realized_returns, simulate

INDEXES = None  # None = all indices in stock_universe, or e.g. ["CAC 40", "AEX"]
TRAIN_START, TRAIN_END = "2015-01-01", "2022-12-31"
TEST_START, TEST_END = "2023-01-01", "2026-12-31"  # realized data to compare against
HORIZON_DAYS = None  # None = length of the test window; set an int to simulate beyond the data
N_PATHS = 500
BLOCK_LENGTH = 5  # days per resampled residual block; 1 = i.i.d. days
SEED = 0
SAVE = True  # write paths to data/scenarios/ (about n_paths x horizon x stocks x 4 bytes)
PLOT_TICKER = None  # a ticker such as "AI.PA", or None for the equal-weight average

chosen = {k: v for k, v in stock_universe.items() if INDEXES is None or k in INDEXES}
tickers = unique_tickers(chosen)
print(f"{len(tickers)} tickers from {list(chosen)}")

# %% Fit on the training window only
model = build_fhs(tickers, TRAIN_START, TRAIN_END)
print(f"fitted {len(model.tickers)} stocks on {model.train_start.date()} -> {model.train_end.date()}")
print(f"excluded (coverage): {len(model.excluded)} | flagged (breaks): {model.flagged} | unstable fits: {model.unstable}")

# %% Simulate and save
realized = realized_returns(model.tickers, TEST_START, TEST_END)
horizon = HORIZON_DAYS or len(realized)
dates = (
    realized.index[:horizon]
    if horizon <= len(realized)
    else pd.bdate_range(model.train_end + pd.Timedelta(days=1), periods=horizon)
)
paths = simulate(model, horizon=horizon, n_paths=N_PATHS, block_length=BLOCK_LENGTH, seed=SEED)
print(f"paths {paths.shape} ({paths.nbytes / 1e6:.0f} MB), {dates[0].date()} -> {dates[-1].date()}")

if SAVE:
    out_dir = DATA_DIR / "scenarios"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path: Path = out_dir / f"fhs_train{TRAIN_END}_h{horizon}_p{N_PATHS}_b{BLOCK_LENGTH}_s{SEED}.npz"
    np.savez(
        out_path,
        paths=paths,  # decimal daily log returns, (n_paths, horizon, n_stocks)
        tickers=np.array(model.tickers),
        dates=np.array([d.date().isoformat() for d in dates]),
        train_window=np.array([TRAIN_START, TRAIN_END]),
    )
    print(f"saved {out_path}")

# %% Calibration check against realized returns (needs horizon <= test window)
if horizon <= len(realized):
    report = coverage_check(paths, realized.iloc[:horizon])
    print(report[["coverage_90", "coverage_50", "mean_pit"]].mean().round(3).to_dict())
    ratio = (report["simulated_vol_median"] / report["realized_vol"]).median()
    print(f"simulated / realized volatility (median): {ratio:.3f}")

# %% Plot: time series (left) and distribution (right), real vs generated
if PLOT_TICKER is None:
    sim_daily = paths.mean(axis=2)  # equal-weight average of daily log returns, per path
    real_daily = realized.iloc[:horizon].mean(axis=1).to_numpy() if horizon <= len(realized) else None
    label = f"equal-weight average of {len(model.tickers)} stocks"
else:
    j = model.tickers.index(PLOT_TICKER)
    sim_daily = paths[:, :, j]
    real_daily = realized[PLOT_TICKER].iloc[:horizon].to_numpy() if horizon <= len(realized) else None
    label = PLOT_TICKER

sim_cum = np.cumsum(sim_daily, axis=1)
q05, q25, q50, q75, q95 = np.percentile(sim_cum, [5, 25, 50, 75, 95], axis=0)

fig, (ax_ts, ax_dist) = plt.subplots(1, 2, figsize=(14, 5))

ax_ts.fill_between(dates, q05, q95, alpha=0.2, color="tab:blue", label="simulated 5-95%")
ax_ts.fill_between(dates, q25, q75, alpha=0.35, color="tab:blue", label="simulated 25-75%")
ax_ts.plot(dates, q50, color="tab:blue", lw=1, label="simulated median")
for k in range(min(3, N_PATHS)):
    ax_ts.plot(dates, sim_cum[k], color="tab:blue", lw=0.5, alpha=0.6)
if real_daily is not None:
    ax_ts.plot(dates, np.cumsum(real_daily), color="black", lw=1.5, label="realized")
ax_ts.set_title(f"Cumulative log return (EUR): {label}")
ax_ts.set_ylabel("cumulative log return")
ax_ts.legend(loc="upper left", fontsize=8)

sim_flat = sim_daily.ravel()
edges = np.linspace(np.percentile(sim_flat, 0.1), np.percentile(sim_flat, 99.9), 80)
ax_dist.hist(sim_flat, bins=edges, density=True, alpha=0.5, color="tab:blue",
             label=f"simulated (std {sim_flat.std():.4f}, kurt {pd.Series(sim_flat).kurt():.1f})")
if real_daily is not None:
    ax_dist.hist(real_daily, bins=edges, density=True, histtype="step", color="black", lw=1.5,
                 label=f"realized (std {real_daily.std():.4f}, kurt {pd.Series(real_daily).kurt():.1f})")
ax_dist.set_yscale("log")
ax_dist.set_title("Daily log return distribution (log density)")
ax_dist.set_xlabel("daily log return")
ax_dist.legend(fontsize=8)

fig.suptitle(f"FHS: train {TRAIN_START} to {TRAIN_END}, {N_PATHS} paths, block {BLOCK_LENGTH}")
fig.tight_layout()
plt.show()
