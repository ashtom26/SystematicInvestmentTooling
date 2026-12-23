"""Out-of-sample metrics for prediction frames from modeling.dataset.Dataset.frame.

Stock selection only uses the ordering of stocks on each date, so the main metric is the
rank IC: the Spearman correlation between predictions and realized targets across stocks,
computed per date, then averaged over dates.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import rankdata

MIN_STOCKS_PER_DATE = 10


class RankICScorer:
    """Mean daily rank IC of predictions against fixed targets, fast enough for early stopping.

    Groups and target ranks are computed once; each call only ranks the predictions per date.
    """

    def __init__(self, dates: np.ndarray, target: np.ndarray) -> None:
        order = np.argsort(dates, kind="stable")
        sorted_dates = dates[order]
        bounds = np.flatnonzero(np.r_[True, sorted_dates[1:] != sorted_dates[:-1], True])
        self.groups = [order[a:b] for a, b in zip(bounds[:-1], bounds[1:]) if b - a >= MIN_STOCKS_PER_DATE]
        self.target_ranks = [self._centered(rankdata(target[g])) for g in self.groups]

    @staticmethod
    def _centered(ranks: np.ndarray) -> np.ndarray:
        ranks = ranks - ranks.mean()
        norm = np.sqrt((ranks**2).sum())
        return ranks / norm if norm > 0 else ranks * np.nan

    def __call__(self, predictions: np.ndarray) -> float:
        ics = [float(self._centered(rankdata(predictions[g])) @ t) for g, t in zip(self.groups, self.target_ranks)]
        ics = [ic for ic in ics if np.isfinite(ic)]
        return float(np.mean(ics)) if ics else 0.0


def rank_ic_by_date(predictions: pd.DataFrame, target: str) -> pd.Series:
    """Spearman correlation across stocks, per date (dates with too few stocks dropped)."""
    df = predictions[[f"pred_{target}", target]].dropna()
    counts = df.groupby(level="date").size()
    df = df[df.index.get_level_values("date").isin(counts.index[counts >= MIN_STOCKS_PER_DATE])]
    ranks = df.groupby(level="date").rank()
    return ranks.groupby(level="date").apply(lambda g: g.iloc[:, 0].corr(g.iloc[:, 1])).dropna()


def newey_west_tstat(series: pd.Series, lags: int) -> float:
    """t-statistic of the mean with a Newey-West (Bartlett) standard error.

    Daily ICs of h-day targets share up to h - 1 days of returns, so they are autocorrelated.
    summarize uses lags = 2h: with only h - 1 lags the Bartlett weights shrink the large
    low-lag autocovariances and understate the variance (0.209 vs 0.222 for the default
    LightGBM run; 3h lags give 0.218). Uses every date, unlike subsampling every h-th date,
    whose result depends on the starting offset.
    """
    x = series.to_numpy(float)
    n = len(x)
    if n < 2:
        return float("nan")
    d = x - x.mean()
    variance = d @ d / n + 2 * sum((1 - k / (lags + 1)) * (d[k:] @ d[:-k]) / n for k in range(1, min(lags, n - 1) + 1))
    return float(x.mean() / np.sqrt(variance / n)) if variance > 0 else float("nan")


def summarize(predictions: pd.DataFrame, targets: list[str], horizon: int) -> dict[str, dict]:
    """Per target: rank IC statistics, Pearson correlation and RMSE on labelled rows.

    The rank IC t-statistic is Newey-West with 2 * horizon lags (overlapping targets).
    """
    out = {}
    for target in targets:
        labelled = predictions[[f"pred_{target}", target]].dropna()
        ic = rank_ic_by_date(predictions, target)
        out[target] = {
            "rows": int(len(labelled)),
            "dates": int(len(ic)),
            "rank_ic_mean": float(ic.mean()) if len(ic) else float("nan"),
            "rank_ic_std": float(ic.std()) if len(ic) > 1 else float("nan"),
            "rank_ic_hit_rate": float((ic > 0).mean()) if len(ic) else float("nan"),
            "rank_ic_tstat": newey_west_tstat(ic, 2 * horizon),
            "pearson": float(labelled.corr().iloc[0, 1]) if len(labelled) > 1 else float("nan"),
            "rmse": float(np.sqrt(((labelled.iloc[:, 0] - labelled.iloc[:, 1]) ** 2).mean())),
        }
    return out


def format_metrics(metrics: dict[str, dict]) -> str:
    lines = []
    for target, m in metrics.items():
        lines.append(
            f"{target}: rank IC {m['rank_ic_mean']:+.4f} (t {m['rank_ic_tstat']:+.2f}, hit {m['rank_ic_hit_rate']:.0%}, "
            f"{m['dates']} dates) | pearson {m['pearson']:+.4f} | rmse {m['rmse']:.4f}"
        )
    return "\n".join(lines)


def plot_rank_ic(predictions: pd.DataFrame, targets: list[str], ax=None):
    """Cumulative rank IC over time, one line per target."""
    import matplotlib.pyplot as plt

    ax = ax or plt.subplots(figsize=(10, 4))[1]
    for target in targets:
        rank_ic_by_date(predictions, target).cumsum().plot(ax=ax, label=target)
    ax.axhline(0, color="grey", lw=0.8)
    ax.set_title("Cumulative daily rank IC (out of sample)")
    ax.set_ylabel("sum of rank IC")
    ax.legend()
    return ax
