# Baseline features

`features.py` computes per-stock features from `data/eur_prices`. `run_features.py` writes one parquet per stock to `features/<ticker>.parquet`; the modeling code reads these files directly.

```powershell
uv run python -m financial_modeling_101.features_engineer.run_features                          # all stocks in mapping/stock_universe.py
uv run python -m financial_modeling_101.features_engineer.run_features --indexes "CAC 40" AEX   # some indices
uv run python -m financial_modeling_101.features_engineer.run_features --tickers AI.PA
```

## Definitions

Let $P_t$ be the Adj Close of a stock on its own trading day $t$, $V_t$ its volume and $R_t = H_t - L_t$ its daily range (High − Low).

| Column | Formula |
|---|---|
| `ret_{x}d`, $x \in \{1, 5, 10\}$ | $\ln(P_t / P_{t-x})$ |
| `close_ewma_dev_{h}`, $h \in \{5, 10, 100\}$ | $(P_t - E_h(P)_t)/E_h(P)_t$ |
| `volume_ewma_dev_{h}` | same with $V_t$ |
| `range_ewma_dev_{h}` | same with $R_t$ |
| `rsi_14` | $100 - 100/(1 + G_t/L_t)$ |

**EWMA** with span $h$: $E_h(x)_t = \alpha x_t + (1-\alpha) E_h(x)_{t-1}$ with $\alpha = 2/(h+1)$ and $E_h(x)_0 = x_0$. The deviation is NaN for the first $h-1$ rows. It is bounded below by $-1$ and above by $(1-\alpha)/\alpha = (h-1)/2$.

**RSI** (Wilder): with $\Delta_t = P_t - P_{t-1}$,

$$G_t = \tfrac{1}{14}\max(\Delta_t, 0) + \tfrac{13}{14}G_{t-1}, \qquad L_t = \tfrac{1}{14}\max(-\Delta_t, 0) + \tfrac{13}{14}L_{t-1}.$$

$\mathrm{RSI} = 100$ when $L_t = 0$. RSI is NaN for the first 14 rows.

## Choices

- **Zero-volume rows are dropped first.** All 2,195 of them have flat OHLC; they are holiday rows, trading suspensions (BMPS.MI in 2017) and placeholder history (STLAP.PA before 2021-01-18: 1,545 rows at one constant price). Modeling targets use the same cleaned rows.
- **Corporate-action breaks.** `mapping/corporate_action_breaks.py` lists 8 dates where Adj Close jumps because Yahoo didn't adjust a corporate action (VIV.PA, BMPS.MI, SPM.MI, ORSTED.CO). Features are computed per segment between breaks, so each segment restarts its warm-up and no return or EWMA spans a break.
- **No look-ahead.** Each value at $t$ uses only rows $\le t$ of the same stock. Truncating the history at $t$ leaves every value up to $t$ unchanged; this was checked.
- **Adj Close** is used for returns, RSI and the Close EWMA. Close drops on ex-dividend days. Yahoo's backward re-scaling of Adj Close is a constant factor, so it cancels in every ratio.
- **Scale-free.** Every feature is a log return, a ratio or an oscillator, so one model can be pooled across stocks and years.
- **Own calendar.** Features follow each stock's own trading days, so other exchanges' holidays add no zero returns.
- **No volatility level.** `range_ewma_dev_h` compares today's range with its own average, so the level of volatility is not encoded. Add for example $R_t/P_t$ if a volatility target needs it.
