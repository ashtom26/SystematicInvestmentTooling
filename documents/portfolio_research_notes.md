# Portfolio research notes

_Last updated: 2026-12-21_

Plan: (1) visualize prices, (2) feature engineering, (3) portfolio optimization: standard, RL, JEPA.

---

## 0. Target setup (all parameters)

| Parameter | Default |
|---|---|
| Capital | 15,000 € |
| Positions | 50 |
| Weight bounds | 1% – 5% (150 € – 750 €) |
| Rebalancing | weekly |
| Costs | per-order fee + proportional (bps) + spread |
| Universe | 230 tickers (`mapping/stock_universe.py`) |
| History | 2015-01-01 → today (`data/raw_prices/`, EUR in `data/eur_prices/`) |

**Feasibility.** 50 × 1% = 50% ≤ 100% ≤ 50 × 5% = 250%, so the bounds are feasible.

**Practical constraints found in the data:**
- **Currencies are mixed.** `.ST` is in SEK, `.CO` in DKK and `.OL` in NOK; the rest are in EUR. FX rates are cached in `data/fx/`. `data_pipeline.eur_prices` converts prices using the last rate strictly *before* each stock date, so there's no look-ahead.
- **Integer shares.** About 6 names are above 750 €/share and can't be held under the 5% cap: MAERSK-A/B, ASML, RMS, ARGX and ADYEN. Many more are above 150 €, so they can't hit exactly 1%. The optimizer needs a lot-size-aware rounding step.
- **Adjusted prices.** Use `Adj Close` (EUR total return) for returns only; size share counts on `Close Unadjusted` (actual traded price).
- **Fixed fees dominate at this size.** Example: a 2 € fee on a 150 € order is 1.3%. Weekly rebalancing needs a turnover penalty or no-trade bands.
- **Survivorship bias.** The universe is today's index constituents, so a backtest from 2015 is biased upward. Mitigate by excluding a stock from dates before it joined the index, or keep this caveat attached to every result.
- **Universe drift.** The pipeline's `universe` step re-scrapes Wikipedia and rewrites `mapping/stock_universe.py` on every default run. Members that leave an index keep their parquet files and metadata entries, because steps merge and never delete. Results can change between runs without notice. Use `--steps raw fx eur` for a stable universe, and review the `stock_universe.py` diff before committing it. Historical membership dates are not recorded.
- **Split records.** `Close Unadjusted` undoes Yahoo's split-adjusted `Close` using Yahoo's `Stock Splits` records. 56 tickers have splits; 45 records are non-standard (bonus shares such as 1.1 for AI.PA, consolidations below 1, merger ratios such as 0.004 for A5G.IR). A missing or wrong record shifts all earlier `Close Unadjusted` values by that ratio. Corporate events Yahoo doesn't record show up as single-day breaks; STLAP.PA, BMPS.MI and SPM.MI are flagged and excluded by FHS for this reason. Spot-check a ticker's split records against its investor-relations page before sizing trades from old prices.
- **Calendar gaps.** Gaps in `data/raw_prices_metadata.json` are mostly single days shared by a whole exchange, which points to a calendar vs Yahoo mismatch rather than lost data.

---

## 1. Visualization

Plotting every series one by one doesn't scale to 230 tickers. Use summary views with drill-down instead.

| View | Purpose |
|---|---|
| Data-quality heatmap (ticker × month, missing sessions) | Read from `raw_prices_metadata.json` |
| Cross-section table: 1W/1M/3M/6M/1Y return, vol, max DD, score; sortable | Main screening view |
| Risk/return scatter, coloured by index/sector | Spot outliers; click to see the price chart |
| Clustered correlation heatmap (hierarchical) | Find redundant names; feeds diversification |
| Rank-over-time heatmap of scores | Check signal stability and turnover |

Tooling: Plotly with a single-page Streamlit app (filters plus drill-down). A notebook works for the first version.

---

## 2. Feature engineering

**Volatility.** Range-based estimators are more efficient than close-to-close:
- Parkinson (1980): σ² = E[(ln H/L)²] / (4 ln 2). Your idea of EWMA(High) − EWMA(Low) is a smoothed range, so it's close to this. Prefer EWMA of (ln H/L)², which is scale-free.
- Garman–Klass (1980) uses OHLC. Rogers–Satchell (1991) is robust to drift. Yang–Zhang (2000) handles overnight gaps.
- EWMA close-to-close (RiskMetrics, λ ≈ 0.94 daily), and ATR (Wilder).

**Trend / momentum.**
- EWMA crossover (fast − slow), normalized by vol; MACD.
- Time-series momentum (Moskowitz, Ooi, Pedersen 2012).
- Cross-sectional momentum 12-1 (Jegadeesh, Titman 1993), and 1M short-term reversal.
- Risk-adjusted momentum: return / vol over each horizon.

**Risk.** Max drawdown, downside deviation, CVaR, beta vs index.

**Vol-based weighting.** Inverse vol, risk parity, vol targeting (Moreira, Muir 2017).

**Validation.** Measure the information coefficient (IC), i.e. the rank correlation of each feature with forward 1W returns, by date. Use only data up to t−1 for decisions at t.

---

## 3. Portfolio optimization

### 3.1 Standard optimization

| Method | Note |
|---|---|
| Mean–variance (Markowitz 1952) | Very sensitive to errors in estimated returns |
| Shrinkage covariance (Ledoit, Wolf 2004) | Use this by default for any covariance-based method |
| Min-variance / max-Sharpe | Min-variance needs no return forecast |
| Risk parity / ERC (Maillard, Roncalli, Teiletche 2010) | Robust, needs no return forecast |
| HRP (López de Prado 2016) | Clustering-based, stable with many assets |
| 1/N (DeMiguel, Garlappi, Uppal 2009) | Hard-to-beat benchmark; always compare against it |
| Black–Litterman (1992) | Blend scores (as views) with a prior |
| CVaR (Rockafellar, Uryasev 2000) | Formulated as an LP; tail-risk focused |

**Your constraints as a model.** Cardinality plus bounds is a mixed-integer program:
- z_i ∈ {0,1}, 0.01·z_i ≤ w_i ≤ 0.05·z_i, Σz_i = 50, Σw_i = 1.
- Costs: linear turnover penalty λ·Σ|w − w_prev| (convex). Fixed fees need binary trade indicators.
- Solvers: cvxpy with HiGHS or SCIP (free).
- Faster heuristic: rank by score, take the top 50, then solve continuously within the bounds.

**From score to expected return.** α_i = IC · σ_i · z-score_i (Grinold).

**Libraries.** cvxpy, PyPortfolioOpt, Riskfolio-Lib, skfolio.

**Backtest.** Walk-forward and weekly, with costs and integer shares. Benchmarks: 1/N, inverse vol, and the index.

### 3.2 Reinforcement learning

**Formulation.**
- State: features plus current weights.
- Action: target weights, via softmax and then projection onto the bounds.
- Reward: net log return after costs, or the differential Sharpe ratio (Moody, Saffell 2001).

**References.** Moody, Saffell 2001 (direct RL). Jiang, Xu, Liang 2017 (EIIE, arXiv 1706.10059). FinRL (Liu et al. 2020, arXiv 2011.09607). Typical algorithms: PPO, SAC, DDPG.

**Caveats.**
- About 600 weekly decisions since 2015 is a small sample, so overfitting is likely.
- Signal-to-noise is low and the market is non-stationary.
- Your trades don't move prices, so there are no real environment dynamics beyond costs and holdings. RL then largely reduces to sequential optimization.

**Simpler alternative.** End-to-end training: a network outputs weights and is trained directly on Sharpe net of costs (Zhang, Zohren, Roberts 2020), or a differentiable optimization layer (cvxpylayers, Agrawal et al. 2019).

**Recommendation.** Try RL only after the §3.1 baseline and backtester exist.

### 3.3 JEPA

**What it is** (LeCun 2022; I-JEPA, Assran et al. 2023; V-JEPA, Bardes et al. 2024; V-JEPA 2, arXiv 2506.09985).
- A context encoder f_θ(x) gives s_x. A target encoder f_θ̄(y) gives s_y, where θ̄ is an EMA of θ with a stop-gradient.
- A predictor g_φ(s_x, z) gives ŝ_y. The loss is ‖ŝ_y − sg(s_y)‖ in latent space, with no reconstruction of the raw input.
- Representation collapse is avoided with EMA plus stop-gradient, or with VICReg-style regularization.
- Key property: it predicts *representations*, so unpredictable detail (noise) can be dropped. That fits low-SNR financial data.
- Uses: self-supervised pretraining, and action-conditioned world models. V-JEPA 2-AC predicts the next latent state given an action, then plans by MPC to minimise the distance to a goal embedding.

**Does it fit "find a portfolio that matches a target profile"?** Not directly. JEPA learns representations or a world model; it doesn't choose weights. An optimizer or planner is still needed. Three ways to use it:

| Option | Idea | Assessment |
|---|---|---|
| A. Representation | Pretrain on asset windows by masking future blocks or a subset of assets and predicting their embeddings. Feed the embeddings into return/risk forecasts, then into the §3.1 optimizer. | Most realistic. Compare against the hand-made features from §2. |
| B. World model + planning | State = embedding of market and weights; action = trades; predictor gives the next state; plan toward a goal embedding. | Weak fit. Your actions don't affect the market, and portfolio outcome = w·r is deterministic given returns, so action conditioning adds nothing beyond A. |
| C. Portfolio-outcome JEPA | Context = market window plus candidate weights; target = encoded future portfolio path (next k weeks). A head decodes metrics (return, vol, DD). Search the weights (gradient or CEM) for the target metric profile. | Closest to your idea, and a research experiment. Generate training pairs from random portfolios over history. High overfitting risk. |

For "target profile", define the energy on predicted metrics (Sharpe, vol, DD) rather than on a goal embedding. Metrics are not observations to encode.

**Evidence so far (mostly 2025–2026 preprints, results are self-reported).**
- Time series: TS-JEPA (arXiv 2509.25449) and LaT-PFN (arXiv 2405.10093) are competitive. "Does JEPA pretraining help time series forecasting?" (arXiv 2609.31680) finds mixed benefit.
- Equities: STOCK-JEPA (arXiv 2610.07006) and MC-JEPA (arXiv 2611.13572) report backtest gains.
- Sceptical: "Towards Financial World Modeling" (NeurIPS 2026) finds supervised methods still dominant on core quant tasks.

**Verdict.** Use JEPA as a feature or representation learner (A), or as a research variant (C). Evaluate it on the same walk-forward backtest against the §3.1 baseline.

### 3.4 Synthetic data generation

**What it can and can't do.** A generator is fitted on the same history, so it adds no new information about expected returns. It helps with regularization, robustness tests and stress scenarios, and it gives RL or DL models more varied training paths.

**Rules:**
- Fit the generator only on the training window of each walk-forward split. Fitting on all data leaks the future.
- Validate and test only on real, out-of-sample data.
- Sample dates jointly across all assets, so cross-asset correlation is kept.

**Cheaper ways to get more samples first:**
- Pool the cross-section: one model for all 230 stocks gives about 230× more samples.
- Use overlapping windows, or daily rather than weekly targets.
- Sample random portfolios over history (useful for §3.3 C).

**Generators, from simple to complex:**

| Method | Keeps | Notes |
|---|---|---|
| Stationary / block bootstrap (Politis, Romano 1994) | Fat tails, short-term dependence, cross-correlation (same dates for all assets) | **Baseline**; no model to fit |
| Multivariate t + shrinkage covariance | Fat tails, static correlation | Simple parametric option |
| Factor model (PCA factors + idiosyncratic noise) | Correlation structure in few dimensions | Scales to 230 assets |
| GARCH / GJR-GARCH per asset + t-copula | Volatility clustering, asymmetry | Library `arch` |
| DCC-GARCH (Engle 2002) | Time-varying correlations | Correlations rise in stress |
| Hidden Markov regimes (`hmmlearn`) | Bull, bear and high-vol regimes | Sample a regime path, then returns within each regime |
| Deep generative: TimeGAN (Yoon et al. 2019), Quant GANs (Wiese et al. 2020), signature market generator (Buehler et al. 2020), diffusion (TimeGrad 2021, CSDI 2021) | Complex dependence | Data-hungry; hard to validate; try last |

**Validating synthetic data:**
- Reproduce the stylized facts (Cont 2001): fat tails, no autocorrelation in returns, slow decay of autocorrelation in |r|, leverage effect, and correlations that rise in crashes.
- Compare correlation matrices and drawdown distributions with the real data.
- Use a discriminative score: can a classifier tell real from synthetic?
- TSTR (train on synthetic, test on real).

### 3.5 Modeling alternatives

The context is that supervised learning still dominates core quant tasks. The best use of deep learning is a supervised predictor whose output feeds the optimizer in §3.1.

| Family | Examples | Use |
|---|---|---|
| Regularized linear | Ridge / lasso / elastic net; Fama–MacBeth cross-sectional regression | **Baseline** for return ranking |
| Gradient-boosted trees | LightGBM / XGBoost; ranking objective (LambdaRank) | Strong on tabular features (Gu, Kelly, Xiu 2020); **first ML step** |
| Feed-forward NN | MLP on §2 features (Gu, Kelly, Xiu 2020) | Compare against trees |
| Sequence models | LSTM / GRU, TCN, PatchTST (2023), iTransformer (2024), TFT (Lim et al. 2021, quantile outputs) | Raw-window inputs |
| Time-series foundation models | Chronos (2024), TimesFM (2024), Moirai (2024), zero-shot | Cheap baseline or features; no training needed |
| Latent factor models | IPCA (Kelly, Pruitt, Su 2019), conditional autoencoder (Gu, Kelly, Xiu 2021) | Interpretable factors and betas |
| Graph models | GNN on a correlation or sector graph | Cross-asset spillovers |
| Volatility forecasting | GARCH family, HAR-RV (Corsi 2009) on range-based vol, NN on vol features | Risk is more predictable than return, so this is a high-value use of DL effort |
| Probabilistic forecasts | Quantile regression, DeepAR (Salinas et al. 2020) | Direct input to CVaR optimization |
| Contrastive self-supervised learning | TS2Vec (Yue et al. 2022) | Alternative to JEPA (§3.3) |
| Decision-focused learning | Smart predict-then-optimize (Elmachtoub, Grigas 2022); cvxpylayers | Train the predictor on portfolio loss, not on MSE |

**Suggested order:**
1. LightGBM ranker on the §2 features.
2. HAR / GARCH volatility forecasts.
3. Foundation-model zero-shot baseline.
4. A sequence model.
5. SSL / JEPA comparison.

Each family is detailed, with references, in **Appendix A**.

**Evaluation (identical for every model):**
- Rank IC, decile spread, and backtest results net of costs.
- Walk-forward cross-validation with purging and an embargo (López de Prado 2018).

---

## 4. Suggested roadmap

1. ~~Add FX conversion to EUR~~ (done: `data_pipeline`, with `Close Unadjusted` for share sizing).
2. Build the data-quality and cross-section views (§1).
3. Write a feature module and an IC analysis (§2).
4. Write the backtester: weekly, costs, integer shares, bounds, cardinality. Add baselines: 1/N, inverse vol, top-50 by score.
5. Add the optimizer (§3.1).
6. Add a synthetic data generator, starting with the block bootstrap (§3.4).
7. Run the ML, RL and JEPA experiments on the same backtester (§3.2, §3.3, §3.5).

---

## 5. Foundation models: application, data and library plan

Paper summaries (Chronos, Chronos-2): `C:\Users\thoma\research\foundation_models\foundation_model_summary.html`.

### 5.1 Where they fit

Foundation models don't choose weights. They supply forecasts to the optimizer and backtester (§3.1); the 50 names, the 1–5% bounds, integer shares and costs stay there.

| Role | Input | Output | Used by | Expected value |
|---|---|---|---|---|
| A. Risk forecaster | Daily ln(H/L) or weekly realized vol | Next-week vol, with quantiles | Inverse vol, risk parity, CVaR, vol targeting | **Highest**: vol clusters |
| B. Return quantiles | Weekly log returns | Quantiles 1%–99% (Chronos-2 outputs these directly) | CVaR, risk budgets | Medium: tails usable, median weak |
| C. Ranking feature | Weekly log returns | Median forecast, quantile spread | LightGBM ranker (A.2), checked by rank IC | Low: Chronos loses to Naive on FX (MASE 2.0–2.4 vs 1.9) |
| D. Related series (Chronos-2) | Stock + index, FX, sector average in one group | Forecast conditioned on them | As A or B | Unproven: gains in the paper come from strong drivers; stocks have no known-future inputs |

- **Horizon:** feed a weekly series (about 600 points since 2015) and forecast one step. Don't sum daily quantiles: quantiles don't add.
- **Evaluation:** only the cross-sectional ordering matters, so use rank IC and the backtest, never MASE.
- **Leakage:** Chronos-2's real training data lists no financial series. For strict tests, also evaluate after its release (October 2025).
- **Fine-tuning:** on each walk-forward training window only. The 28M Chronos-2 is small enough.
- **Compute:** 230 stocks × 600 dates ≈ 140k forecasts per backtest, minutes on a GPU (paper: about 300 series/s). Cache them.
- **Scenarios:** keep FHS. Chronos-2 outputs quantiles, not joint paths across stocks.

### 5.2 Data preparation (from `data/`)

1. **Weekly panels** (date × ticker), one parquet per series:
   - log return from `Adj Close`, on each stock's last trading day of the week;
   - realized vol from Σ(ln H/L)² (Parkinson), which is unaffected by FX conversion;
   - log volume;
   - `Close Unadjusted`, for order sizing.
2. **Own calendar per stock.** Don't carry prices over other exchanges' holidays (the zero returns are noise to the model). Mark gaps as missing: Chronos-2 takes a mask, Chronos a PAD token.
3. **Cut-off.** The input for rebalance week t ends at that Friday's close; trades are at the next open or close. Fix the convention once and enforce it in code.
4. **Eligibility per date:** at least 52 weeks of history, no flagged break, enough recent data. Survivorship bias remains a caveat (§0).
5. **Related series (Chronos-2):** equal-weight universe return, own-index average and FX returns are buildable now. Sectors need a static mapping (e.g. GICS) in `mapping/`. Known-future inputs: only calendar effects (trading days per week).
6. **Forecast store:** `data/forecasts/<model>/<config-hash>.parquet`, with columns date, ticker, horizon and one per quantile.

Fix first: the 45 non-standard split records, and the decision on STLAP.PA, BMPS.MI and SPM.MI (§0).

### 5.3 Library plan

```
data_pipeline/        (exists) download, EUR conversion, metadata
panel/                weekly/daily panels; point-in-time access
features/             §2 features
forecasting/          base.py: Forecaster.fit(panel, until), predict(panel, asof, horizon)
                      naive, har, garch, momentum, chronos2 (zero-shot, fine-tune, embeddings), lgbm_ranker
portfolio/            selection, 1–5% bounds, integer shares, costs, optimizers
backtest/             weekly walk-forward engine
evaluation/           rank IC, coverage, performance metrics, reports
scenario_generation/  (exists) FHS and other generators
experiments/          # %% runners and configs
```

**Rules:**
- **No look-ahead by construction:** a panel sliced at a date returns no later rows. A test changes all data after that date and checks the forecast is identical.
- **Reproducible:** each run's config is a frozen dataclass, hashed to key cached results.
- **Tested:** pytest for the constraints (Σw = 1, every w in [1%, 5%], exactly 50 names), the cost accounting and the cut-off rule.

| Phase | Build | Done when |
|---|---|---|
| 1 | `panel/`, forecast store | Panels rebuild with one command; look-ahead test passes |
| 2 | `portfolio/`, `backtest/` with 1/N and inverse vol | Net-of-cost equity curve with integer shares (§4, steps 4–5) |
| 3 | `evaluation/` | Standard report: rank IC, turnover, Sharpe, drawdown, coverage |
| 4 | Momentum, HAR, GJR-GARCH | Classical baselines set the bar |
| 5 | `chronos2.py`, zero-shot, roles A and B | Vol compared with HAR; quantiles compared with FHS coverage |
| 6 | LightGBM ranker plus Chronos-2 features | IC gained by the new features, walk-forward |
| 7 | Fine-tuning per window; role D | Gain over phase 5 on the same backtest |
| 8 | Decision-focused learning, RL, JEPA (§3.2–3.3) | Only if phases 4–7 show an edge |

**Dependencies, added when their phase starts:** `cvxpy` with `highs` (phase 2), `chronos-forecasting` (phase 5), `lightgbm` (phase 6), `pytest`.

**Stop rule:** if phase 5 adds nothing beyond HAR and GARCH on volatility, stop the foundation-model track. That matches the published finance evaluations (A.5).

## Appendix A. Modeling alternatives in detail (§3.5)

Conventions for this project, used throughout:
- **Target:** next-week return, as a cross-sectional rank per date, or next-week volatility.
- **Training:** one model pooled over all stocks, with features normalized cross-sectionally per date.
- **Validation:** walk-forward with purging and an embargo.

Links were verified by search on 2026-12-20. Classic references are cited by author, year and venue.

### A.1 Regularized linear models

- **Idea:** a linear map from features to target, with an L2 penalty (ridge), L1 (lasso, which selects features) or both (elastic net).
- **Fama–MacBeth:** regress returns on characteristics cross-sectionally each date, then average the coefficients over time.
- **Why use it:** very little overfitting, fast and interpretable. It's the benchmark every other model must beat.
- **References:**
  - Hoerl, Kennard (1970) on ridge; Tibshirani (1996) on lasso; Zou, Hastie (2005) on elastic net.
  - Fama, MacBeth (1973), *JPE*.
  - Lewellen (2015), "The Cross-Section of Expected Stock Returns", *Critical Finance Review*.
- **Libraries:** `scikit-learn`; `linearmodels` (`FamaMacBeth`).

### A.2 Gradient-boosted trees

- **Idea:** an additive ensemble of shallow trees fitted to residuals. It captures non-linearities and interactions between features.
- **Objectives:** regression, or ranking (LambdaRank/LambdaMART) with one "query" per date, which optimizes the cross-sectional ordering directly.
- **Strengths:** the state of the art on tabular data with little tuning. It handles missing values natively.
- **Risks:** overfitting with deep trees. Use low depth, subsampling and early stopping on a walk-forward validation set.
- **References:**
  - Friedman (2001), *Annals of Statistics*; Chen, Guestrin (2016), XGBoost, KDD; Ke et al. (2017), LightGBM, NeurIPS; Prokhorenkova et al. (2018), CatBoost, NeurIPS.
  - Burges (2010), "From RankNet to LambdaRank to LambdaMART", Microsoft Research technical report.
  - Gu, Kelly, Xiu (2020), "Empirical Asset Pricing via Machine Learning", *RFS*: trees and neural nets lead on US stocks.
  - Grinsztajn et al. (2022), "Why do tree-based models still outperform deep learning on tabular data?", NeurIPS.
- **Libraries:** `lightgbm` (`LGBMRanker`), `xgboost`, `catboost`; Microsoft Qlib for a finance pipeline (Yang et al. 2020, arXiv 2009.11189).

### A.3 Feed-forward neural networks (MLP)

- **Idea:** dense layers on the §2 features. Shallow networks (2–3 layers) worked best in Gu, Kelly, Xiu (2020).
- **Variants:**
  - SDF / GAN asset pricing: Chen, Pelger, Zhu (2024), "Deep Learning in Asset Pricing", *Management Science*.
  - Very wide models with random features: Kelly, Malamud, Zhou (2024), "The Virtue of Complexity in Return Prediction", *Journal of Finance*.
- **Risks:** more sensitive than trees to feature scaling and to random seeds. Average over several seeds (ensembling).

### A.4 Sequence models

Sequence models take raw multivariate windows per stock as input (returns, ln H/L, volume, market and sector returns), so features don't have to be designed by hand.

| Family | Key models | Notes |
|---|---|---|
| Recurrent | LSTM (Hochreiter, Schmidhuber 1997); GRU (Cho et al. 2014) | Small and robust; a good first deep model |
| Convolutional | WaveNet (van den Oord et al. 2016); TCN (Bai, Kolter, Koltun 2018, arXiv 1803.01271) | Dilated causal convolutions; fast and parallel |
| Early Transformers | Informer (Zhou et al., AAAI 2021); Autoformer (Wu et al., NeurIPS 2021); FEDformer (Zhou et al., ICML 2022) | Built for long-horizon forecasting; weak on noisy series |
| Patch / inverted Transformers | PatchTST (Nie et al., ICLR 2023); iTransformer (Liu et al., ICLR 2024); Crossformer (Zhang, Yan, ICLR 2023) | Patching = tokens of k steps. iTransformer = one token per variable, so attention runs across variables |
| Simple strong baselines | DLinear / NLinear (Zeng et al., AAAI 2023, "Are Transformers Effective for Time Series Forecasting?"); TSMixer (Chen et al., TMLR 2023); N-BEATS (Oreshkin et al., ICLR 2020); N-HiTS (Challu et al., AAAI 2023); TimesNet (Wu et al., ICLR 2023) | Linear models often match Transformers on standard benchmarks; always include one |
| Probabilistic, with covariates | DeepAR (Salinas et al., *IJF* 2020); TFT (Lim et al., *IJF* 2021) | Quantile outputs; TFT handles static and known-future inputs with interpretable attention |
| State-space and xLSTM | S4 (Gu, Goel, Ré, ICLR 2022); Mamba (Gu, Dao 2023, arXiv 2312.00752); S-Mamba ([arXiv 2403.11144](https://arxiv.org/abs/2403.11144)); xLSTM (Beck et al., NeurIPS 2024) | Linear-time in sequence length; long contexts |

**Evidence in finance:**
- Fischer, Krauss (2018), "Deep learning with LSTM networks for financial market predictions", *EJOR*. LSTMs beat random forests and logistic regression on S&P 500 constituents, but the edge shrank in later years.
- Abe, Nakayama (2018), [arXiv 1801.01777](https://arxiv.org/pdf/1801.01777): DL for cross-sectional returns (Japan).
- [arXiv 2209.12014](https://www.arxiv.org/pdf/2209.12014): of MLP, RNN, CNN and Transformer, the RNNs with memory and the Transformers did best on returns.
- [arXiv 2108.08999](https://arxiv.org/pdf/2108.08999): LSTM and GRU beat a DNN on out-of-sample R² in the cross-section.
- Surveys: [arXiv 2212.12717](https://arxiv.org/pdf/2212.12717.pdf) and [arXiv 2103.09750](https://arxiv.org/pdf/2103.09750).

**Applying them here:**
- **Benchmarks don't transfer.** Standard benchmarks (ETT, Electricity, Traffic) are smooth, seasonal series. Daily returns are close to noise, so rankings from those benchmarks don't carry over.
- **Context:** 60–250 days, with a weekly target. Normalize per window (e.g. RevIN; Kim et al., ICLR 2022) or rank-transform per date.
- **Loss:** MSE on ranks, IC/correlation loss, or listwise ranking (ListNet; Cao et al. 2007).
- **Size:** keep models small (an LSTM with 1–2 layers, or a small PatchTST). Use dropout, weight decay and ensembles of several seeds. Expect a small edge over trees, if any.
- **Better target:** volatility is persistent and therefore more forecastable, so it may be the better first target for sequence models.
- **Libraries:** `neuralforecast` (Nixtla: NHITS, PatchTST, TFT, iTransformer and more), THUML Time-Series-Library, `pytorch-forecasting`, `darts`, GluonTS (DeepAR), Qlib (finance models such as ALSTM, Transformer, TRA and HIST).

#### Selective state space models (Mamba)

Paper summary: `C:\Users\thoma\research\state_space_models\mamba_summary.html`.

- **What it is:** an architecture, not a pretrained forecaster. Its released weights are language models, so there is no zero-shot use: it must be trained here.
- **Link to FHS:** GJR-GARCH is a one-state selective SSM. The recurrence is linear in σ², and the input weight α + γ·1[r<0] depends on the input. Mamba learns such gates with 16 states per channel.
- **Best use:** volatility forecaster (role A, §5.1). Daily windows per stock (ln H/L, returns, volume, market return); target is next-week realized vol; one small model pooled across stocks.
  - Test against GJR-GARCH, HAR and a GRU of the same size.
- **Other uses:**
  - ranking feature (rank IC), where a small edge at best is expected;
  - backbone for JEPA or RL (§3.2–3.3), or for intraday data, where sequences are long.
- **Weak fit:**
  - Its strength is long contexts (8K–1M steps). Here windows are 60–250 days, and about 0.7M daily rows support only ~10⁴–10⁵ parameters.
  - In the paper, selection hurts on regularly sampled signals (raw audio).
  - It reads an ordered sequence, so it can't model across stocks. Use market or sector inputs, or a separate attention or ranking layer.
- **Compute:** `mamba-ssm` needs an NVIDIA CUDA GPU, which isn't available here. Use pure PyTorch (`mambapy`, or about 100 lines of own code); the CPU is fine at this size.
- **When:** after phases 4–5 (§5.3), as `forecasting/mamba.py`. Same stop rule: drop it if it doesn't beat HAR and GJR-GARCH on volatility.

### A.5 Time-series foundation models (TSFMs)

**Idea.**
- Large models pretrained on billions of observations from many domains.
- They forecast any new series *zero-shot* from a context window, usually as quantiles.
- Optional: fine-tune them, or extract their embeddings as features.

**Main models:**

| Model | Architecture / notes | Reference                                                                                                                          |
|---|---|------------------------------------------------------------------------------------------------------------------------------------|
| Chronos | Values are scaled and quantized into tokens, then fed to a T5 language model. Univariate, probabilistic. | Ansari et al. (2024), *TMLR*, [arXiv 2403.07815](https://arxiv.org/pdf/2403.07815)                                                                                 |
| Chronos-Bolt | Patch-based, direct multi-step output. Up to 250× faster than Chronos. Univariate. | [AWS blog](https://aws.amazon.com/blogs/machine-learning/fast-and-accurate-zero-shot-forecasting-with-chronos-bolt-and-autogluon/) |
| Chronos-2 | 120M parameters, encoder-only. Multivariate and covariate-aware via group attention (in-context learning across series). Apache-2.0. | [arXiv 2510.15821](https://arxiv.org/abs/2510.15821)                                                                               |
| TimesFM | Decoder-only, patched input. | Das et al. (2024), ICML, arXiv 2310.10688                                                                                          |
| TimesFM 2.5 | 200M parameters, 16k context, optional quantile head (Sep 2025). | [GitHub](https://github.com/google-research/timesfm)                                                                               |
| Moirai | Masked encoder, "any-variate" attention, mixture-distribution output. | Woo et al. (2024), ICML, arXiv 2402.02592                                                                                          |
| Moirai 2.0 | Decoder-only, quantile loss. Smaller and faster than Moirai 1. | [arXiv 2511.11698](https://arxiv.org/abs/2511.11698)                                                                               |
| Lag-Llama | Decoder-only, uses lag features. Probabilistic. | Rasul et al. (2023), arXiv 2310.08278                                                                                              |
| MOMENT | Masked-reconstruction encoder for forecasting, classification and embeddings. | Goswami et al. (2024), ICML, arXiv 2402.03885                                                                                      |
| Tiny Time Mixers (TTM) | Under 1M parameters (MLP-Mixer). Runs on CPU; easy to fine-tune. | Ekambaram et al. (2024), NeurIPS (IBM)                                                                                             |
| Timer / Sundial | Generative pretrained Transformers (THUML). | Liu et al. (2024, ICML); Liu et al. (2025)                                                                                         |
| Toto | Decoder-only, observability data (Datadog). Topped GIFT-Eval at release. | [arXiv 2505.14766](https://arxiv.org/abs/2505.14766)                                                                               |
| TiRex | xLSTM-based. Reported state of the art on GIFT-Eval. | [arXiv 2505.23719](https://export.arxiv.org/pdf/2505.23719)                                                                        |
| TimeGPT | Closed API (Nixtla). | Garza, Mergenthaler-Canseco (2023), arXiv 2310.03589                                                                               |
| FinCast | Finance-specific foundation model. | [arXiv 2508.19609](https://arxiv.org/pdf/2508.19609)                                                                               |

**Benchmark.** GIFT-Eval ([arXiv 2410.10393](https://pdf.arxiv.org/pdf/2410.10393)) covers 23 datasets and 144k series, ranked by MASE and CRPS. Its public leaderboard (Hugging Face, Salesforce/GIFT-Eval) changes often, so check it rather than trusting any paper's "#1" claim.

**Evidence on financial returns (cautious):**
- [arXiv 2606.27100](https://arxiv.org/html/2606.27100): zero-shot TimesFM-2.5, Moirai-2.0, Chronos and Chronos-2 on US stocks at a 20-day horizon are "competitive", but skill scores are often near or below zero against a random walk.
- [arXiv 2511.18578](https://arxiv.org/html/2511.18578): generic TSFMs don't transfer to daily excess returns. Fine-tuning, or pretraining on financial data, helps.
- [arXiv 2611.12141](https://arxiv.org/pdf/2611.12141): a preregistered evaluation on index futures; conclusions are cautious.
- [arXiv 2410.11773](https://arxiv.org/html/2410.11773v6): for Value-at-Risk, zero-shot TimesFM is worse than the best econometric models, and fine-tuning closes much of the gap.

**Applying them here:**
1. **Target:** forecast *volatility* series (ln H/L, |r|) or quantiles of returns, rather than point returns.
2. **Embeddings as features:** use encoder outputs (MOMENT, Chronos) as inputs to the LightGBM ranker (A.2).
3. **Fine-tuning:** fine-tune small models (TTM, Chronos-Bolt-small) on training windows only.
4. **Leakage risk.** The pretraining corpora may contain financial series from your backtest period, which makes "zero-shot" results look-ahead. Check each model's training-data card, and prefer evaluation windows *after* the model's training cutoff.
5. **Cost:** small models run on CPU, so your Intel Arc / CPU setup is enough for zero-shot runs and embedding extraction.

**Packages:** `chronos-forecasting`, `timesfm`, `uni2ts` (Moirai), `granite-tsfm` (TTM), `momentfm`. Check the current package names on PyPI.

### A.6 Latent factor models

- **Idea:** returns = betas(characteristics) × latent factors + noise. The betas are a function of firm features.
- **IPCA** (Kelly, Pruitt, Su 2019, *JFE*): betas are linear in characteristics, and it's estimated with an alternating least-squares method.
- **Conditional autoencoder** (Gu, Kelly, Xiu 2021, *Journal of Econometrics*): betas come from a non-linear network, and factors from portfolio returns.
- **RP-PCA** (Lettau, Pelger 2020, *RFS*): PCA with a penalty that favours factors explaining mean returns.
- **Use here:** factor-model covariance for the optimizer, and factor exposures as features or risk controls.

### A.7 Graph neural networks

- **Idea:** stocks are nodes. Edges come from correlations, sectors or supply chains. Message passing shares information between related stocks.
- **References:**
  - Kipf, Welling (2017), GCN, ICLR; Veličković et al. (2018), GAT, ICLR.
  - Feng et al. (2019), "Temporal Relational Ranking for Stock Prediction", *ACM TOIS*.
  - Xu et al. (2021), HIST (concept-oriented graph), arXiv 2110.13716, implemented in Qlib.
- **Risk:** correlation graphs estimated on the full sample leak future information. Rebuild the graph from each training window.
- **Library:** PyTorch Geometric.

### A.8 Volatility forecasting

- **Models:**
  - ARCH (Engle 1982); GARCH (Bollerslev 1986); GJR-GARCH (Glosten, Jagannathan, Runkle 1993); EGARCH (Nelson 1991).
  - HAR-RV (Corsi 2009, *J. Financial Econometrics*): regress daily vol on its daily, weekly and monthly averages. Simple and hard to beat. Use range-based vol (Parkinson, Garman–Klass) as the input.
  - Neural nets on HAR inputs: e.g. Bucci (2020), *J. Financial Econometrics*.
- **Loss:** QLIKE, which is robust to noisy vol proxies (Patton 2011, *Journal of Econometrics*).
- **Use here:** risk inputs for inverse-vol, risk-parity and CVaR weighting, and for vol targeting.
- **Libraries:** `arch`; `statsmodels` for HAR.

### A.9 Probabilistic forecasts

- **Quantile regression** (Koenker, Bassett 1978, *Econometrica*), including LightGBM's quantile objective.
- **Deep models:** DeepAR (A.4), MQ-RNN/CNN (Wen et al. 2017, arXiv 1711.11053), and the quantile heads of TSFMs (A.5).
- **Scoring:** pinball loss and CRPS (Gneiting, Raftery 2007, *JASA*).
- **Calibration:** adaptive conformal inference (Gibbs, Candès 2021, NeurIPS) gives valid intervals under distribution shift.
- **Use here:** return quantiles feed the CVaR optimization (§3.1) directly.

### A.10 Contrastive self-supervised learning

**Principle.**
- Learn an encoder so that two *views* of the same sample (positives) map close together, and other samples (negatives) map far apart. The usual loss is InfoNCE.
- Non-contrastive variants drop negatives and avoid collapse in other ways: BYOL uses an EMA target, and VICReg uses variance and covariance terms. These are the direct cousins of JEPA (§3.3).

**General methods:**
- CPC (van den Oord et al. 2018, arXiv 1807.03748): predict future latents, InfoNCE loss.
- SimCLR (Chen et al., ICML 2020); MoCo (He et al., CVPR 2020).
- BYOL (Grill et al., NeurIPS 2020); VICReg (Bardes, Ponce, LeCun, ICLR 2022).

**Time-series methods:**

| Method | Positives / mechanism | Reference |
|---|---|---|
| T-Loss | Triplet loss; positives are sub-windows of the same series | Franceschi et al. (2019), NeurIPS |
| TNC | Positives are windows in the same temporal neighbourhood | Tonekaboni et al. (2021), ICLR |
| TS-TCC | Weak and strong augmentations, plus a temporal contrasting module | Eldele et al. (2021), IJCAI |
| TS2Vec | Hierarchical contrast over instances and timestamps; gives a representation per timestamp | Yue et al. (2022), AAAI |
| CoST | Separate seasonal and trend representations; forecasting-oriented | Woo et al. (2022), ICLR |
| TF-C | Consistency between time-domain and frequency-domain views | Zhang et al. (2022), NeurIPS |
| SoftCLT | Soft (0–1) positive weights instead of hard positive/negative pairs | Lee et al. (2024), ICLR, [arXiv 2312.16424](https://arxiv.org/pdf/2312.16424) |
| Masked modeling (alternative) | Reconstruct masked steps: TST (Zerveas et al., KDD 2021), SimMTM (Dong et al., NeurIPS 2023) | Generative rather than contrastive |

**Surveys:**
- Zhang et al., "Self-Supervised Learning for Time Series Analysis: Taxonomy, Progress, and Prospects", [arXiv 2306.10125](https://arxiv.org/abs/2306.10125).
- "Unsupervised Representation Learning for Time Series: A Review", [arXiv 2308.01578](https://arxiv.org/pdf/2308.01578v1.pdf), with the ULTS library.
- "Contrastive or Generative?", [arXiv 2403.09809](https://arxiv.org/html/2403.09809v1).

**Finance-specific:**
- "Contrastive Learning of Asset Embeddings from Financial Time Series", [arXiv 2407.18645](https://arxiv.org/abs/2407.18645): positives are assets with similar returns over sub-windows. Evaluated on industry classification and hedging.
- Liu, Huang, Ruf (2025), "Asset Pricing with Contrastive Adversarial Variational Bayes", [IJCAI 2025](https://www.ijcai.org/proceedings/2025/842).
- "Cross-Sectional Asset Retrieval via Future-Aligned Soft Contrastive Learning", [arXiv 2602.10711](https://arxiv.org/html/2602.10711v1): soft positives weighted by future return correlation. These are training labels, so compute them inside training windows only.

**Design choices for this project:**
- **Positives:** use adjacent or overlapping windows of the same stock, or windows that co-move strongly within a training window.
  - Sector-based positives teach the model the sector, which you could hand-code anyway.
- **Negatives:** use other stocks on the *same date*. The encoder then learns cross-sectional differences, which is exactly what ranking needs. If negatives come from other dates, it partly learns the market regime instead.
- **Augmentations must keep economic meaning:**
  - Cropping, masking and small jitter are fine.
  - Avoid amplitude scaling when volatility is a signal.
  - Avoid time-warping, which distorts the horizon.
- **Evaluation:** train a linear probe or LightGBM on the frozen embeddings, then measure rank IC and backtest results against the hand-made features (§2).

### A.11 Decision-focused learning

- **Idea:** train the predictor on the downstream *portfolio* loss (e.g. realized Sharpe after optimization), not on forecast error. Errors that don't change the chosen weights then cost nothing.
- **References:**
  - Elmachtoub, Grigas (2022), "Smart 'Predict, then Optimize'", *Management Science*.
  - Amos, Kolter (2017), OptNet, ICML; Agrawal et al. (2019), differentiable convex optimization layers (cvxpylayers), NeurIPS.
  - Bertsimas, Kallus (2020), "From Predictive to Prescriptive Analytics", *Management Science*.
  - Butler, Kwon (2023), "Integrating prediction in mean–variance portfolio optimization", *Quantitative Finance*.
  - Mandi et al. (2024), decision-focused learning survey, *JAIR*.
- **Use here:** a differentiable bounded optimizer layer (e.g. long-only, 1–5%) on top of the A.2–A.5 predictors. The cardinality constraint is not differentiable, so pre-select 50 names, then optimize within them.

---

## Sources (searched 2026-12-20)

- [TS-JEPA, arXiv 2509.25449](https://arxiv.org/abs/2509.25449)
- [LaT-PFN, arXiv 2405.10093](https://arxiv.org/pdf/2405.10093)
- [Does JEPA pretraining help time series forecasting?, arXiv 2609.31680](https://arxiv.org/pdf/2609.31680)
- [STOCK-JEPA, arXiv 2610.07006](https://arxiv.org/pdf/2610.07006)
- [MC-JEPA, arXiv 2611.13572](https://arxiv.org/pdf/2611.13572)
- [Towards Financial World Modeling, NeurIPS 2026](https://neurips.cc/virtual/2026/poster/153065)
- [V-JEPA 2, arXiv 2506.09985](https://arxiv.org/abs/2506.09985)
- [Meta V-JEPA 2 blog](https://ai.meta.com/blog/v-jepa-2-world-model-benchmarks/)
- Appendix A: the links inline in each subsection, including [Chronos-2](https://arxiv.org/abs/2510.15821), [Moirai 2.0](https://arxiv.org/abs/2511.11698), [TimesFM repo](https://github.com/google-research/timesfm), [GIFT-Eval](https://pdf.arxiv.org/pdf/2410.10393), the TSFM finance evaluations ([2606.27100](https://arxiv.org/html/2606.27100), [2511.18578](https://arxiv.org/html/2511.18578), [2611.12141](https://arxiv.org/pdf/2611.12141), [2410.11773](https://arxiv.org/html/2410.11773v6)), and the SSL surveys ([2306.10125](https://arxiv.org/abs/2306.10125), [2308.01578](https://arxiv.org/pdf/2308.01578v1.pdf), [2403.09809](https://arxiv.org/html/2403.09809v1)).
