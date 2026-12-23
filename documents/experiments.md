# Experiments: cross-sectional return ranking

Status on 2026-12-21. The code is in `modeling/` and results are cached in `data/model_results/<model>/<scheme>/<run_id>/`.

## 1. Setup

| Item | Value |
|---|---|
| Panel | 229 stocks, 2015-05-26 → 2026-12-18, 641,648 stock-days, 13 features (`features_engineer/README.md`) |
| Data cleaning | zero-volume rows dropped; features and targets restart at 8 corporate-action breaks |
| Target | $h$-day forward log return, demeaned per date, $h \in \{5, 10, 20\}$ |
| Target transform | `none` (raw) or `rank`: per-date normal score $\Phi^{-1}((\mathrm{rank}-\tfrac12)/n)$ |
| Simple scheme | train 2015–2022 (last 10% for validation); test 2023-01 → 2026-12, about 1,010 dates |
| Walk-forward | 3-year rolling window; LightGBM refits quarterly, xLSTM yearly; test 2018-05 → 2026-12, about 2,210 dates |
| LightGBM | early stopping on validation rank IC, at least 50 trees |
| xLSTM / Mamba | about 18K / 20K parameters; 60-day windows; 5 epochs × 50K windows; early stopping on validation rank IC; 6–12 min per simple run on CPU |

Metrics, per run:
- $\overline{\mathrm{IC}}$: mean daily Spearman correlation between scores and realized returns across stocks.
- $t$: Newey–West t-statistic with $2h$ lags (§3).
- hit: share of days with $\mathrm{IC}_t > 0$.
- top-50: mean excess $h$-day return of the 50 highest-scored stocks over the cross-sectional mean, annualized by $252/h$. It is gross of costs.

## 2. Results

| Model | Scheme | $h$ | Target | $\overline{\mathrm{IC}}$ | $t$ | Hit | Top-50, %/yr |
|---|---|---|---|---|---|---|---|
| LightGBM | walk-forward | 5 | raw | +0.0050 | 1.06 | 51.4% | −0.2 |
| LightGBM | walk-forward | 5 | rank | +0.0074 | 1.65 | 52.7% | +0.3 |
| LightGBM | walk-forward | 10 | raw | +0.0048 | 0.84 | 52.5% | +0.1 |
| LightGBM | walk-forward | 10 | rank | +0.0087 | 1.53 | 53.0% | +1.0 |
| LightGBM | walk-forward | 20 | raw | +0.0106 | 1.27 | 52.8% | +0.8 |
| LightGBM | walk-forward | 20 | rank | +0.0151 | 1.71 | 56.5% | +1.7 |
| xLSTM | walk-forward | 5 | raw | +0.0056 | 0.96 | 52.4% | +1.0 |
| LightGBM | simple | 5 | raw | +0.0082 | 1.55 | 52.2% | +0.9 |
| LightGBM | simple | 5 | rank | +0.0122 | 2.29 | 54.6% | +1.4 |
| LightGBM | simple | 10 | raw | +0.0029 | 0.41 | 49.2% | +1.1 |
| LightGBM | simple | 10 | rank | +0.0043 | 0.66 | 50.7% | +0.2 |
| LightGBM | simple | 20 | raw | −0.0000 | −0.00 | 50.4% | +0.7 |
| LightGBM | simple | 20 | rank | −0.0017 | −0.19 | 50.2% | +0.1 |
| xLSTM | simple | 5 | raw | +0.0127 | 1.61 | 52.7% | +1.5 |
| xLSTM | simple | 5 | rank | +0.0083 | 1.03 | 50.2% | +0.5 |
| xLSTM | simple | 10 | raw | −0.0045 | −0.54 | 48.3% | −1.3 |
| xLSTM | simple | 10 | rank | −0.0013 | −0.14 | 49.9% | −0.7 |
| xLSTM | simple | 20 | raw | −0.0158 | −1.46 | 45.5% | −1.6 |
| xLSTM | simple | 20 | rank | −0.0121 | −1.00 | 44.9% | −1.7 |
| Mamba | simple | 5 | raw | +0.0051 | 0.76 | 51.6% | +0.2 |
| Mamba | simple | 5 | rank | +0.0046 | 0.63 | 52.3% | +1.0 |
| Mamba | simple | 10 | raw | +0.0014 | 0.20 | 50.1% | −1.2 |
| Mamba | simple | 10 | rank | +0.0008 | 0.10 | 49.6% | −1.6 |
| Mamba | simple | 20 | raw | −0.0058 | −0.80 | 47.4% | −0.5 |
| Mamba | simple | 20 | rank | −0.0111 | −1.36 | 44.8% | −1.8 |

The xLSTM walk-forward run uses the runner defaults (9 yearly folds). Its fold ICs range from −0.019 to +0.026.

**LightGBM early-stopping ablation** (walk-forward, $h = 5$, mean IC):

| Stopping metric | Minimum trees | Raw target | Rank target | Folds with ≤ 2 trees (raw / rank) |
|---|---|---|---|---|
| validation L2 | 1 | +0.0049 | +0.0074 | 11 / 12 of 36 |
| validation rank IC | 1 | +0.0048 | +0.0052 | 5 / 8 of 36 |
| validation rank IC | 50 (default) | +0.0050 | +0.0074 | 0 |

**Volatility target, for comparison.** LightGBM on `fwd_vol_5d` (forward realized volatility) reaches a rank IC of 0.40 walk-forward and 0.39 simple, with $t > 50$.

## 3. Reading the cumulative rank IC: why 11 is inside ±21

`plot_rank_ic` draws $S_t = \sum_{s \le t} \mathrm{IC}_s$. Over any interval, its slope is the mean IC.

**Noise of the sum.** With no skill, $\mathbb{E}[\mathrm{IC}_t] = 0$ and

$$\operatorname{Var}(S_T) = \sum_{s,t} \operatorname{Cov}(\mathrm{IC}_s, \mathrm{IC}_t) \approx T\,\Omega, \qquad \Omega = \gamma_0 + 2\sum_{k \ge 1} \gamma_k ,$$

where $\gamma_k$ is the lag-$k$ autocovariance and $\Omega$ the long-run variance. Daily ICs are autocorrelated for two reasons:
- the $h$-day returns of dates $t$ and $t+k$ share $h-k$ days;
- the scores themselves move slowly.

**Default run** (LightGBM, walk-forward, $h = 5$, raw target):
- $T = 2212$ and $\sqrt{\gamma_0} = 0.1305$.
- The autocorrelations $\rho_1,\dots,\rho_4$ are 0.57, 0.38, 0.21, 0.08, and slightly negative from lag 5 to 15.

**Estimating $\Omega$.** The Newey–West estimator with $L$ lags is

$$\hat\Omega_L = \hat\gamma_0\Big[1 + 2\sum_{k=1}^{L}\Big(1 - \tfrac{k}{L+1}\Big)\hat\rho_k\Big].$$

| Estimator | $\sqrt{\hat\Omega}$ | Band $\pm 2\sqrt{T\hat\Omega}$ | $z = S_T/\sqrt{T\hat\Omega}$ |
|---|---|---|---|
| no autocorrelation, $\sqrt{\gamma_0}$ | 0.131 | ±12.3 | 1.80 |
| Newey–West, $L = h-1 = 4$ (the earlier 0.21) | 0.209 | ±19.7 | 1.12 |
| Newey–West, $L = 2h = 10$ (code default) | 0.222 | ±20.9 | 1.06 |
| Newey–West, $L = 3h = 15$ | 0.218 | ±20.5 | 1.08 |
| Hansen–Hodrick, unweighted to lag $h-1$ | 0.243 | ±22.9 | 0.97 |

- **The earlier 0.21** was $\sqrt{\hat\Omega_4}$. For example, $\hat\Omega_4 = 0.1305^2\,[1 + 2(0.8 \cdot 0.57 + 0.6 \cdot 0.38 + 0.4 \cdot 0.21 + 0.2 \cdot 0.08)] = 0.0437$.
- **Why the code now uses $L = 2h$.** At $L = h-1$, the Bartlett weights shrink the large low-lag terms by 20–60%, which understates the noise. $L = 2h$ and $L = 3h$ agree, so the estimate has converged. Hansen–Hodrick ignores the negative tail beyond lag $h-1$ and overstates the noise.

**End value against the band.** $S_T = 0.0050 \times 2212 = 11.0$, inside ±21. The ratio $z = S_T / \sqrt{T\hat\Omega} = \overline{\mathrm{IC}} / \sqrt{\hat\Omega/T}$ *is* the Newey–West t-statistic, so the band and the t-test are the same test. The band grows like $\sqrt{t}$, about ±7 after one year.

**Smallest mean IC that clears $t = 2$.** It is $2\sqrt{\hat\Omega/T}$: about 0.0095 for the walk-forward test (2,212 days) and about 0.011–0.016 for the simple test (1,013 days).

Practical reading of the plot:
- Read the slope over long stretches.
- Ignore moves shorter than $h$ days: they are shared returns.
- Compare the end value with $\pm 2\sqrt{T\hat\Omega}$.
- Market direction does not enter: a per-date rank is unchanged by a market-wide move.

## 4. Assessment

1. **No configuration shows skill.** The largest $t$ is 2.29 out of 25 runs. For 25 independent null t-statistics the expected maximum is about 2.0, so the best run is what selection alone produces.
2. **The economic size is negligible.** The top-50 excess return is at most 1.7%/yr gross. For comparison, a 40% weekly turnover traded at 10 bp per side costs $0.8 \times 0.001 \times 52 \approx 4.2\%$/yr.
3. **Weak but consistent patterns.**
   - For LightGBM, the rank target beats the raw target in 5 of 6 comparisons (all but simple at $h = 20$). It does not help xLSTM or Mamba.
   - The sequence models do no better than LightGBM.
   - Horizons of 10 and 20 days are flat or negative on the 2023–2026 test.
4. **Rank-IC early stopping alone does not help.** The 50-tree floor matters more. The trees stop at a median of 10–16 rounds, so the models are shallow and unstable: removing the 8 corporate-action dates (under 0.1% of rows) moved the walk-forward IC from +0.0087 to +0.0049, about 0.8 standard errors.
5. **Risk is predictable, return is not.** Rank IC is 0.40 for forward volatility against about 0.005 for forward return, with the same features and model. Any design should exploit the predictable part.

**Likely causes.**
- *Feature lookback.* The features look back at most 100 days. The documented price effects need other lookbacks:
  - 12–1-month momentum (Jegadeesh & Titman 1993);
  - 1-month reversal (Jegadeesh 1990; Lehmann 1990);
  - distance to the 52-week high (George & Hwang 2004);
  - low volatility and low beta (Ang et al. 2006; Frazzini & Pedersen 2014).
- *Features not normalized per date.* The target is cross-sectional but the features are not ranked per date, so models spend capacity on market-wide time effects. Gu, Kelly & Xiu (2020) rank-normalize characteristics per date.
- *No country or sector neutralization* across 8 national indices.
- *Breadth.* There are 229 stocks and about 2,900 dates. Neural gains in the literature come from about 30K stocks and 94 characteristics (Gu, Kelly & Xiu 2020).

**If the approach keeps failing, try these in order:**
1. **Richer cross-sectional features with LightGBM.** Add 12–1 momentum, 1-month reversal, the 52-week-high ratio, 20/60-day realized and downside volatility, beta, idiosyncratic volatility and residual momentum (Blitz, Huij & Martens 2011). Rank all features per date and neutralize the target by country and sector. Use $h = 21$ with weekly rebalancing. Judge on the top-50 return net of costs.
2. **A risk-first portfolio.** Build minimum-variance, inverse-volatility or risk-parity portfolios under the 1–5% and 50-name constraints, from the predictable volatility and covariance, with an optional momentum tilt.
3. **The modular design in §5.**

Any model must beat these baselines after costs: equal weight over the universe, the top 50 by 12–1 momentum, inverse volatility, and minimum variance with Ledoit–Wolf shrinkage.

## 5. Proposed three-network design: review

The design follows the classic alpha model → risk model → optimizer pipeline (Grinold & Kahn 2000).
- *For:* each stage has its own metric and can be checked alone.
- *Against:* separate objectives do not maximize net portfolio utility.
- *Remedy:* train the stages separately, then fine-tune end to end through a differentiable allocator (§5.3).

### 5.1 Network 1: trend score (long-only)

**Target.** For a long-only book, an "upward trend" means a high risk-adjusted return relative to the other stocks. Two choices:
- *Forward trend t-statistic:* $y_{i,t} = \hat\beta / \mathrm{se}(\hat\beta)$, from regressing $\log P_{i,t+1..t+h}$ on time. It rewards smooth rises and penalizes jumps.
- *Forward Sharpe ratio:* $r_{i,t\to t+h} / \hat\sigma_{i,t}$.

Use $h \approx 21$ days.

**Loss.** Only the top of the ranking matters. Use a listwise softmax cross-entropy per date (ListNet, Cao et al. 2007):

$$\mathcal{L}_t = -\sum_i p_{i,t}\log\frac{e^{s_{i,t}}}{\sum_j e^{s_{j,t}}}, \qquad p_{i,t} = \frac{e^{\tilde y_{i,t}/\tau}}{\sum_j e^{\tilde y_{j,t}/\tau}},$$

where $\tilde y$ is the per-date normal score and a small temperature $\tau$ concentrates the weight on the top names. LambdaRank-style NDCG@50 weights are an alternative (Burges 2010). $\operatorname{softmax}(s)$ is itself a long-only weight vector.

**Architecture.**
1. A shared per-stock temporal encoder: a GRU/LSTM, or the existing xLSTM/Mamba.
2. One cross-sectional self-attention layer over the stocks of a date, without positional encoding. It is permutation-equivariant and handles a changing universe. MASTER (Li et al. 2024) combines intra-stock and inter-stock attention in the same way.
3. A score head.

Constraints:
- The lookback must reach at least 252 days (or include monthly aggregates) to see momentum.
- With about 2,900 dates, keep the network under about 50K parameters.

### 5.2 Network 2: volatility score (normal vs event, downside-weighted)

**Decomposition with daily data.** Bipower variation (Barndorff-Nielsen & Shephard 2004) needs intraday prices. With daily data:
- *Event days* are scheduled announcements, such as earnings and ex-dividend dates, plus detected jumps $|r_t| > c\,\hat\sigma_t$ with $c \approx 4$.
- *Normal days* are all other days.

There are four targets over the next $h$ days:

$$RS^-_{t} = \sum_{\text{normal}} r^2\,\mathbb{1}[r<0], \quad RS^+_{t} = \sum_{\text{normal}} r^2\,\mathbb{1}[r>0], \quad J^-_t = \sum_{\text{event}} r^2\,\mathbb{1}[r<0], \quad J^+_t = \sum_{\text{event}} r^2\,\mathbb{1}[r>0].$$

Realized semivariances come from Barndorff-Nielsen, Kinnebrock & Shephard (2010). Negative semivariance is the more persistent and more informative part (Patton & Sheppard 2015).

**Loss: accuracy, not preference.** Fit each component with QLIKE, which is robust to noise in the realized-variance proxy (Patton 2011):

$$\mathcal{L}(\hat\sigma^2, RV) = \frac{RV}{\hat\sigma^2} - \log\frac{RV}{\hat\sigma^2} - 1 .$$

**Score: apply the preference after forecasting.**

$$\text{vol score} = -\log\big(\widehat{RS}^- + \lambda^+ \widehat{RS}^+ + \lambda_J^- \hat J^- + \lambda_J^+ \hat J^+\big), \qquad \lambda^+ < 1,\ \lambda_J^+ < \lambda_J^- ,$$

so more downside volatility gives a lower score. Alternatively, pass the four forecasts to network 3 and let the allocation decide. Putting the asymmetry into the loss instead would bias the forecasts and mix measurement with preference.

**Events.** `data/` has no earnings calendar yet. Coverage of past European announcements in yfinance (`get_earnings_dates`) is uneven, so check it before relying on it. The size of past announcement moves persists per stock, so a baseline event forecast is the mean squared return over the last 8 announcements.

**Architecture.**
- *Baselines:* HAR-RV (Corsi 2009) and GJR-GARCH (already in `scenario_generation/fhs`). Both are strong.
- *Network:* the shared temporal encoder with one head per component.
- *Inputs:* $r$, $|r|$, signed $r^2$, the high–low range (Parkinson 1980), volume, and days to the next event.

This is the stage where JEPA pretraining is most plausible (`documents/jepa.md`, §2).

### 5.3 Network 3: allocator

**Do not feed the raw covariance column.** As a per-stock input, column $i$ of $\hat\Sigma$ has three problems:
- it is indexed by the *other* stocks, so it depends on their order;
- its length changes with the universe;
- it is noisy: $\hat\Sigma$ has rank at most $T-1$, so it is singular with 60 days for 229 stocks.

Use permutation-equivariant forms instead:
- **(a) Factor exposures.** Use the loadings on the first $k = 5$–10 principal components of a shrunk correlation matrix, or on index, country and sector factors, plus idiosyncratic volatility. Each stock's input becomes (trend score, volatility forecasts, $k$ loadings, idiosyncratic volatility).
- **(b) Correlation as an attention bias:** $\operatorname{softmax}_j(q_i^\top k_j/\sqrt d + \beta\,\hat\rho_{ij})$, a graph transformer.
- **(c) Covariance in the objective rather than the input.** Portfolio variance $w^\top\hat\Sigma w$ is computed exactly, so the network never has to learn the quadratic form.

Recommended: (a) for the inputs and (c) for the risk. Estimate $\hat\Sigma$ on at least one year of returns, with Ledoit–Wolf (2004) linear shrinkage, nonlinear shrinkage (Ledoit & Wolf 2020) or DCC-GARCH.

**Constraints.** The book holds 50 names, each at 1–5%, with $\sum w = 1$. The cardinality constraint is combinatorial, so work in two stages:
1. Select the top 50 by score.
2. Set weights in the capped simplex $\{w : \mathbf 1^\top w = 1,\ 0.01 \le w_i \le 0.05\}$. It is feasible, since $50 \times 1\% \le 1 \le 50 \times 5\%$.

Two differentiable ways to produce those weights:
- **Projection:** a softmax followed by a Euclidean projection onto the capped simplex. It is sort-based, $O(N\log N)$, and differentiable almost everywhere.
- **Convex optimization layer** (cvxpylayers, Agrawal et al. 2019; OptNet, Amos & Kolter 2017):

$$w^\star = \arg\max_{w}\ \hat\mu^\top w - \tfrac{\gamma}{2}\,w^\top\hat\Sigma w - \kappa\,\lVert w - w^{\text{prev}}\rVert_1 \quad \text{s.t. } \mathbf 1^\top w = 1,\ 0.01 \le w \le 0.05 .$$

  Here $\hat\mu = g_\theta(\text{scores})$, and $\gamma$ and $\kappa$ may be learned. Gradients come from implicit differentiation of the KKT conditions.

**Recommendation.** Network 3 should be a small network that outputs $\hat\mu$ (and possibly risk adjustments), feeding the convex layer. The data hold only about 600 weekly decisions, too few for a free-form allocator. The optimizer supplies the inductive bias and guarantees the constraints.

**Training objective.** Use realized next-week utility net of costs, $\overline{R_p - C} - \tfrac{\gamma}{2}\widehat{\operatorname{Var}}(R_p)$, or a differentiable Sharpe ratio over consecutive weeks (Zhang, Zohren & Roberts 2020). FHS paths (`scenario_generation/fhs`) can add simulated training scenarios.

**Turnover cost.**
- *As proposed: a fixed cost $c$ per share.* The cost is $c\,|\Delta n_i| = c\,V|\Delta w_i|/P_i$, a proportional cost scaled by $1/P_i$. It penalizes cheap shares, which is not how brokers charge.
- *Realistic model,* with $f$ the fixed fee per order, $s_i$ the bid–ask spread and $b$ a broker percentage:

  $$C(\Delta w) = \sum_i \Big[f\,\mathbb 1(\Delta w_i \ne 0) + \big(\tfrac{s_i}{2} + b\big)\,V\,|\Delta w_i|\Big].$$

  At $V = 15$K € and about 300 € per position, a 2 € fee is 0.67% of a full-position trade, so the fixed fees dominate.
- *Stability.* The proportional part is L1 and convex. It creates a no-trade region (Davis & Norman 1990). The optimal policy then trades only part of the way toward an aim portfolio (Gârleanu & Pedersen 2013).
- *The fixed part is L0 and non-convex.* Handle it in three ways:
  1. solve with the L1 term plus a minimum trade size, skipping trades below a threshold;
  2. train with the smooth surrogate $f\,(1 - e^{-|\Delta w_i|/\varepsilon})$;
  3. evaluate the backtest with the exact cost.
- *Integer shares.* The 1–5% bounds are 150–750 €. Six stocks trade above 750 € a share (MAERSK-A/B.CO, ASML.AS, RMS.PA, ARGX.BR, ADYEN.AS) and cannot be held under the cap; 25 trade above 150 €. Filter them out or round positions.

### 5.4 Where JEPA fits

See `documents/jepa.md`.
- **Network 2:** JEPA can pretrain the temporal encoder.
- **Network 3:** a cross-sectional JEPA (masking stocks, not days) can learn co-movement embeddings, an alternative to the factor loadings of §5.3(a).
- **Not as the allocator.** A 15K € book does not move prices, so an action-conditioned world model adds nothing over a forecaster plus the optimizer.

### 5.5 Order of work

| Step | Work | Pass criterion |
|---|---|---|
| 1 | §4 features and baselines with LightGBM | top-50 net return beats the baselines |
| 2 | Network 2 | QLIKE below HAR and GJR-GARCH |
| 3 | Network 3 as a convex layer on top of steps 1–2 | net Sharpe and turnover vs. baselines |
| 4 | Network 1 | listwise model vs. LightGBM from step 1 |
| 5 | JEPA encoder as an ablation of steps 2 and 4 | vs. supervised and random-encoder controls |

## References

- Agrawal, Amos, Barratt, Boyd, Diamond, Kolter (2019). Differentiable convex optimization layers. *NeurIPS*.
- Amos, Kolter (2017). OptNet: differentiable optimization as a layer in neural networks. *ICML*.
- Ang, Hodrick, Xing, Zhang (2006). The cross-section of volatility and expected returns. *J. Finance*.
- Barndorff-Nielsen, Shephard (2004). Power and bipower variation with stochastic volatility and jumps. *J. Financial Econometrics*.
- Barndorff-Nielsen, Kinnebrock, Shephard (2010). Measuring downside risk: realised semivariance. In *Volatility and Time Series Econometrics*, OUP.
- Blitz, Huij, Martens (2011). Residual momentum. *J. Empirical Finance*.
- Burges (2010). From RankNet to LambdaRank to LambdaMART: an overview. Microsoft Research TR-2010-82.
- Cao, Qin, Liu, Tsai, Li (2007). Learning to rank: from pairwise approach to listwise approach. *ICML*.
- Corsi (2009). A simple approximate long-memory model of realized volatility. *J. Financial Econometrics*.
- Davis, Norman (1990). Portfolio selection with transaction costs. *Math. Oper. Res.*
- Frazzini, Pedersen (2014). Betting against beta. *J. Financial Economics*.
- Gârleanu, Pedersen (2013). Dynamic trading with predictable returns and transaction costs. *J. Finance*.
- George, Hwang (2004). The 52-week high and momentum investing. *J. Finance*.
- Grinold, Kahn (2000). *Active Portfolio Management*, 2nd ed. McGraw-Hill.
- Gu, Kelly, Xiu (2020). Empirical asset pricing via machine learning. *Rev. Financial Studies*.
- Hansen, Hodrick (1980). Forward exchange rates as optimal predictors of future spot rates. *J. Political Economy*.
- Jegadeesh (1990). Evidence of predictable behavior of security returns. *J. Finance*.
- Jegadeesh, Titman (1993). Returns to buying winners and selling losers. *J. Finance*.
- Ledoit, Wolf (2004). A well-conditioned estimator for large-dimensional covariance matrices. *J. Multivariate Analysis*.
- Ledoit, Wolf (2020). Analytical nonlinear shrinkage of large-dimensional covariance matrices. *Ann. Statist.*
- Lehmann (1990). Fads, martingales, and market efficiency. *Q. J. Economics*.
- Li et al. (2024). MASTER: market-guided stock transformer for stock price forecasting. *AAAI*.
- Newey, West (1987). A simple, positive semi-definite, heteroskedasticity and autocorrelation consistent covariance matrix. *Econometrica*.
- Parkinson (1980). The extreme value method for estimating the variance of the rate of return. *J. Business*.
- Patton (2011). Volatility forecast comparison using imperfect volatility proxies. *J. Econometrics*.
- Patton, Sheppard (2015). Good volatility, bad volatility. *Rev. Economics and Statistics*.
- Zhang, Zohren, Roberts (2020). Deep learning for portfolio optimization. *J. Financial Data Science*.
