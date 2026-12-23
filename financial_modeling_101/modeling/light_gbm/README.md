# LightGBM

The model maps the 13 features of stock $i$ on date $t$, $x_{i,t} \in \mathbb{R}^{13}$, to the target $y_{i,t}$. One model is pooled over all stocks and dates in the training window. It has no memory beyond what the features encode.

```powershell
uv run python -m financial_modeling_101.modeling.light_gbm.run_light_gbm
```

Set `SCHEME` (`"simple"` or `"walk_forward"`), `DATA`, `MODEL` and the windows at the top of the runner.

## Gradient boosting

The prediction is a sum of $M$ regression trees $f_m$, each fitted to the errors of the previous ones, with learning rate $\eta$:

$$F_M(x) = F_0 + \eta \sum_{m=1}^{M} f_m(x).$$

At step $m$, each sample has a gradient and a Hessian of the loss at the current prediction:

$$g_n = \partial_F \ell(y_n, F_{m-1}(x_n)), \qquad h_n = \partial_F^2 \ell(y_n, F_{m-1}(x_n)).$$

For the L2 loss $\ell = \tfrac12 (y-F)^2$, $g_n = F_{m-1}(x_n) - y_n$ and $h_n = 1$. A tree with leaves $I_1, \dots, I_J$ and leaf values $w_j$ minimizes the second-order expansion of the loss plus an L2 penalty $\lambda$. With $G_j = \sum_{n \in I_j} g_n$ and $H_j = \sum_{n \in I_j} h_n$:

$$\sum_{j=1}^{J} \Big[ G_j w_j + \tfrac12 (H_j + \lambda) w_j^2 \Big] \;\Rightarrow\; w_j^* = -\frac{G_j}{H_j + \lambda}.$$

A leaf is split into left and right children when the gain is largest:

$$\mathrm{Gain} = \frac12 \left[ \frac{G_L^2}{H_L + \lambda} + \frac{G_R^2}{H_R + \lambda} - \frac{(G_L + G_R)^2}{H_L + H_R + \lambda} \right].$$

## What LightGBM adds (Ke et al., NeurIPS 2017)

- **Histograms:** features are binned (255 bins), so a split search costs $O(\text{bins})$ instead of $O(\text{samples})$.
- **Leaf-wise growth:** the tree always splits the leaf with the largest gain, up to `num_leaves`, instead of growing level by level.
- **Sampling** (used here): rows (`bagging_fraction`) and features (`feature_fraction`) are subsampled per tree.

## Setup here

| Parameter | Default | Role |
|---|---|---|
| `objective` | `regression` (L2) | `huber` is more robust to return outliers |
| `learning_rate` | 0.03 | $\eta$ |
| `num_boost_round` / `early_stopping_rounds` | 2000 / 100 | $M$ is chosen on the validation rows (last 10% of the training window) |
| `early_stopping_metric` | `rank_ic` | mean daily rank IC on the validation rows (`l2` also possible) |
| `min_trees` | 50 | floor on $M$: the validation IC often peaks after 1–2 trees by chance |
| `num_leaves` | 31 | tree complexity |
| `min_data_in_leaf` | 500 | large leaves average out return noise |
| `feature_fraction`, `bagging_fraction` | 0.8, 0.8 | sampling per tree |
| `lambda_l2` | 1.0 | $\lambda$ |

- **One booster per target.** Each is saved as `models/fold_<k>/<target>.txt`, next to `importance.json` (total split gain per feature).
- **No scaling needed.** Trees are invariant to monotone transforms of the features.

## Expectations

- **Returns:** daily rank ICs of 0.01–0.03 are typical for price-only features (Gu, Kelly, Xiu 2020). Returns are close to noise, so early stopping often keeps few trees.
- **Volatility** is persistent, so `fwd_vol` reaches much higher rank ICs.

## References

- Friedman (2001), "Greedy function approximation: a gradient boosting machine", *Annals of Statistics*.
- Chen, Guestrin (2016), "XGBoost", KDD (second-order objective).
- Ke et al. (2017), "LightGBM: A Highly Efficient Gradient Boosting Decision Tree", NeurIPS.
