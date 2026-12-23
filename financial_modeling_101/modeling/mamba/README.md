# Mamba

The model reads the last $L = 60$ days of features of one stock, $X_i \in \mathbb{R}^{L \times 13}$, and predicts $y_{i,t}$. It uses `mambapy`, a pure-PyTorch implementation with a parallel scan that runs on CPU.

```powershell
uv run python -m financial_modeling_101.modeling.mamba.run_mamba
```

Paper summary: `C:\Users\thoma\research\state_space_models\mamba_summary.html` (Gu, Dao 2023, arXiv 2312.00752).

## State space model

Each channel $x(t)$ drives a latent state $h(t) \in \mathbb{R}^N$:

$$h'(t) = A h(t) + B x(t), \qquad y(t) = C h(t).$$

Discretized with step $\Delta$ (zero-order hold):

$$\bar A = \exp(\Delta A), \qquad \bar B = (\Delta A)^{-1}(\exp(\Delta A) - I)\,\Delta B, \qquad h_t = \bar A h_{t-1} + \bar B x_t, \quad y_t = C h_t.$$

$A$ is diagonal and real, initialized as $A_n = -(n+1)$. Each of the $D$ channels has its own state.

## Selection

Earlier SSMs keep $(\Delta, B, C)$ fixed over time, i.e. linear time-invariant (LTI). Mamba makes them functions of the current input:

$$B_t = W_B x_t, \qquad C_t = W_C x_t, \qquad \Delta_t = \operatorname{softplus}(b + W_\Delta x_t), \qquad \bar A_t = \exp(\Delta_t A).$$

- A large $\Delta_t$ resets the state toward the current input.
- A small $\Delta_t$ keeps the state and ignores the input.
- With $N = 1$, $A = -1$ and $B = 1$, the recurrence becomes a gated RNN: $h_t = (1 - g_t) h_{t-1} + g_t x_t$ with $g_t = \sigma(W x_t)$.

**Link to volatility models.**
- EWMA variance is an LTI SSM with $N = 1$.
- GJR-GARCH(1,1) has the form $\sigma^2_t = \omega + \beta \sigma^2_{t-1} + (\alpha + \gamma \mathbf{1}_{[r_{t-1} < 0]})\, r^2_{t-1}$. Its input weight depends on the input, so it is a hand-built selective SSM with $N = 1$. Mamba learns such gates with $N = 16$ states per channel.

**Computation.** The time-varying recurrence has no convolution form. It is computed by a parallel associative scan in $O(BLDN)$. The paper fuses this scan in CUDA; `mambapy` runs it in plain PyTorch, which is fine for $L = 60$.

## Block

1. The input is projected to width $ED$ ($E = 2$) in two branches.
2. Main branch: causal convolution (kernel 4) → SiLU → selective SSM.
3. Gate branch: SiLU.
4. The two branches are multiplied, then projected back to $D$.

Blocks are stacked with residual connections and RMSNorm; there is no attention and no separate MLP.

## Setup here (`model.py`, shared trainer in `modeling/sequence.py`)

$$\hat y_{i,t} = W_o \,\mathrm{Dropout}\big(\mathrm{LN}(\mathrm{Mamba}(X_i W_e)_{L})\big) + b_o.$$

| Setting | Default |
|---|---|
| Width $D$, layers | 32, 2 |
| State size $N$, expansion $E$, conv kernel | 16, 2, 4 |
| Lookback $L$ | 60 trading days of the stock's own calendar |
| Parameters | about 20K, including embedding and head |

Training is the same as for xLSTM:
- features and targets standardized on training rows;
- MSE over the targets;
- AdamW with gradient clipping;
- random `samples_per_epoch` windows per epoch;
- early stopping on validation rank IC;
- no prediction for rows without 60 days of history.

## Caveats (from the paper and its fit with this problem)

- **Context too short to matter.** Mamba's advantage is long context (thousands of steps and more). At $L = 60$, attention or a GRU costs the same.
- **Selection can hurt.** In the paper, selection hurt on regularly sampled, smooth signals (raw audio). Daily features are regularly sampled, so compare with LightGBM, xLSTM and, for volatility, HAR and GJR-GARCH.
- **CPU time.** About 2.5 s per 1,000 windows per epoch, validation included. The default walk-forward (yearly refit, 50K windows × up to 5 epochs) takes about 1–2 hours.
