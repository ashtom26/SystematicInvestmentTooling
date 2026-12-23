# xLSTM

The model reads the last $L = 60$ days of features of one stock, $X_{i} = (x_{i,t-L+1}, \dots, x_{i,t}) \in \mathbb{R}^{L \times 13}$, and predicts $y_{i,t}$. It runs on CPU with the official `xlstm` package and its pure-PyTorch backends; the CUDA kernels are neither needed nor used.

```powershell
uv run python -m financial_modeling_101.modeling.x_lstm.run_x_lstm
```

## From LSTM to xLSTM (Beck et al., NeurIPS 2024, arXiv 2405.04517)

The LSTM keeps a cell state $c_t$ with sigmoid gates $i_t, f_t, o_t \in (0,1)$:

$$c_t = f_t c_{t-1} + i_t z_t, \qquad h_t = o_t \tanh(c_t).$$

The authors name three limits of the LSTM:
- it can't revise a storage decision, since a sigmoid input gate can't outweigh what is already stored;
- its scalar cells store little;
- the recurrence through $h_{t-1}$ prevents parallel training.

xLSTM adds two cells.

### sLSTM: scalar memory, exponential gates

$$c_t = f_t c_{t-1} + i_t z_t, \quad n_t = f_t n_{t-1} + i_t, \quad h_t = o_t \frac{c_t}{n_t},$$

$$i_t = \exp(\tilde i_t), \quad f_t = \sigma(\tilde f_t) \text{ or } \exp(\tilde f_t), \quad \tilde\iota_t = W_\iota x_t + R_\iota h_{t-1} + b_\iota.$$

- **Exponential gate.** The input gate can be far above 1, so a strong new input can overwrite old memory.
- **Normalizer.** $n_t$ keeps $h_t$ bounded.
- **Stabilizer.** Overflow is avoided with $m_t = \max(\log f_t + m_{t-1}, \log i_t)$, using $i'_t = \exp(\log i_t - m_t)$ and $f'_t = \exp(\log f_t + m_{t-1} - m_t)$. The output is unchanged.
- **Memory mixing.** The recurrent matrices $R$ (block-diagonal, one block per head) mix memory cells. They also make the cell sequential.

### mLSTM: matrix memory, parallel

$$C_t = f_t C_{t-1} + i_t\, v_t k_t^\top, \qquad n_t = f_t n_{t-1} + i_t k_t, \qquad h_t = o_t \odot \frac{C_t q_t}{\max(|n_t^\top q_t|, 1)},$$

with $q_t = W_q x_t$, $k_t = W_k x_t / \sqrt{d}$ and $v_t = W_v x_t$.

- **Key-value store.** $C_t \in \mathbb{R}^{d \times d}$ stores value $v_t$ under key $k_t$; the query $q_t$ retrieves it.
- **Parallel.** The gates depend on $x_t$ only, not on $h_{t-1}$, so the whole sequence can be computed in parallel. The cell is a gated form of linear attention.

### Blocks

- **sLSTM block** (post-up-projection): sLSTM, then a gated feed-forward layer, like a Transformer layer.
- **mLSTM block** (pre-up-projection): up-projection ×2, causal convolution, mLSTM, output gate, then down-projection.
- Blocks are stacked with residual connections and normalization.

## Setup here (`model.py`, shared trainer in `modeling/sequence.py`)

$$\hat y_{i,t} = W_o \,\mathrm{Dropout}\big(\mathrm{LN}(\mathrm{xLSTM}(X_i W_e)_{L})\big) + b_o.$$

| Setting | Default |
|---|---|
| Width $d$, heads | 32, 4 |
| Blocks | 2: block 0 mLSTM, block 1 sLSTM (`slstm_at=[1]`) |
| sLSTM backend | `vanilla` (PyTorch loop over time) |
| Feed-forward expansion after the sLSTM | 1.3 |
| Lookback $L$ | 60 trading days of the stock's own calendar |
| Parameters | about 18K, including embedding and head |

Training (`SequenceTrainingConfig`):
- **Standardization.** Features and targets are standardized with training-row statistics; features are clipped at ±10.
- **Loss.** MSE averaged over the targets, so one network serves one or two targets.
- **Optimizer.** AdamW (learning rate $10^{-3}$, weight decay $10^{-4}$) with gradient clipping at 1.
- **Epochs.** Each epoch draws `samples_per_epoch` random training windows.
- **Early stopping** on the validation rank IC (patience 2) restores the best epoch. The log also shows the validation loss and the loss of a constant prediction.
- **Missing history.** Rows without 60 days of history get no prediction.

## Why it might help, and the cost

- **Vol-like reaction.** Exponential gating lets the memory reset on a large shock and then decay. This is the behaviour GARCH hard-codes, here learned from 13 inputs.
- **Data limits.** About 0.6M overlapping daily windows support only a small network, so expect a small edge over LightGBM on returns, if any.
- **CPU time.** About 2 s per 1,000 windows per epoch, validation included. The default walk-forward (yearly refit, 50K windows × up to 5 epochs) takes about 1 hour.
