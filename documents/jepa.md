# Joint-Embedding Predictive Architectures (JEPA)

Literature as of December 2026. §1 covers the architecture and evidence, §2 the use cases in this project, §3 the implementation. Many 2026 results are preprints; they are marked as such.

## 1. Architecture

### 1.1 Principle

A JEPA learns an encoder by predicting the *representation* of one part of the data from another part (LeCun 2022). There is a context $x$, a target $y$, and a conditioning variable $c$ that says what to predict: a position, a time offset or an action.

$$s_x = f_\theta(x), \qquad s_y = f_\xi(y), \qquad \hat s_y = g_\phi(s_x, c), \qquad E(x, y; c) = D(\hat s_y, s_y).$$

- $f_\theta$ is the context encoder, $f_\xi$ the target encoder and $g_\phi$ the predictor.
- $D$ is a distance: $\ell_2^2$ in I-JEPA, $\ell_1$ in V-JEPA.
- Training lowers the energy $E$ on observed pairs.

LeCun (2022) also adds a latent variable $z$ to model uncertainty, $E = \min_z D(g_\phi(s_x, c, z), s_y)$. Published JEPAs use deterministic predictors instead, so with $\ell_2$ the predictor estimates $\mathbb E[s_y \mid s_x, c]$, and with $\ell_1$ the coordinate-wise conditional median.

**Why predict in latent space.** A generative model must account for every detail of $y$, predictable or not. A JEPA is free to drop from $s_y$ whatever $x$ cannot predict. This is the property that matters for noisy data such as returns (§1.7).

| Family | Objective | Needs hand-made augmentations | Example |
|---|---|---|---|
| Generative / masked reconstruction | reconstruct $y$ in input space | no | MAE (He et al. 2022) |
| Joint-embedding invariance | $f(\mathrm{aug}_1(x)) \approx f(\mathrm{aug}_2(x))$ | yes | SimCLR, BYOL, DINO, VICReg |
| Joint-embedding predictive | $g(f(x), c) \approx f(y)$ | no (masking only) | I-JEPA, V-JEPA, data2vec (close relative) |

### 1.2 Collapse and its prevention

A constant encoder gives $E \equiv 0$. Three remedies are in use.

1. **Asymmetry: EMA target with stop-gradient** (BYOL, Grill et al. 2020; I-JEPA; V-JEPA). The target encoder is not trained by gradients:
   $$\xi \leftarrow \tau\,\xi + (1-\tau)\,\theta, \qquad \tau: 0.996 \to 1 .$$
   The analysis of Tian, Chen & Ganguli (2021) shows how the predictor and the stop-gradient avoid collapse in such dynamics. There is no full guarantee.
2. **Regularizing the batch of embeddings $Z \in \mathbb R^{N\times d}$** with VICReg (Bardes, Ponce & LeCun 2022):
   $$v(Z) = \tfrac1d\sum_j \max\big(0,\ \gamma - \sqrt{\operatorname{Var}(z_{\cdot j}) + \varepsilon}\big), \qquad c(Z) = \tfrac1d\sum_{i\ne j} \operatorname{Cov}(Z)_{ij}^2 .$$
3. **SIGReg** (LeJEPA, §1.5), which pushes the embedding distribution toward an isotropic Gaussian.

**Collapse diagnostics.** Watch the per-dimension standard deviation of the embeddings. Also watch RankMe, the effective rank $\exp(H(\sigma/\lVert\sigma\rVert_1))$ of the embedding singular values $\sigma$ (Garrido et al. 2023).

### 1.3 I-JEPA (Assran et al. 2023, CVPR)

- **Data:** images cut into ViT patches. One context block (scale 0.85–1.0, unit aspect ratio) and $M = 4$ target blocks (scale 0.15–0.2, aspect ratio 0.75–1.5). Context patches that overlap targets are removed.
- **Targets:** the EMA target encoder sees the *full* image. Targets are taken from its output: "masking the output of the target-encoder, not the input".
- **Predictor:** a narrow ViT (width 384, depth 12 for ViT-H). It receives the context tokens plus mask tokens, which are a shared learned vector plus the target positional embedding.
- **Loss:** mean $\ell_2^2$ over target patch tokens.
- **Results:** ImageNet-1K linear probe 79.3% (ViT-H/14, 300 epochs) and 81.1% (ViT-H/16 at 448 px). Pretraining took 16 A100 GPUs under 72 hours.
- It beats pixel-reconstruction methods (MAE) on linear probing and low-shot transfer.

### 1.4 V-JEPA, V-JEPA 2, V-JEPA 2-AC, V-JEPA 2.1

- **V-JEPA** (Bardes et al. 2024, arXiv 2404.08471)
  - Video, 3-D multi-block masks: short-range (8 blocks, 15% of each frame) and long-range (2 blocks, 70%). The average masking ratio is about 90%.
  - $\ell_1$ loss ("more stable"), EMA target, stop-gradient, a 12-block predictor of width 384.
  - Trained on VideoMix2M (about 2M videos).
  - Frozen ViT-H/16: K400 81.9%, SSv2 72.2%, IN-1K 77.9% (abstract; the repository lists 77.4% for IN-1K).
- **V-JEPA 2** (Assran et al. 2025, arXiv 2506.09985)
  - Over 1M hours of video (22M videos) plus images; encoders up to 1B parameters (ViT-g).
  - SSv2 77.3% top-1; EPIC-KITCHENS-100 anticipation recall@5 39.7.
- **V-JEPA 2-AC**, the action-conditioned world model
  - The encoder is frozen. A new predictor (about 300M parameters, block-causal transformer) predicts the next-frame representation from the current one, the action and the end-effector state.
  - Trained with teacher forcing plus short rollouts on under 62 hours of unlabeled robot video (DROID).
  - Planning uses the cross-entropy method (CEM) in a model-predictive-control loop. The energy is the $\ell_1$ distance between the predicted and the goal-image representations.
  - Zero-shot pick-and-place on Franka arms. About 16 s per action on one RTX 4090, against about 4 min for a video-generation world model (Cosmos).
- **V-JEPA 2.1** (Mur-Labadia et al. 2026, arXiv 2603.14482)
  - A dense loss on all tokens (visible and masked), deep self-supervision on intermediate layers, multi-modal tokenizers, up to ViT-G (2B parameters).
  - SSv2 77.7%. The abstract reports a 20% higher robot grasp success than V-JEPA 2-AC; the body cites 10% in one place.

### 1.5 LeJEPA and SIGReg (Balestriero & LeCun 2025, arXiv 2511.08544)

**Theory.** Under a fixed covariance scale, the isotropic Gaussian is the unique embedding distribution that minimizes the integrated squared bias of downstream linear, kNN and kernel probes.

**SIGReg** enforces it with random 1-D projections:
1. Draw directions $a_m$ uniformly on the unit sphere, $m = 1..M$, with $M$ = 256–1024.
2. Project the embeddings, $u_{nm} = a_m^\top f(x_n)$.
3. Test each projection against $\mathcal N(0,1)$ with the Epps–Pulley statistic:

$$T_m = N\!\int \big|\hat\varphi_m(t) - e^{-t^2/2}\big|^2 w(t)\,dt, \qquad \hat\varphi_m(t) = \frac1N\sum_n e^{\,i t u_{nm}}, \qquad w(t) = e^{-t^2},$$

$$\mathrm{SIGReg} = \frac1M\sum_m T_m .$$

The integral uses trapezoidal quadrature with 17 points on $[-5, 5]$. By the Cramér–Wold theorem, if every 1-D projection is $\mathcal N(0,1)$, the distribution is $\mathcal N(0, I)$. The cost is linear in $N$ and $d$.

**Loss.** $\mathcal L = \lambda\,\mathrm{SIGReg} + (1-\lambda)\,\mathcal L_{\text{pred}}$, with $\lambda \approx 0.05$.
- *Removed:* stop-gradient, the teacher–student pair and hyperparameter schedules (the experiments still use a warm-up and cosine learning rate).
- *Results:* IN-1K linear probe 79% with ViT-H/14. The training loss tracks probe accuracy, so it can serve for model selection without labels.

### 1.6 Action-conditioned JEPAs and libraries for planning

EB-JEPA (Terver et al. 2026, arXiv 2602.03604) is a library that packages:
- JEPA encoders and predictors;
- VICReg and SIGReg regularizers;
- MPPI and CEM planners.

Its examples cover image, video and action-conditioned video (97% planning success on "Two Rooms"). Each trains on a single GPU in a few hours. Many 2026 preprints build planners on JEPA world models. They matter here only if actions change the state (§2.4).

### 1.7 What JEPAs learn

- **Littwin et al. (2024, NeurIPS):** in deep linear models, JEPA learns *high-influence* features first, those with large regression coefficients. MAE favors high-covariance features, even when they are noisy. The bias "takes hold only when the encoder is deep".
- **Balestriero & LeCun (2024, ICML):** reconstruction objectives favor the high-variance subspace, which may carry little task information.
- **Relevance to returns.** Most of the variance of daily returns is unpredictable noise. A reconstruction objective spends capacity on it, while a JEPA is biased toward the predictable part: the volatility regime, slow trend and co-movement. That is the main argument for JEPA in finance. It is an argument, not evidence (§1.9).

### 1.8 Other domains

- Graphs: Graph-JEPA (Skenderi et al. 2023, arXiv 2309.16014).
- GPS trajectories: T-JEPA (arXiv 2406.12913).
- Language: LLM-JEPA (Huang, LeCun & Balestriero, ICLR 2026). It adds a JEPA term to LLM training and reports gains and less overfitting.
- Vision–language: VL-JEPA (arXiv 2512.10942, ICLR 2026). It predicts text embeddings, with about half the trainable parameters of a token-space baseline.

### 1.9 Time series and finance: evidence

| Work | Context → target | Collapse prevention | Data | Result | Caveat |
|---|---|---|---|---|---|
| TS-JEPA (Ennadir et al. 2025, arXiv 2509.25449) | 70% of patches masked → their latents | EMA ($m = 0.998$), $\ell_1$ | UCR classification; ETT, Weather, Electricity | beats TS2Vec on 4 of 5 classification sets | autoregressive model better at short-term forecasting on 2 of 3 sets; sensitive to learning rate |
| LaT-PFN (Verdenius et al. 2024, arXiv 2405.10093) | related series → next latent of the held-out series | EMA, stop-gradient | synthetic prior; ETT, ECL, Traffic | zero-shot MSE close to ARIMA | univariate; ARIMA better on ETTh1 |
| CF-JEPA (Lee & Sim 2026, arXiv 2606.07031) | random crop → multi-horizon *future* latents, no masking | EMA (online encoder for classification, EMA encoder for forecasting) | UCR/UEA, ETT | abstract: −27% multivariate MSE | baseline of the 27% not stated |
| Feng et al. 2026 (arXiv 2609.31680) | input window → horizon latent | SIGReg, $\lambda = 0.1$ | 5 temporal and 6 traffic benchmarks, 9 backbones | FEDformer up to −6.4% MAE; STGCN up to −8.3% | Autoformer +15.5% MAE, ASTGCN +10.4%: **backbone-dependent, not a universal gain** |
| STOCK-JEPA (Luo et al. 2026, arXiv 2610.07006) | 126 days × 40 features → revision of the 21-day-future embedding relative to a ridge prior | EMA 0.996, stop-gradient | China 5,669 and US 10,152 stocks, daily; test 2024-01 → 2026-06 | RankIC 11.2% (CN), 13.0% (US); top-30 long-only net Sharpe 1.50 (CN, 5 bp) | preprint; FactorVAE has the higher US IC; costs omit market impact |
| Market-Conditioned JEPA (Wang et al. 2026, arXiv 2611.13572) | 960 minute bars → latents at 1, 60 and 240 bars; training-only conditioning on other assets' future latents | EMA $\tau: 0.996 \to 1$ | Chinese A-shares, 1-minute bars, 2015–2025 | 5-day RankIC 0.107 vs 0.104 per-asset JEPA; 120-minute volatility RankIC 0.52 vs 0.44 | return gains small ($t \approx 1.8$–2.3); one market |
| QuadGlyph-JEPA (Reddy 2026, arXiv 2612.16795) | 3 image quadrants → 4th quadrant; controls with shuffled targets and VICReg only | VICReg | 100 US stocks, 560 days | **aligned targets do not beat shuffled targets** (ΔAUC −0.002, CI [−0.019, 0.001]); no arm beats buy-and-hold | small panel; one rising period |
| Merchant et al. 2026, "Towards Financial World Modeling" (arXiv 2610.09048) | 18 encoder strategies including 5 LeJEPA variants, frozen ridge probes | various | all US stocks, 1 Hz, 2008–2025 | 15-minute return rank IC: untrained ViT 0.017, LeJEPA 0.017–0.020, best SSL 0.021, supervised 0.031 | supervised dominates; SSL barely beats an untrained encoder |

Fin-JEPA (Y. Wang, SSRN 6855118) could not be retrieved. A secondary summary reports no trading signal (AUC ≈ 0.49); this is unconfirmed.

**Synthesis.**
1. Positive return results come from large universes (5–10K stocks), Chinese A-shares (higher short-horizon predictability than European large caps) and preprints without matched controls.
2. Controlled studies find no gain or a backbone-dependent one (QuadGlyph, Merchant et al., Feng et al.).
3. Volatility and liquidity targets reach far higher rank IC than returns, which is consistent with §4 of `documents/experiments.md`.

Expect JEPA to help, if at all, as a representation for risk targets, and to be measured against strong controls.

## 2. Use cases in this project

The networks referred to below are defined in `documents/experiments.md`, §5.

### 2.1 Temporal JEPA as the encoder of network 2 (most promising)

- **Inputs per stock-day:** $r$, $|r|$, $r^2\mathbb 1[r>0]$, $r^2\mathbb 1[r<0]$, log high–low range, log volume ratio, an event flag and days to the next event.
- **Tokens:** weekly patches ($p = 5$ days) embedded linearly.
- **Context:** the last $C = 24$ patches (120 days).
- **Targets:** the next $K = 4$ weekly patches, *each encoded alone* by the target encoder. If the target encoder also saw the context, the predictor could copy context information, so the target must carry future information only (as in STOCK-JEPA).
- **Optional extra targets:** 15% of interior context patches masked, as in TS-JEPA.
- **Predictor:** two transformer layers over [context tokens; offset queries $q_k$] → $\hat s_{C+k}$.
- **Downstream:** pool the context embedding, then fit one QLIKE head per volatility component ($RS^-$, $RS^+$, $J^-$, $J^+$), with the encoder frozen or fine-tuned.
- **Baselines:** HAR-RV and GJR-GARCH.

The latent target can drop the unpredictable sign of future returns and keep their scale. That is what network 2 needs.

### 2.2 Cross-sectional JEPA for the covariance input of network 3

On each date $t$, for stocks $i \in I_t$:
- the target is $z_{i} = f_\xi(r_{i,t+1..t+5})$, the latent of the stock's next-week window;
- the query is $q_i = u_\psi(f_\theta(\text{history}_{i,\le t}))$, computed from the stock's own past only.

A random 30–50% subset $M$ of stocks is masked. A set-transformer predictor (no positional encoding) predicts each masked latent from the visible ones:

$$\hat z_j = g_\phi\big(q_j,\ \{z_i\}_{i \notin M}\big), \qquad j \in M .$$

To read stock $j$'s next week off the other stocks' weeks, $q_j$ must encode *which* stocks $j$ moves with, and how strongly: a learned, time-varying factor exposure.

- **Look-ahead:** $q_j$ uses data up to $t$ only. The future windows serve as training signal, never as inputs at inference (compare the training-only conditioning of Market-Conditioned JEPA).
- **Properties:** permutation-equivariant and robust to universe changes. This replaces the raw covariance column with $q_i$ in each stock's input (trend score, volatility forecasts, $q_i$).
- **Test:** build minimum-variance portfolios from $\hat\Sigma = QQ^\top + D$, with $Q$ the stacked $q_i$ and $D$ the idiosyncratic variances. Compare their out-of-sample variance with Ledoit–Wolf and PCA covariances.

### 2.3 Network 1 (trend)

Use the §2.1 embeddings as extra inputs to the listwise trend head. The evidence in §1.9 predicts a small gain at best, so treat it as an ablation.

### 2.4 Not useful here

- **An action-conditioned world model for allocation.** A 15K € book does not move prices, so $p(s_{t+1} \mid s_t, a_t) = p(s_{t+1} \mid s_t)$. The action only enters the P&L, which is known given returns. Planning in latent space would reduce to forecasting plus the optimizer of network 3.
- **JEPA as the allocator itself.** JEPA is a representation-learning objective, not a decision rule.

### 2.5 Data scale and protocol

- **Scale.** The panel has 641K stock-days from 229 stocks, overlapping and strongly correlated. JEPA successes use $10^6$–$10^9$ samples, and STOCK-JEPA used 5–10K stocks. The per-stock encoder does not depend on the universe, so it can be pretrained on a wider set (all liquid European stocks, which needs a data-pipeline extension) and given heads fitted on the 229.
- **Controls, all with the same head and data:**
  1. hand-crafted features with LightGBM;
  2. a randomly initialized frozen encoder, the "untrained floor" of Merchant et al.;
  3. the same encoder trained supervised end to end;
  4. JEPA with shuffled targets (QuadGlyph).
- **Go criterion:** JEPA (frozen or fine-tuned) beats 1 and 3 with $t > 2$, and clearly beats 2 and 4.

## 3. Implementation

### 3.1 Public libraries

| Library | Content | License | Use here |
|---|---|---|---|
| [facebookresearch/ijepa](https://github.com/facebookresearch/ijepa) | I-JEPA training code; ViT-H/g checkpoints | see the repo's LICENSE; archived 2024-08-01 | reference for masking and EMA |
| [facebookresearch/jepa](https://github.com/facebookresearch/jepa) | V-JEPA training, frozen evaluations, checkpoints | see the repo's LICENSE | reference |
| [facebookresearch/vjepa2](https://github.com/facebookresearch/vjepa2) | V-JEPA 2, 2.1, 2-AC; checkpoints ViT-L → ViT-G; Hugging Face and torch.hub | MIT (a few files Apache-2.0) | reference for the action-conditioned predictor and CEM |
| [facebookresearch/eb_jepa](https://github.com/facebookresearch/eb_jepa) | modular JEPA library: encoders, predictors, VICReg/SIGReg, MPPI/CEM planners | Apache-2.0 | best code reference for a small custom JEPA |
| [lejepa](https://github.com/galilai-group/lejepa) (`pip install lejepa`) | SIGReg loss (slicing, Epps–Pulley), minimal training scripts | see the repo | drop-in anti-collapse term |
| [stable-pretraining](https://github.com/galilai-group/stable-pretraining) | Lightning SSL framework: LeJEPA, I-JEPA (PyTorch), BYOL, VICReg…; probe and RankMe/LiDAR callbacks | MIT | optional harness and collapse metrics |
| Hugging Face `transformers` | `IJepaModel` (`facebook/ijepa_vith14_1k`), `VJEPA2Model` (`facebook/vjepa2-vitl-fpc64-256`) | per model card | vision only, not applicable to this data |

No maintained time-series JEPA package exists. Code for the time-series and finance papers in §1.9 was not checked. **Recommendation:** implement the JEPA in `modeling/jepa/`, in about 300 lines of PyTorch. Reuse the backbones of `modeling/sequence.py` (`build_xlstm`, `build_mamba`) and optionally `lejepa` for SIGReg; use `eb_jepa` as a reference.

### 3.2 Module design

```
modeling/jepa/
    model.py      JEPAConfig (pydantic), PatchEmbed, TemporalJEPA (encoder, EMA target, predictor)
    pretrain.py   pretraining loop, masking sampler, collapse diagnostics, checkpoints per fold
    features.py   JEPAEncoderModel: frozen encoder -> embeddings, used as Model inputs (training protocol)
    README.md
```

`JEPAConfig` fields:

| Field | Value |
|---|---|
| `patch_len` | 5 |
| `context_patches` | 24 |
| `target_offsets` | [1, 2, 3, 4] |
| `interior_mask_ratio` | 0.15 |
| `d_model` | 64 |
| `predictor_layers` | 2 |
| `backbone` | xlstm, mamba or transformer |
| `collapse` | ema or sigreg |
| `ema_tau` | (0.996, 1.0) |
| `sigreg_lambda` | 0.05 |
| `sigreg_slices` | 256 |
| `training` | `SequenceTrainingConfig` |

### 3.3 Training step

```python
def step(x_ctx, x_tgt, offsets):                    # (B, C*p, F), (B, K, p, F), (B, K)
    s_ctx = enc(patch(x_ctx))                       # (B, C, d)
    q = offset_emb(offsets)                         # (B, K, d)
    s_hat = pred(torch.cat([s_ctx, q], 1))[:, -K:]  # (B, K, d)
    if cfg.collapse == "ema":
        with torch.no_grad():                       # each target window encoded alone
            s_tgt = F.layer_norm(ema_enc(patch(x_tgt.flatten(0, 1))).mean(1), (d,)).view(B, K, d)
        loss = (s_hat - s_tgt).abs().mean()
    else:                                           # LeJEPA: same encoder, gradients flow
        s_tgt = enc(patch(x_tgt.flatten(0, 1))).mean(1).view(B, K, d)
        lam = cfg.sigreg_lambda
        loss = (1 - lam) * (s_hat - s_tgt).pow(2).mean() + lam * sigreg(s_ctx.mean(1))
    loss.backward(); clip_grad_norm_(params, 1.0); opt.step(); opt.zero_grad()
    if cfg.collapse == "ema":
        ema_update(ema_enc, enc, tau(step_idx))     # tau rises linearly 0.996 -> 1


def sigreg(z, n_slices=256, t=torch.linspace(-5, 5, 17)):
    a = F.normalize(torch.randn(z.shape[1], n_slices), dim=0)
    u = (z @ a)[..., None] * t                      # (N, M, T)
    err = (u.cos().mean(0) - torch.exp(-t**2 / 2))**2 + u.sin().mean(0)**2
    return z.shape[0] * torch.trapezoid(err * torch.exp(-t**2), t).mean()
```

### 3.4 Rules specific to this project

- **No look-ahead through pretraining.** For walk-forward fold $k$, pretrain only on windows whose targets end before the fold's validation start, using the same purge as `split_rows`. Pretraining once on 2015–2026 and then evaluating walk-forward leaks the test period into the representation.
- **Normalization.** Standardize inputs with training-window statistics, as `SequenceModel` does. Apply LayerNorm to target embeddings.
- **Diagnostics every epoch:**
  - the embedding standard deviation per dimension (it tends to 0 under collapse);
  - RankMe;
  - the JEPA loss compared with an "identity" predictor that returns the last context embedding;
  - a cheap linear probe on QLIKE for $RS^-$.
- **Cost.** Patching shortens a 120-day window to 24 tokens. Measured xLSTM cost on 60-step windows is about 2 s per 1K windows, and the EMA forward pass and predictor add about 50%. Expect roughly 30–60 min per fold for 1M pretraining windows on CPU. This is an estimate; measure it on the first fold.

### 3.5 Experiments

| ID | Question | Comparison | Metric |
|---|---|---|---|
| J1 | Does the §2.1 encoder improve volatility forecasts? | controls 1–4 of §2.5, HAR, GJR-GARCH | QLIKE per component; walk-forward, Newey–West $t$ on loss differences |
| J2 | EMA or SIGReg? | J1 encoder, both variants | J1 metric, collapse diagnostics |
| J3 | Does the §2.2 cross-sectional JEPA beat PCA or Ledoit–Wolf as the risk input? | $QQ^\top + D$ vs. Ledoit–Wolf vs. PCA | out-of-sample variance of minimum-variance portfolios under the 1–5% constraints |
| J4 | Do JEPA embeddings help the trend head? | network 1 with and without embeddings | rank IC, top-50 net return |

Run J1 first; J3 and J4 only if J1 passes the go criterion of §2.5.

## References

- Assran et al. (2023). Self-supervised learning from images with a joint-embedding predictive architecture. *CVPR*. arXiv 2301.08243.
- Assran et al. (2025). V-JEPA 2: self-supervised video models enable understanding, prediction and planning. arXiv 2506.09985.
- Balestriero, LeCun (2024). Learning by reconstruction produces uninformative features for perception. *ICML*.
- Balestriero, LeCun (2025). LeJEPA: provable and scalable self-supervised learning without the heuristics. arXiv 2511.08544.
- Bardes, Ponce, LeCun (2022). VICReg: variance-invariance-covariance regularization for self-supervised learning. *ICLR*.
- Bardes et al. (2024). Revisiting feature prediction for learning visual representations from video (V-JEPA). arXiv 2404.08471.
- Ennadir, Golkar, Sarra (2025). Joint embeddings go temporal (TS-JEPA). arXiv 2509.25449.
- Feng, Liao, Ng, Liang (2026). Does joint-embedding predictive architecture pretraining help time series forecasting? arXiv 2609.31680.
- Garrido, Balestriero, Najman, LeCun (2023). RankMe: assessing the downstream performance of pretrained self-supervised representations by their rank. *ICML*.
- Grill et al. (2020). Bootstrap your own latent (BYOL). *NeurIPS*.
- He et al. (2022). Masked autoencoders are scalable vision learners. *CVPR*.
- Huang, LeCun, Balestriero (2025). LLM-JEPA: large language models meet joint embedding predictive architectures. arXiv 2509.14252 (*ICLR* 2026).
- LeCun (2022). A path towards autonomous machine intelligence. OpenReview, version 0.9.2.
- Lee, Sim (2026). CF-JEPA: mask-free forward prediction with asymmetric encoder utilization for time-series representation learning. arXiv 2606.07031.
- Littwin et al. (2024). How JEPA avoids noisy features: the implicit bias of deep linear self distillation networks. *NeurIPS*. arXiv 2407.03475.
- Luo, Yi, Zhang, Sun (2026). STOCK-JEPA: prior-anchored latent revision representation learning in equity markets. arXiv 2610.07006.
- Merchant, Guthrie, Mahns, Balestriero, Levy (2026). Towards financial world modeling. arXiv 2610.09048.
- Mur-Labadia et al. (2026). V-JEPA 2.1. arXiv 2603.14482.
- Reddy (2026). QuadGlyph-JEPA: visual market encodings, matched pretraining controls, and an empirical test of target alignment on listed equities. arXiv 2612.16795.
- Skenderi et al. (2023). Graph-level representation learning with joint-embedding predictive architectures. arXiv 2309.16014.
- Terver et al. (2026). A lightweight library for energy-based joint-embedding predictive architectures (EB-JEPA). arXiv 2602.03604.
- Tian, Chen, Ganguli (2021). Understanding self-supervised learning dynamics without contrastive pairs. *ICML*.
- Verdenius, Zerio, Wang (2024). LaT-PFN: a joint embedding predictive architecture for in-context time-series forecasting. arXiv 2405.10093.
- VL-JEPA (2025). Joint embedding predictive architecture for vision-language. arXiv 2512.10942 (*ICLR* 2026).
- Wang et al. (2026). Market-conditioned JEPA: learning from unpredictable market shocks. arXiv 2611.13572.
