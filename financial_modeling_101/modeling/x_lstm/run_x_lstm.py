"""Train an xLSTM on 60-day feature windows (simple split or walk-forward) and cache the results.

Run cell by cell (# %%) in PyCharm or VS Code, or as a script from the repository root:
    uv run python -m financial_modeling_101.modeling.x_lstm.run_x_lstm
Inputs: features/ (features_engineer.run_features) and data/eur_prices/ (targets).
Results: data/model_results/x_lstm/<simple|walk_forward>/<run_id>/ ; an identical
configuration on the same data is loaded from there instead of retrained.

CPU budget: about 2 s per 1,000 training windows per epoch, validation included. The defaults
(50K windows x up to 5 epochs, yearly refit) take roughly 1 hour for the walk-forward.
"""

# %% Configuration
from datetime import date

import matplotlib.pyplot as plt

from financial_modeling_101.modeling.dataset import DataConfig, load_dataset
from financial_modeling_101.modeling.evaluation import plot_rank_ic
from financial_modeling_101.modeling.experiment import run_experiment
from financial_modeling_101.modeling.sequence import SequenceTrainingConfig
from financial_modeling_101.modeling.training import TrainWindow, WalkForwardConfig
from financial_modeling_101.modeling.x_lstm import XLSTMConfig, XLSTMModel

SCHEME = "walk_forward"  # "simple" or "walk_forward"
OVERWRITE = False  # True: retrain even if this exact configuration is cached

# All stocks. targets=["fwd_ret", "fwd_vol"] for both; return_transform="rank" trains on per-date ranks.
DATA = DataConfig(targets=["fwd_ret"], horizon=5, return_transform="none")
TRAINING = SequenceTrainingConfig(lookback=60, max_epochs=5, samples_per_epoch=50_000)
MODEL = XLSTMConfig(d_model=32, num_blocks=2, slstm_at=[1], training=TRAINING)
SIMPLE = TrainWindow(train_start=date(2015, 1, 1), train_end=date(2022, 12, 31))  # test: 2023 -> last date
WALK_FORWARD = WalkForwardConfig(train_window=756, forward_horizon=252)  # 3-year window, yearly refit

# %% Load the panel
data = load_dataset(DATA)
print(data.summary())

# %% Train (or load from cache) and evaluate out of sample
scheme = SIMPLE if SCHEME == "simple" else WALK_FORWARD
result = run_experiment("x_lstm", lambda: XLSTMModel(MODEL), MODEL, data, scheme, overwrite=OVERWRITE)

# %% Rank IC over time
plot_rank_ic(result.predictions, data.target_names)
plt.tight_layout()
plt.show()
