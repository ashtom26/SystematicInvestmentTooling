"""Train LightGBM on the features panel (simple split or walk-forward) and cache the results.

Run cell by cell (# %%) in PyCharm or VS Code, or as a script from the repository root:
    uv run python -m financial_modeling_101.modeling.light_gbm.run_light_gbm
Inputs: features/ (features_engineer.run_features) and data/eur_prices/ (targets).
Results: data/model_results/light_gbm/<simple|walk_forward>/<run_id>/ ; an identical
configuration on the same data is loaded from there instead of retrained.
"""

# %% Configuration
from datetime import date

import matplotlib.pyplot as plt
import pandas as pd

from financial_modeling_101.modeling.dataset import DataConfig, load_dataset
from financial_modeling_101.modeling.evaluation import plot_rank_ic
from financial_modeling_101.modeling.experiment import run_experiment
from financial_modeling_101.modeling.light_gbm import LightGBMConfig, LightGBMModel, load_importance
from financial_modeling_101.modeling.training import TrainWindow, WalkForwardConfig

SCHEME = "walk_forward"  # "simple" or "walk_forward"
OVERWRITE = False  # True: retrain even if this exact configuration is cached

# All stocks. targets=["fwd_ret", "fwd_vol"] for both; return_transform="rank" trains on per-date ranks.
DATA = DataConfig(targets=["fwd_ret"], horizon=5, return_transform="none")
MODEL = LightGBMConfig()
SIMPLE = TrainWindow(train_start=date(2015, 1, 1), train_end=date(2022, 12, 31))  # test: 2023 -> last date
WALK_FORWARD = WalkForwardConfig(train_window=756, forward_horizon=63)  # 3-year window, quarterly refit

# %% Load the panel
data = load_dataset(DATA)
print(data.summary())

# %% Train (or load from cache) and evaluate out of sample
scheme = SIMPLE if SCHEME == "simple" else WALK_FORWARD
result = run_experiment("light_gbm", lambda: LightGBMModel(MODEL), MODEL, data, scheme, overwrite=OVERWRITE)

# %% Feature importance (total gain over all folds)
importance = pd.DataFrame(load_importance(result.directory))
print((importance / importance.sum()).sort_values(importance.columns[0], ascending=False).round(3).to_string())

# %% Rank IC over time
plot_rank_ic(result.predictions, data.target_names)
plt.tight_layout()
plt.show()
