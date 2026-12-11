"""The two learned forecasters used in the experiment.

Both are plain scikit-learn estimators, so the code stays short and easy to defend:

  ridge : linear regression with L2 penalty on standardised features. Fast, and its
          coefficients can be read as "how much each feature moves the forecast".
  gbm   : gradient boosted regression trees (scikit-learn's HistGradientBoosting).
          Learns the non-linear interaction between hour of day, day of week and
          demand level that a linear model cannot express.

One model is trained for all 24 horizons together, with the horizon number as an
input feature ("direct multi-horizon" forecasting). That keeps the code simple:
one fit per refit date instead of 24 separate fits.
"""

from __future__ import annotations

from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

RANDOM_STATE = 0


def make_ridge() -> object:
    """Standardise the features, then ridge regression with a small penalty."""
    return make_pipeline(StandardScaler(), Ridge(alpha=1.0))


def make_gbm() -> object:
    """Gradient boosting with squared error loss."""
    return HistGradientBoostingRegressor(
        loss="squared_error",
        learning_rate=0.08,
        max_iter=200,
        max_leaf_nodes=31,
        min_samples_leaf=20,
        max_bins=128,
        l2_regularization=1.0,
        random_state=RANDOM_STATE,
    )


def make_models() -> dict[str, object]:
    """Fresh, unfitted copies of the learned models, keyed by name."""
    return {"ridge": make_ridge(), "gbm": make_gbm()}
