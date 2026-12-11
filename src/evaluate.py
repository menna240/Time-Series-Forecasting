"""Rolling-origin evaluation, metrics, and prediction intervals.

How the test works
------------------
The last 12 months (2012) are the test period and the first 12 months (2011) are
the training period. On every day of the test period we do exactly what an operator
would do at 23:00: fit (or reuse) a model on everything observed so far, then
predict the next 24 hours. Models are refitted every `refit_every_days` days, which
keeps the run to about a minute while still letting them follow recent demand.

Nothing from the future is used. The training rows of a refit are only those whose
target hour is strictly before the origin, so every label in the training set was
already observed when the forecast was made.

Prediction intervals
--------------------
The 80% band is calibrated from realised forecast errors, per horizon:

  - Before the test, the same rolling procedure is run over a validation window
    (the last 90 days of the training period). Those errors are the starting point.
  - During the test, at every refit the band is recalculated from the errors of the
    forecasts made in the previous `calibration_days` days, which by then have known
    outcomes. This is the "rolling calibration" idea from conformal prediction: the
    band follows the level and volatility of demand instead of staying fixed at what
    it was a year earlier.

The band is multiplicative, because rental errors grow with demand: band = forecast
times the 10th and 90th percentile of the recent actual/forecast ratio. Coverage on
the test set is reported next to the nominal 80%, so the reader can see whether the
band is honest.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .features import BASELINE_COLUMNS, FEATURE_COLUMNS
from .models import make_models

MODEL_NAMES = BASELINE_COLUMNS + ["ridge", "gbm"]
LEARNED_MODELS = ["ridge", "gbm"]
DEFAULT_CALIBRATION_DAYS = 180
MIN_FORECAST_FOR_RATIO = 1.0  # rentals per hour; avoids dividing by ~0 at night
DEFAULT_INTERVAL_LEVEL = 0.80


def fit_models(train_rows: pd.DataFrame) -> dict[str, object]:
    """Fit the learned models on rows whose target hour is already observed."""
    X = train_rows[FEATURE_COLUMNS].to_numpy(dtype=float)
    y = train_rows["y"].to_numpy(dtype=float)
    models = make_models()
    for model in models.values():
        model.fit(X, y)
    return models


def ratio_quantiles(
    error_log: pd.DataFrame | None,
    origin: pd.Timestamp,
    level: float = DEFAULT_INTERVAL_LEVEL,
    calibration_days: int = DEFAULT_CALIBRATION_DAYS,
) -> dict[str, tuple[pd.Series, pd.Series]]:
    """10th and 90th percentile of the recent actual/forecast ratio, per horizon.

    `error_log` holds one row per past (origin, horizon) with a `<model>_ratio`
    column. Rows from the last `calibration_days` days are used; if there are none
    yet, everything available is used (the validation window at the start of a run).
    """
    if error_log is None or len(error_log) == 0:
        return {}

    recent = error_log[error_log["target_time"] >= origin - pd.Timedelta(days=calibration_days)]
    if len(recent) == 0:
        recent = error_log

    lower_quantile = (1 - level) / 2
    upper_quantile = 1 - lower_quantile
    quantiles = {}
    for name in LEARNED_MODELS:
        column = f"{name}_ratio"
        if column not in recent.columns:
            continue
        grouped = recent.groupby("horizon")[column].quantile([lower_quantile, upper_quantile])
        grouped = grouped.unstack()
        quantiles[name] = (grouped[lower_quantile], grouped[upper_quantile])
    return quantiles


def run_rolling_forecasts(
    table: pd.DataFrame,
    origins: list[pd.Timestamp],
    refit_every_days: int = 28,
    train_window_days: int | None = 365,
    interval_level: float = DEFAULT_INTERVAL_LEVEL,
    calibration_days: int = DEFAULT_CALIBRATION_DAYS,
    seed_errors: pd.DataFrame | None = None,
    verbose: bool = True,
) -> pd.DataFrame:
    """Forecast every origin in `origins`, one row per (origin, horizon).

    Adds the baseline columns, the two learned models, and `<model>_lo` / `<model>_hi`
    prediction intervals.
    """
    rows_by_origin = {origin: group for origin, group in table.groupby("origin_time")}
    models: dict[str, object] | None = None
    last_fit_origin: pd.Timestamp | None = None
    quantiles: dict[str, tuple[pd.Series, pd.Series]] = {}
    error_log = seed_errors.copy() if seed_errors is not None else None
    collected = []

    for step, origin in enumerate(origins, start=1):
        needs_fit = (
            models is None
            or last_fit_origin is None
            or (origin - last_fit_origin) >= pd.Timedelta(days=refit_every_days)
        )
        if needs_fit:
            observed = (table["target_time"] < origin) & table["y"].notna()
            if train_window_days is not None:
                # Train on the last `train_window_days` days of observed targets:
                # that covers one full seasonal cycle and keeps the model close to
                # the current demand level.
                observed &= table["target_time"] >= origin - pd.Timedelta(days=train_window_days)
            train_rows = table[observed]
            models = fit_models(train_rows)
            last_fit_origin = origin
            quantiles = ratio_quantiles(error_log, origin, level=interval_level, calibration_days=calibration_days)
            if verbose:
                print(f"  refit at {origin} on {len(train_rows):,} training rows")

        block = rows_by_origin[origin]
        out = block[["origin_time", "target_time", "horizon", "y"]].copy()
        for name in BASELINE_COLUMNS:
            out[name] = block[name].to_numpy(dtype=float)

        X = block[FEATURE_COLUMNS].to_numpy(dtype=float)
        for name in LEARNED_MODELS:
            out[name] = models[name].predict(X)
            if name in quantiles:
                low, high = quantiles[name]
                out[f"{name}_lo"] = (out[name] * out["horizon"].map(low)).clip(lower=0)
                out[f"{name}_hi"] = (out[name] * out["horizon"].map(high)).clip(lower=0)
            else:
                out[f"{name}_lo"] = np.nan
                out[f"{name}_hi"] = np.nan

        collected.append(out)

        # The errors of this block become calibration material for later origins.
        # Targets are only counted once the hour is observed (NaN otherwise).
        new_errors = out[["target_time", "horizon", "y"]].copy()
        for name in LEARNED_MODELS:
            new_errors[f"{name}_ratio"] = out["y"] / out[name].clip(lower=MIN_FORECAST_FOR_RATIO)
        new_errors = new_errors[new_errors["y"].notna()]
        error_log = new_errors if error_log is None else pd.concat(
            [error_log, new_errors], ignore_index=True
        )

        if verbose and step % 60 == 0:
            print(f"  {step}/{len(origins)} origins forecast")

    predictions = pd.concat(collected, ignore_index=True)
    return predictions.sort_values(["target_time"]).reset_index(drop=True)


def error_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    """MAE, RMSE, WAPE and sMAPE for one set of forecasts."""
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    # Rows without a real observation (hours missing from the source file) are skipped.
    keep = np.isfinite(actual) & np.isfinite(predicted)
    actual = actual[keep]
    predicted = predicted[keep]
    error = actual - predicted
    absolute = np.abs(error)
    denominator = np.abs(actual) + np.abs(predicted)
    safe_denominator = np.where(denominator > 0, denominator, 1.0)
    smape_terms = np.where(denominator > 0, 2 * absolute / safe_denominator, 0.0)
    return {
        "mae": float(absolute.mean()),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "wape": float(absolute.sum() / actual.sum()),
        "smape": float(smape_terms.mean()),
    }


def interval_coverage(predictions: pd.DataFrame, model: str) -> dict[str, float]:
    """Share of actual values inside the interval, plus the mean band width."""
    block = predictions.dropna(subset=[f"{model}_lo", f"{model}_hi", "y"])
    low = block[f"{model}_lo"].to_numpy(dtype=float)
    high = block[f"{model}_hi"].to_numpy(dtype=float)
    actual = block["y"].to_numpy(dtype=float)
    inside = (actual >= low) & (actual <= high)
    return {
        "coverage": float(inside.mean()),
        "mean_width": float((high - low).mean()),
        "hours_scored": int(len(block)),
    }


def coverage_by_horizon(predictions: pd.DataFrame) -> pd.DataFrame:
    """Coverage and mean width of the interval, per horizon and model."""
    rows = []
    for name in LEARNED_MODELS:
        block = predictions.dropna(subset=[f"{name}_lo", f"{name}_hi", "y"])
        for horizon, group in block.groupby("horizon"):
            low = group[f"{name}_lo"].to_numpy(dtype=float)
            high = group[f"{name}_hi"].to_numpy(dtype=float)
            actual = group["y"].to_numpy(dtype=float)
            inside = (actual >= low) & (actual <= high)
            rows.append(
                {
                    "model": name,
                    "horizon": int(horizon),
                    "coverage": float(inside.mean()),
                    "mean_width": float((high - low).mean()),
                }
            )
    return pd.DataFrame(rows)


def metrics_by_horizon(predictions: pd.DataFrame) -> pd.DataFrame:
    """MAE per horizon for every model, as a tidy table."""
    rows = []
    for horizon, block in predictions.groupby("horizon"):
        for name in MODEL_NAMES:
            rows.append(
                {
                    "horizon": int(horizon),
                    "model": name,
                    "mae": float(np.abs(block["y"] - block[name]).mean()),
                }
            )
    return pd.DataFrame(rows)


def metrics_by_month(predictions: pd.DataFrame) -> pd.DataFrame:
    """WAPE per calendar month for every model, as a tidy table."""
    rows = []
    month = predictions["target_time"].dt.to_period("M").astype(str)
    for period, block in predictions.groupby(month):
        for name in MODEL_NAMES:
            absolute = np.abs(block["y"] - block[name])
            rows.append(
                {
                    "month": period,
                    "model": name,
                    "wape": float(absolute.sum() / block["y"].sum()),
                }
            )
    return pd.DataFrame(rows)
