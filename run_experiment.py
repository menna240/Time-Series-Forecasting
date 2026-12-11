"""Run the whole experiment from a clean checkout.

    python run_experiment.py

Steps: download the data, build the feature table, run the rolling-origin test for
the two baselines and the two learned models, calibrate the 80% prediction
intervals from realised errors, then write results/metrics.json,
results/predictions_test.csv, results/ridge_coefficients.csv and the figures in
results/figures/. Takes about a minute on a laptop.
"""

from __future__ import annotations

import json
import pathlib
import time

import pandas as pd

from src import data, evaluate, features, plots

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"

HORIZON = 24
TEST_START = pd.Timestamp("2012-01-01 00:00")
TEST_END = pd.Timestamp("2012-12-31 23:00")
VALIDATION_DAYS = 90
REFIT_EVERY_DAYS = 28
TRAIN_WINDOW_DAYS = 365
CALIBRATION_DAYS = 180
INTERVAL_LEVEL = 0.80
EXAMPLE_WEEK_START = pd.Timestamp("2012-07-02 00:00")


def main() -> None:
    started = time.time()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    print("1. Data")
    df = data.load_hourly()
    plots.plot_dataset_overview(df, FIGURES_DIR / "01_dataset_overview.png")

    print("2. Features")
    table = features.build_supervised_table(df, horizon=HORIZON)
    origins = features.daily_origins(table)
    print(f"  {len(table):,} (origin, horizon) rows, {len(origins)} daily origins at 23:00")

    print(f"3. Validation window: {VALIDATION_DAYS} days before the test period")
    validation_start = TEST_START - pd.Timedelta(days=VALIDATION_DAYS)
    validation_origins = [
        o for o in origins if validation_start <= o < TEST_START - pd.Timedelta(hours=1)
    ]
    validation_predictions = evaluate.run_rolling_forecasts(
        table,
        validation_origins,
        refit_every_days=REFIT_EVERY_DAYS,
        train_window_days=TRAIN_WINDOW_DAYS,
        verbose=False,
    )
    validation_predictions = validation_predictions[validation_predictions["y"].notna()]
    seed_errors = validation_predictions[["target_time", "horizon", "y"]].copy()
    for name in evaluate.LEARNED_MODELS:
        forecast = validation_predictions[name].clip(lower=evaluate.MIN_FORECAST_FOR_RATIO)
        seed_errors[f"{name}_ratio"] = validation_predictions["y"] / forecast
    print(f"  {len(seed_errors):,} validation hours used to start the interval calibration")

    print("4. Test period: rolling origin, refit every "
          f"{REFIT_EVERY_DAYS} days")
    test_origins = [o for o in origins if TEST_START - pd.Timedelta(hours=1) <= o <= TEST_END]
    test_predictions = evaluate.run_rolling_forecasts(
        table,
        test_origins,
        refit_every_days=REFIT_EVERY_DAYS,
        train_window_days=TRAIN_WINDOW_DAYS,
        interval_level=INTERVAL_LEVEL,
        calibration_days=CALIBRATION_DAYS,
        seed_errors=seed_errors,
    )
    test_predictions = test_predictions[
        (test_predictions["target_time"] >= TEST_START)
        & (test_predictions["target_time"] <= TEST_END)
    ].reset_index(drop=True)
    scored = test_predictions[test_predictions["y"].notna()].reset_index(drop=True)
    skipped = len(test_predictions) - len(scored)
    print(f"  {len(scored):,} test hours scored, {skipped} skipped (hour missing in source)")

    print("5. Metrics")
    overall = {name: evaluate.error_metrics(scored["y"], scored[name]) for name in evaluate.MODEL_NAMES}
    by_horizon = evaluate.metrics_by_horizon(scored)
    by_month = evaluate.metrics_by_month(scored)
    coverage_table = evaluate.coverage_by_horizon(scored)
    interval_summary = {
        name: evaluate.interval_coverage(scored, name) for name in evaluate.LEARNED_MODELS
    }

    improvement_vs_daily = {
        name: float(100 * (1 - overall[name]["wape"] / overall["snaive_daily"]["wape"]))
        for name in evaluate.MODEL_NAMES
    }
    improvement_vs_weekly = {
        name: float(100 * (1 - overall[name]["wape"] / overall["snaive_weekly"]["wape"]))
        for name in evaluate.MODEL_NAMES
    }
    improvement_mae_vs_weekly = {
        name: float(100 * (1 - overall[name]["mae"] / overall["snaive_weekly"]["mae"]))
        for name in evaluate.MODEL_NAMES
    }
    best_model = min(evaluate.MODEL_NAMES, key=lambda name: overall[name]["wape"])

    # Ridge coefficients from a fit on the whole training period, so the linear
    # model can be read and explained in an interview.
    full_train = table[(table["target_time"] < TEST_START) & table["y"].notna()]
    ridge = evaluate.fit_models(full_train)["ridge"]
    coefficients = pd.DataFrame(
        {
            "feature": features.FEATURE_COLUMNS,
            "standardised_coefficient": ridge.named_steps["ridge"].coef_,
        }
    ).sort_values("standardised_coefficient", ascending=False)
    coefficients.to_csv(RESULTS_DIR / "ridge_coefficients.csv", index=False)

    print("6. Figures")
    plots.plot_example_forecast(
        scored, EXAMPLE_WEEK_START, 7, FIGURES_DIR / "02_example_forecast_week.png"
    )
    plots.plot_mae_by_horizon(by_horizon, FIGURES_DIR / "03_mae_by_horizon.png")
    plots.plot_interval_coverage(
        coverage_table, FIGURES_DIR / "04_interval_coverage.png", INTERVAL_LEVEL
    )
    plots.plot_monthly_wape(by_month, FIGURES_DIR / "05_monthly_wape.png")

    print("7. Saving results")
    metrics = {
        "dataset": {
            "name": "UCI Bike Sharing Dataset (hour.csv)",
            "url": "https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset",
            "target": "cnt = bikes rented in that hour",
            "first_hour": str(df.index.min()),
            "last_hour": str(df.index.max()),
            "hours_in_source": int(df["cnt_actual"].notna().sum()),
            "hours_missing_in_source": int(df["cnt_actual"].isna().sum()),
            "total_rentals": int(df["cnt_actual"].sum()),
            "mean_rentals_per_hour_2012": float(
                df.loc["2012", "cnt_actual"].mean()
            ),
        },
        "task": {
            "description": "at 23:00 every day, forecast the 24 hours of the next day",
            "horizon_hours": HORIZON,
            "refit_every_days": REFIT_EVERY_DAYS,
            "train_window_days": TRAIN_WINDOW_DAYS,
            "features": features.FEATURE_COLUMNS,
            "leakage_rule": "features use only information available at the forecast "
            "origin; weather is excluded because the weather of the next 24 hours is "
            "not known at 23:00",
        },
        "split": {
            "train_start": str(df.index.min()),
            "train_end": str(TEST_START - pd.Timedelta(hours=1)),
            "test_start": str(TEST_START),
            "test_end": str(TEST_END),
            "test_origins": int(scored["origin_time"].nunique()),
            "test_hours_scored": int(len(scored)),
            "test_hours_skipped_missing_actual": int(skipped),
            "validation_start": str(validation_start),
            "validation_end": str(TEST_START - pd.Timedelta(hours=1)),
        },
        "metrics_overall": overall,
        "wape_improvement_vs_snaive_daily_pct": improvement_vs_daily,
        "wape_improvement_vs_snaive_weekly_pct": improvement_vs_weekly,
        "mae_improvement_vs_snaive_weekly_pct": improvement_mae_vs_weekly,
        "best_model_by_wape": best_model,
        "prediction_intervals": {
            "level": INTERVAL_LEVEL,
            "method": "multiplicative band: forecast times the 10th and 90th "
            "percentile of the recent actual/forecast ratio, per horizon; "
            "recalibrated at every refit from the previous "
            f"{CALIBRATION_DAYS} days of realised errors, starting from the "
            "validation window",
            "calibration_days": CALIBRATION_DAYS,
            "seed_validation_hours": int(len(seed_errors)),
            "test_coverage": interval_summary,
            "coverage_by_horizon": coverage_table.to_dict(orient="records"),
        },
        "metrics_by_horizon": by_horizon.to_dict(orient="records"),
        "metrics_by_month": by_month.to_dict(orient="records"),
        "ridge_coefficients": coefficients.to_dict(orient="records"),
        "runtime_seconds": round(time.time() - started, 1),
    }
    (RESULTS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))
    scored.to_csv(RESULTS_DIR / "predictions_test.csv", index=False)

    print("\nResults (2012 test period, "
          f"{len(scored):,} hours, {scored['origin_time'].nunique()} daily origins)")
    print(f"{'model':<14}{'MAE':>8}{'RMSE':>8}{'WAPE':>8}{'sMAPE':>8}{'vs snaive(d)':>14}{'vs snaive(w)':>14}")
    for name in evaluate.MODEL_NAMES:
        row = overall[name]
        print(
            f"{name:<14}{row['mae']:>8.2f}{row['rmse']:>8.2f}"
            f"{row['wape']:>8.3f}{row['smape']:>8.3f}"
            f"{improvement_vs_daily[name]:>13.1f}%{improvement_vs_weekly[name]:>13.1f}%"
        )
    for name in evaluate.LEARNED_MODELS:
        print(
            f"80% interval, {name}: coverage {interval_summary[name]['coverage']:.3f}, "
            f"mean width {interval_summary[name]['mean_width']:.1f} rentals"
        )
    print(f"\nWrote {RESULTS_DIR / 'metrics.json'}")
    print(f"Done in {time.time() - started:.0f}s")


if __name__ == "__main__":
    main()
