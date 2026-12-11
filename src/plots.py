"""Figures saved into results/figures/ by run_experiment.py."""

from __future__ import annotations

import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

MODEL_LABELS = {
    "naive": "Naive (last hour)",
    "snaive_daily": "Seasonal naive (same hour yesterday)",
    "snaive_weekly": "Seasonal naive (same hour last week)",
    "ridge": "Ridge regression",
    "gbm": "Gradient boosting",
}
MODEL_COLORS = {
    "naive": "#9aa0a6",
    "snaive_daily": "#f2a93b",
    "snaive_weekly": "#8c6bb1",
    "ridge": "#2f7ed8",
    "gbm": "#1b7f5a",
}


def _save(fig: plt.Figure, path: pathlib.Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    print(f"  wrote {path.name}")


def plot_dataset_overview(df: pd.DataFrame, path: pathlib.Path) -> None:
    """Two panels: daily total demand over time, and the average hourly shape."""
    fig, axes = plt.subplots(2, 1, figsize=(11, 7))

    daily = df["cnt_actual"].resample("D").sum()
    axes[0].plot(daily.index, daily.values, color="#2f7ed8", linewidth=0.9)
    axes[0].set_title("Bikes rented per day, 2011-2012 (UCI Bike Sharing, hour.csv)")
    axes[0].set_ylabel("rentals per day")
    axes[0].grid(alpha=0.3)

    profile = df.copy()
    profile["is_weekend"] = profile["weekday"] >= 5
    for is_weekend, label, color in [(False, "Mon-Fri", "#1b7f5a"), (True, "Sat-Sun", "#d1495b")]:
        subset = profile[profile["is_weekend"] == is_weekend]
        mean_by_hour = subset.groupby("hr")["cnt_actual"].mean()
        axes[1].plot(mean_by_hour.index, mean_by_hour.values, marker="o", label=label, color=color)
    axes[1].set_title("Average rentals by hour of day")
    axes[1].set_xlabel("hour of day")
    axes[1].set_ylabel("mean rentals")
    axes[1].set_xticks(range(0, 24, 2))
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    _save(fig, path)


def plot_example_forecast(
    predictions: pd.DataFrame,
    start: pd.Timestamp,
    days: int,
    path: pathlib.Path,
) -> None:
    """Actual vs two forecasts with the 80% band, for one week of the test period."""
    end = start + pd.Timedelta(days=days)
    window = predictions[(predictions["target_time"] >= start) & (predictions["target_time"] < end)]

    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.fill_between(
        window["target_time"],
        window["gbm_lo"],
        window["gbm_hi"],
        color=MODEL_COLORS["gbm"],
        alpha=0.15,
        label="Gradient boosting 80% interval",
    )
    ax.plot(window["target_time"], window["y"], color="black", linewidth=1.6, label="Actual")
    ax.plot(
        window["target_time"],
        window["snaive_daily"],
        color=MODEL_COLORS["snaive_daily"],
        linewidth=1.1,
        label="Seasonal naive (same hour yesterday)",
    )
    ax.plot(
        window["target_time"],
        window["gbm"],
        color=MODEL_COLORS["gbm"],
        linewidth=1.3,
        label="Gradient boosting",
    )
    ax.set_title(f"24-hour-ahead forecasts, {start.date()} to {(end - pd.Timedelta(days=1)).date()}")
    ax.set_ylabel("rentals per hour")
    ax.set_xlabel("")
    ax.legend(loc="upper left", fontsize=8, ncol=2)
    ax.grid(alpha=0.3)
    _save(fig, path)


def plot_mae_by_horizon(by_horizon: pd.DataFrame, path: pathlib.Path) -> None:
    """How the error grows with the forecast horizon, per model."""
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for name in MODEL_LABELS:
        block = by_horizon[by_horizon["model"] == name]
        ax.plot(
            block["horizon"],
            block["mae"],
            marker="o",
            markersize=3,
            label=MODEL_LABELS[name],
            color=MODEL_COLORS[name],
        )
    ax.set_title("Mean absolute error by forecast horizon (2012 test period)")
    ax.set_xlabel("hours ahead of the forecast origin (23:00)")
    ax.set_ylabel("MAE (rentals per hour)")
    ax.set_xticks(range(1, 25, 2))
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    _save(fig, path)


def plot_interval_coverage(coverage: pd.DataFrame, path: pathlib.Path, level: float) -> None:
    """Coverage of the 80% interval by horizon, next to the nominal level."""
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for name in coverage["model"].unique():
        block = coverage[coverage["model"] == name]
        ax.plot(
            block["horizon"],
            block["coverage"],
            marker="o",
            markersize=3,
            label=f"{MODEL_LABELS[name]} 80% band",
            color=MODEL_COLORS[name],
        )
    ax.axhline(level, color="black", linestyle="--", linewidth=1, label=f"nominal {level:.0%}")
    ax.set_title("Share of actual values inside the 80% prediction interval, by horizon")
    ax.set_xlabel("hours ahead of the forecast origin (23:00)")
    ax.set_ylabel("coverage")
    ax.set_ylim(0.4, 1.0)
    ax.set_xticks(range(1, 25, 2))
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    _save(fig, path)


def plot_monthly_wape(by_month: pd.DataFrame, path: pathlib.Path) -> None:
    """WAPE per month, to show where the models do well and where they fail."""
    months = sorted(by_month["month"].unique())
    positions = np.arange(len(months))
    width = 0.2
    fig, ax = plt.subplots(figsize=(11, 4.5))
    for index, name in enumerate(MODEL_LABELS):
        block = by_month[by_month["model"] == name].set_index("month").reindex(months)
        ax.bar(
            positions + (index - 1.5) * width,
            block["wape"],
            width=width,
            label=MODEL_LABELS[name],
            color=MODEL_COLORS[name],
        )
    ax.set_xticks(positions)
    ax.set_xticklabels(months, rotation=45, ha="right", fontsize=8)
    ax.set_title("WAPE by month (2012 test period)")
    ax.set_ylabel("WAPE (lower is better)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, axis="y")
    _save(fig, path)
