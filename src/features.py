"""Turn the hourly series into a supervised learning table.

The forecast task is fixed once, here: at the end of every day (23:00) we predict
the 24 hours of the next day. So one "origin" is a timestamp T0 and the targets are
T0+1 ... T0+24.

Leakage rule used everywhere in this project:
    a feature may only use information that exists at time T0.
Demand at the target hour is obviously not allowed. Weather is not allowed either,
because the weather of the next 24 hours is unknown at 23:00 (the dataset only has
observed weather). What is allowed:
  - demand up to T0 (last value, same hour yesterday, same hour last week, means)
  - the same hour one day and one week *before the target*, which are both at or
    before T0 when the horizon is at most 24 hours
  - the calendar of the target hour (hour, weekday, month, holiday, working day)
  - the forecast horizon itself, as a number
"""

from __future__ import annotations

import numpy as np
import pandas as pd

HORIZON = 24
# A week of history is needed before the first origin, for the 168-hour lag.
MIN_HISTORY = 168

FEATURE_COLUMNS = [
    "horizon",
    "hr",
    "weekday",
    "mnth",
    "holiday",
    "workingday",
    "hr_sin",
    "hr_cos",
    "weekday_sin",
    "weekday_cos",
    "cnt_last",
    "cnt_24h_ago",
    "cnt_168h_ago",
    "roll24_mean",
    "roll168_mean",
    "target_yesterday",
    "target_last_week",
]

BASELINE_COLUMNS = ["naive", "snaive_daily", "snaive_weekly"]


def build_supervised_table(df: pd.DataFrame, horizon: int = HORIZON) -> pd.DataFrame:
    """Return one row per (origin, horizon) pair.

    Columns:
      origin_time, target_time, horizon, y (target demand, NaN if that hour is
      missing in the source file), the feature columns, and the three baseline
      forecasts so that every method is scored on exactly the same rows.
    """
    n = len(df)
    cnt = df["cnt"].to_numpy(dtype=float)
    cnt_actual = df["cnt_actual"].to_numpy(dtype=float)
    hr = df["hr"].to_numpy()
    weekday = df["weekday"].to_numpy()
    mnth = df["mnth"].to_numpy()
    holiday = df["holiday"].to_numpy(dtype=float)
    workingday = df["workingday"].to_numpy(dtype=float)

    roll24 = pd.Series(cnt).rolling(24, min_periods=24).mean().to_numpy()
    roll168 = pd.Series(cnt).rolling(168, min_periods=168).mean().to_numpy()

    frames = []
    for h in range(1, horizon + 1):
        origin = np.arange(MIN_HISTORY, n - h)
        target = origin + h
        block = pd.DataFrame(
            {
                "origin_time": df.index[origin],
                "target_time": df.index[target],
                "horizon": h,
                "hr": hr[target],
                "weekday": weekday[target],
                "mnth": mnth[target],
                "holiday": holiday[target],
                "workingday": workingday[target],
                "hr_sin": np.sin(2 * np.pi * hr[target] / 24),
                "hr_cos": np.cos(2 * np.pi * hr[target] / 24),
                "weekday_sin": np.sin(2 * np.pi * weekday[target] / 7),
                "weekday_cos": np.cos(2 * np.pi * weekday[target] / 7),
                # Demand history that is known at the origin.
                "cnt_last": cnt[origin],
                "cnt_24h_ago": cnt[origin - 24],
                "cnt_168h_ago": cnt[origin - 168],
                "roll24_mean": roll24[origin],
                "roll168_mean": roll168[origin],
                # Same hour one day / one week before the target.
                "target_yesterday": cnt[target - 24],
                "target_last_week": cnt[target - 168],
                "y": cnt_actual[target],
                # Baselines, filled in from the same history.
                "naive": cnt[origin],
                "snaive_daily": cnt[target - 24],
                "snaive_weekly": cnt[target - 168],
            }
        )
        frames.append(block)

    table = pd.concat(frames, ignore_index=True)
    table = table.sort_values(["origin_time", "horizon"]).reset_index(drop=True)
    return table


def daily_origins(table: pd.DataFrame) -> list[pd.Timestamp]:
    """Origins at 23:00, i.e. the end of a day, one forecast per day."""
    origins = pd.Index(table["origin_time"].unique()).sort_values()
    return [origin for origin in origins if origin.hour == 23]
