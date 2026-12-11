"""Download and load the UCI Bike Sharing hourly dataset.

Dataset: "Bike Sharing Dataset" (UCI Machine Learning Repository, dataset 275).
It is public and needs no account or API key:
    https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset

The file `hour.csv` holds one row per hour of 2011-01-01 00:00 to 2012-12-31 23:00.
Each row says how many bikes were rented that hour (`cnt`), split into casual and
registered users, plus the weather and calendar information of that hour.

A few hours are missing from the file (165 of the 17,544 hours in the two years).
`load_hourly` puts the data back on a complete hourly index so that lag features
always point at a real timestamp. Missing hours are:
  - `cnt_actual`: NaN, so they never count as a real observation in the evaluation.
  - `cnt`: filled by linear interpolation, used only to build lag features.
"""

from __future__ import annotations

import io
import pathlib
import urllib.request
import zipfile

import pandas as pd

DATA_URL = "https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip"
PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
CSV_PATH = RAW_DIR / "hour.csv"

EXPECTED_ROWS = 17379
DAY_LEVEL_COLUMNS = ["season", "yr", "holiday", "workingday"]


def download_dataset(force: bool = False) -> pathlib.Path:
    """Download and unzip hour.csv into data/raw/ if it is not there yet."""
    if CSV_PATH.exists() and not force:
        return CSV_PATH

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {DATA_URL}")
    with urllib.request.urlopen(DATA_URL, timeout=180) as response:
        payload = response.read()
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        with archive.open("hour.csv") as handle:
            contents = handle.read()
    CSV_PATH.write_bytes(contents)
    print(f"Saved {CSV_PATH} ({len(contents) / 1024:.0f} KB)")
    return CSV_PATH


def load_hourly(force_download: bool = False) -> pd.DataFrame:
    """Load the hourly series on a complete hourly index.

    Returns a DataFrame indexed by timestamp with these columns:
      cnt_actual  : bikes rented that hour, NaN when the source file has no row
      cnt         : bikes rented that hour with the missing hours interpolated
      hr          : hour of day, 0-23
      weekday     : day of week, 0 = Monday
      mnth        : month, 1-12
      season, yr, holiday, workingday : day-level fields from the source file
    """
    path = download_dataset(force=force_download)
    raw = pd.read_csv(path)
    if len(raw) != EXPECTED_ROWS:
        raise ValueError(
            f"Expected {EXPECTED_ROWS} rows in hour.csv, found {len(raw)}. "
            "The download may be incomplete; delete data/raw/hour.csv and rerun."
        )

    raw["timestamp"] = pd.to_datetime(raw["dteday"]) + pd.to_timedelta(raw["hr"], unit="h")
    raw = raw.set_index("timestamp").sort_index()

    # Day-level fields: build one row per calendar day so a missing hour cannot
    # push yesterday's flag onto today.
    day_table = raw[DAY_LEVEL_COLUMNS].groupby(raw.index.normalize()).first()

    full_index = pd.date_range(raw.index.min(), raw.index.max(), freq="h")
    df = pd.DataFrame(index=full_index)
    df.index.name = "timestamp"
    df["cnt_actual"] = raw["cnt"].reindex(full_index)

    # Calendar features are rebuilt from the timestamp, so they are always right.
    df["hr"] = df.index.hour
    df["weekday"] = df.index.dayofweek
    df["mnth"] = df.index.month

    for column in DAY_LEVEL_COLUMNS:
        df[column] = day_table[column].reindex(df.index.normalize()).to_numpy()

    missing_hours = int(df["cnt_actual"].isna().sum())
    df["cnt"] = df["cnt_actual"].interpolate(method="time", limit_direction="both")
    print(
        f"Loaded {len(df)} hourly rows ({df.index.min()} to {df.index.max()}), "
        f"{missing_hours} hours missing in the source file"
    )
    return df
