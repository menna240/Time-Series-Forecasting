# Forecasting hourly bike demand 24 hours ahead

## The problem

A bike-sharing operator has to move bikes between stations every night. To plan that
move, it needs to know how many bikes will be rented in each hour of the next day.
This project builds that forecast: once a day at 23:00, predict the 24 hourly rental
counts of the following day, from public historical data only.

The data is the [UCI Bike Sharing Dataset](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset)
(`hour.csv`): 17,379 hourly records from 2011-01-01 00:00 to 2012-12-31 23:00, with
3,292,679 rentals in total. Nothing needs an account or an API key; `src/data.py`
downloads the file on the first run.

The honest question this project answers is: **how much better than a simple
seasonal baseline can a learned model do, and how wide does the error band have to be
to be trustworthy?** A forecast without a baseline and without an uncertainty band is
not usable by whoever plans the bike move.

## Approach

**Forecast task.** One forecast per day, issued at 23:00, covering the next 24 hours.
That is the shape an operator needs, and it also forces the model to work with
information that really exists at 23:00.

**Split.** 2011 is the training period, 2012 is the test period. The test runs as a
rolling origin: on every day of 2012 the model is used exactly as it would be in
production. Models are refitted every 28 days on the trailing 365 days of observed
data. Everything is scored on the same 8,734 test hours (50 hours are dropped because
the source file has no record for them, and those hours are also never used as a
training label).

**No leakage.** A feature may only use information that exists at the forecast origin.
Concretely:

- allowed: demand up to 23:00 (last hour, the same hour yesterday, the same hour last
  week, 24-hour and 168-hour means), the same hour one day and one week before the
  *target* (both are at or before the origin when the horizon is 24 hours or less),
  and the calendar of the target hour;
- not allowed: demand at the target hour, and weather. The dataset only has *observed*
  weather, and the weather of the next 24 hours is unknown at 23:00, so using it would
  quietly give the model information a real forecaster does not have.

**Features (17).** `horizon`, hour, weekday, month, holiday, working day, sin/cos of
hour and weekday (so the linear model can use the daily and weekly cycle), the demand
history listed above, and the same hour one day / one week before the target.

**Models.**

| model | what it is |
| --- | --- |
| Naive | repeat the last observed hour for all 24 hours |
| Seasonal naive, daily | the same hour yesterday |
| Seasonal naive, weekly | the same hour on the same weekday last week |
| Ridge | linear regression on standardised features |
| Gradient boosting | scikit-learn `HistGradientBoostingRegressor` |

Both learned models are trained once for all 24 horizons, with the horizon number as
an input feature ("direct multi-horizon" forecasting), so there is one fit per refit
date instead of 24.

**Metrics.** MAE and RMSE in rentals per hour, plus WAPE (sum of absolute errors over
sum of actuals) and sMAPE. WAPE is the main number because it is scale-free and does
not explode on the low-demand night hours where MAPE does. sMAPE is reported because
it is common in forecasting papers, and it is less forgiving of small forecasts.

**Prediction intervals.** The 80% band is multiplicative, because rental errors grow
with demand: the band is the forecast times the 10th and 90th percentile of the recent
actual/forecast ratio, per horizon. It is calibrated on realised errors only: the last
90 days of the training period first, then at every refit from the previous 180 days
of errors that already have known outcomes. This is the rolling-calibration idea from
conformal prediction, and it is why the band widens as demand grows through 2012.

## Results (2012 test period, 8,734 hours, 366 daily forecasts)

| model | MAE | RMSE | WAPE | sMAPE | vs seasonal naive (daily) | vs seasonal naive (weekly) |
| --- | --- | --- | --- | --- | --- | --- |
| Naive (last hour) | 176.29 | 241.49 | 0.751 | 1.003 | -129.9% | -189.1% |
| Seasonal naive, same hour yesterday | 76.67 | 128.37 | 0.327 | 0.441 | 0.0% | -25.7% |
| Seasonal naive, same hour last week | 60.97 | 104.78 | 0.260 | 0.354 | +20.5% | 0.0% |
| Ridge regression | 57.08 | 91.91 | 0.243 | 0.377 | +25.6% | +6.4% |
| Gradient boosting | **53.85** | **87.73** | **0.229** | **0.327** | **+29.8%** | **+11.7%** |

A positive number in the last two columns means the model beats that baseline.
Read them carefully: the *weekly* seasonal naive is the strong
baseline, not the daily one. Against it, gradient boosting is 11.7% better on MAE and
12.0% better on WAPE, and ridge is only 6.4% better. That is the honest size of the
gain from learning on this dataset, and it is the number to quote.

**Uncertainty.** Nominal level 80%.

| model | test coverage | mean band width |
| --- | --- | --- |
| Ridge regression | 79.4% | 208 rentals/hour |
| Gradient boosting | 81.2% | 212 rentals/hour |

Coverage per horizon stays between 76% and 86% for gradient boosting (73% to 83% for
ridge), so the band is not hiding a bad horizon inside a good average.

**Where the errors are.** MAE peaks at horizon 18 (17:00, the evening rush, MAE 126)
and horizon 9 (08:00, the morning rush, MAE 92), and is tiny at horizons 4 to 6
(03:00 to 05:00, MAE 4 to 7). Monthly WAPE for gradient boosting runs from 0.151 in
August to 0.302 in January. In August the weekly seasonal naive is as good as the
model (0.146), which is the month with the most stable week-to-week demand.

**What the linear model learned.** In the ridge fit, the largest standardised
coefficient is the same hour last week (77.3), then the same hour yesterday (37.5),
then the last observed hour (18.2). In other words, most of the signal is weekly and
daily seasonality, and the learned models earn their gain by correcting those
baselines with the calendar and the recent demand level.

## Figures

| file | what it shows |
| --- | --- |
| `results/figures/01_dataset_overview.png` | daily rentals over the two years; the average hourly shape (two commute peaks on weekdays, one midday peak at weekends) |
| `results/figures/02_example_forecast_week.png` | one test week: actual, weekly seasonal naive, gradient boosting and its 80% band |
| `results/figures/03_mae_by_horizon.png` | error by hour ahead for all five methods |
| `results/figures/04_interval_coverage.png` | coverage of the 80% band by horizon |
| `results/figures/05_monthly_wape.png` | WAPE per month for all five methods |

## What I would do next

1. **Add weather forecasts.** Observed weather was excluded on purpose. Feeding in a
   real forecast feed (temperature, rain) is the most likely source of a large gain,
   especially for the winter and rainy days where WAPE is 0.30.
2. **Forecast casual and registered users separately** and add them up. They have
   different patterns (registered users commute, casual users ride at weekends), so
   two models may beat one.
3. **Per-station forecasts.** Rebalancing decisions happen per station, and this
   dataset only has system-wide totals. The same code applies to a per-station series.
4. **Quantile regression instead of residual quantiles**, and a check of coverage on
   the worst days rather than on average.
5. **Try a stronger booster** (LightGBM) and a proper holiday calendar, then re-check
   whether the gap to the weekly seasonal naive is still only about 12%.

## Limits

- The dataset covers 2011-2012 only, so the test year is one season cycle. Rentals grew
  about 65% from 2011 to 2012 (1.24M to 2.05M), which is a distribution shift the model
  only absorbs through its lag features and the 28-day refit.
- Weather is excluded by design, so this is not a weather-aware demand model, and the
  reported errors are for a forecast that only knows the past.
- System-wide totals, not per-station availability; no bike stock, no station capacity.
- 165 hours are missing from the source file. They are interpolated for feature
  building and excluded from scoring, which slightly flatters nothing but is worth
  knowing.
- Refitting every 28 days is a compute choice. A daily refit would fit more often and
  is unlikely to change the ranking.
- The ridge coefficients are associations between features and demand, not causal
  effects.
- The 80% band is calibrated on average and per horizon; it is not a guarantee for a
  single day, and it is narrower on quiet nights in absolute terms.

## Repository layout

```
run_experiment.py          one entry point: data, features, test, metrics, figures
src/data.py                download and load the hourly series on a full hourly index
src/features.py            the (origin, horizon) table, the leakage rules, the baselines
src/models.py              ridge and gradient boosting, as plain scikit-learn estimators
src/evaluate.py            rolling-origin test, metrics, rolling interval calibration
src/plots.py               the five figures
notebooks/forecast_walkthrough.ipynb   executed walkthrough of data, features, results
results/metrics.json       every number in this README, plus per-horizon and per-month tables
results/predictions_test.csv   the 8,734 scored forecasts, for re-checking the metrics
results/ridge_coefficients.csv standardised ridge coefficients
results/figures/           the five figures
```

## How to run

```bash
pip install -r requirements.txt
python run_experiment.py
```

It downloads the data on the first run (about 280 KB), then takes roughly a minute on a
laptop. Everything in `results/` is regenerated. No GPU, no API key, no account.

Tested with Python 3.10, pandas 2.3, numpy 2.2, scikit-learn 1.7, matplotlib 3.10.

## Data citation

Fanaee-T, H. and Gama, J. (2014). Event labeling combining ensemble detectors and
background knowledge. *Progress in Artificial Intelligence*, 2(2-4), 113-127. Dataset:
UCI Machine Learning Repository, "Bike Sharing Dataset", https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset
