"""
05b_closures.py
Adds the street-closure features to the two best baseline models of 05_baselines.py and
checks whether they improve the forecast.

Models:
    1. ARMAX(9,2) + closures    : ARIMA order (9, 0, 2) + the six regressors of 05 + six closure columns
    2. ARIMAX(8,1,2) + closures : ARIMA order (8, 1, 2) + the six regressors of 05 + six closure columns

Closure columns (built by 04_build_event_features.py from permits of 30 days or less):
    closure_permits_active   distinct permits in force that day
    closure_permits_started  permits beginning that day
    closure_segments         distinct road segments closed
    closure_miles            total length closed (miles)
    closure_segments_full    road segments closed fully
    closure_miles_full       length closed fully (miles)
closure_any is left out: it equals 1 on every day of the panel, so it carries no information
(in ARMAX it would duplicate the constant).

Everything else is the same as in 05_baselines.py: the same six weather and calendar regressors,
the same chronological split, the same optimiser settings and the same one-step-ahead protocol.
No trend term is added. ARIMAX(8,1,2) is differenced once, so it already removes the shared
upward trend of closures and trips.
The closure columns are used in their original units (no standardisation).

Input : data/processed/daily_panel_features.csv
        results/baseline_metrics.csv  (written by 05_baselines.py, used only for the comparison)
Output: results/closure_metrics.csv       (same columns as results/baseline_metrics.csv)
        results/closure_coefficients.csv  (estimate and standard error of every regressor)
        (plus tables printed to the console)

Run from the repository root:  python 05b_closures.py
"""
from pathlib import Path

import pandas as pd
from statsmodels.tsa.arima.model import ARIMA

from metrics import chrono_split, evaluate_by_season, print_table

#  settings
PANEL = Path("data/processed/daily_panel_features.csv")
BASELINE_METRICS = Path("results/baseline_metrics.csv")
OUT_DIR = Path("results")
TEST_START = "2025-11-01"   # same split as 05_baselines.py

# same optimiser settings as 05_baselines.py (Powell's method with strict stopping rules)
MAX_ITER = 500   # iteration limit of the optimiser
X_TOL = 1e-10    # tolerance of each line search
F_TOL = 1e-14    # relative change of the objective at which the optimiser stops


EXOG_COLS = [
    "temperature_2m_mean",
    "precipitation_sum",
    "snowfall_sum",
    "windspeed_10m_max",
    "is_weekend",
    "is_holiday",
]

CLOSURE_COLS = [
    "closure_permits_active",
    "closure_permits_started",
    "closure_segments",
    "closure_miles",
    "closure_segments_full",
    "closure_miles_full",
]

# all twelve regressors used by both models
ALL_COLS = EXOG_COLS + CLOSURE_COLS

# load the data
df = pd.read_csv(PANEL, parse_dates=["date"]).set_index("date")
df = df.asfreq("D")   # mark the index as daily (the panel has no missing days, so no rows are added)
print(f"Panel: {df.shape[0]} days, {df.index[0].date()} to {df.index[-1].date()}")


train, test = chrono_split(df, test_start=TEST_START)

y_train = train["system_trips"].astype(float)
y_test = test["system_trips"].astype(float)
X_train = train[ALL_COLS].astype(float)
X_test = test[ALL_COLS].astype(float)

first_test_day = y_test.index[0]
last_test_day = y_test.index[-1]

print(f"Train: {len(y_train)} days, {y_train.index[0].date()} to {y_train.index[-1].date()}")
print(f"Test : {len(y_test)} days, {first_test_day.date()} to {last_test_day.date()}")

# ARMAX(9,2) + closures
print("\n=== ARMAX(9,2) + closures ===")

# fit on the training set only
model_armax92_cl = ARIMA(y_train, exog=X_train, order=(9, 0, 2))
fit_armax92_cl = model_armax92_cl.fit(method_kwargs={"method": "powell", "maxiter": MAX_ITER, "xtol": X_TOL, "ftol": F_TOL})
print("converged:", fit_armax92_cl.mle_retvals["converged"])


coef_armax92_cl = pd.DataFrame({
    "model": "ARMAX(9,2) + closures",
    "regressor": ALL_COLS,
    "coef": fit_armax92_cl.params[ALL_COLS].values,
    "std_err": fit_armax92_cl.bse[ALL_COLS].values,
})
print(coef_armax92_cl[["regressor", "coef", "std_err"]].round(4).to_string(index=False))

fit_armax92_cl_appended = fit_armax92_cl.append(y_test, exog=X_test, refit=False)
pred_armax92_cl = fit_armax92_cl_appended.predict(start=first_test_day, end=last_test_day)

# ARIMAX(8,1,2) + closures
print("\n=== ARIMAX(8,1,2) + closures ===")

model_arimax812_cl = ARIMA(y_train, exog=X_train, order=(8, 1, 2))
fit_arimax812_cl = model_arimax812_cl.fit(method_kwargs={"method": "powell", "maxiter": MAX_ITER, "xtol": X_TOL, "ftol": F_TOL})
print("converged:", fit_arimax812_cl.mle_retvals["converged"])

coef_arimax812_cl = pd.DataFrame({
    "model": "ARIMAX(8,1,2) + closures",
    "regressor": ALL_COLS,
    "coef": fit_arimax812_cl.params[ALL_COLS].values,
    "std_err": fit_arimax812_cl.bse[ALL_COLS].values,
})
print(coef_arimax812_cl[["regressor", "coef", "std_err"]].round(4).to_string(index=False))

fit_arimax812_cl_appended = fit_arimax812_cl.append(y_test, exog=X_test, refit=False)
pred_arimax812_cl = fit_arimax812_cl_appended.predict(start=first_test_day, end=last_test_day)

# evaluate on the test year
# evaluate_by_season returns one row per season plus one row for all test days ("All")
tables = [
    evaluate_by_season(y_test, pred_armax92_cl, "ARMAX(9,2) + closures"),
    evaluate_by_season(y_test, pred_arimax812_cl, "ARIMAX(8,1,2) + closures"),
]
metrics_table = pd.concat(tables, ignore_index=True)

# compare with the same models without closures
baseline_table = pd.read_csv(BASELINE_METRICS)
baseline_rows = baseline_table[baseline_table["model"].isin(["ARMAX(9,2)", "ARIMAX(8,1,2)"])]
comparison = pd.concat([baseline_rows, metrics_table], ignore_index=True)

print("\n=== Test-year metrics, all days: without and with closures (one-step-ahead) ===")
print_table(comparison[comparison["season"] == "All"])

print("\n=== Test-year metrics by season: without and with closures (one-step-ahead) ===")
print_table(comparison[comparison["season"] != "All"])

# save the tables
OUT_DIR.mkdir(exist_ok=True)

metrics_table.to_csv(OUT_DIR / "closure_metrics.csv", index=False)
print(f"\nSaved {OUT_DIR / 'closure_metrics.csv'}")

coefficients_table = pd.concat([coef_armax92_cl, coef_arimax812_cl], ignore_index=True)
coefficients_table.to_csv(OUT_DIR / "closure_coefficients.csv", index=False)
print(f"Saved {OUT_DIR / 'closure_coefficients.csv'}")
