# Predicting Visitor Demand in Pittsburgh: Forecasting Daily Bikeshare Ridership and Detecting Anomalous Days (Team 3)

Aadya Goel, Amisha Dhawan, Ziyue Qiu. One README for the whole project: midterm work, final-stage work, and clearly marked slots for the DSP models that are still being finished.

Status: last updated Dec 1, 2026. Numbers come from real runs on the full data unless marked **TBD** (waiting for the DSP re-tune) or **(not run)**.

---

## 0. Status at a glance

| Part | Status | Owner |
|---|---|---|
| Data download, cleaning, merge (01 to 03) | Done | Aadya |
| Spectral analysis, EDA, closure features (03b, 03c, 04) | Done | Aadya |
| Metrics helper (`metrics.py`) | Done | Aadya |
| Midterm report | Done (`midterm_report.tex`, `references.bib`) | Team |
| **DSP models: order selection, ARX / ARMAX / ARIMAX / SARIMAX (05a, 05)** | **Midterm version done; re-tune and SARIMAX in progress, expected Dec 2** | DSP owner (partner) |
| XGBoost forecast (06) | Done | Aadya |
| Ablation, importance, SHAP (07) | Done (DSP half to be re-run after the DSP re-tune) | Aadya |
| Anomaly detection (08) | Done (robustness variants **(not run)**) | Aadya |
| Per-station anomalies (09) | Written and tested on synthetic data only, **(not run on real data)** | Aadya |
| Events data (`downtown_events.csv`) | **Empty. Biggest data gap** | Open |
| Final report | Not started | Team |

---

## 1. Project in one paragraph

We forecast **daily system-wide POGOH bikeshare trips in Pittsburgh** and detect **anomalous days**. The forecasting side compares a same-weekday baseline, statistical (DSP-style) regression models with ARMA errors, and a tuned gradient-boosted model (XGBoost). The anomaly side flags days whose forecast residual exceeds 3 robust standard deviations (median and MAD) and checks them against weather, holidays, closures and (once filled in) events.

**Headline findings so far**
1. XGBoost and the best DSP models tie overall (MAE about 223 to 225, WMAPE about 14.2%); both cut the same-weekday error by about half.
2. They are complementary by season: XGBoost wins summer and fall, the linear models win winter and spring.
3. Recent demand matters most, then weather (about 45 to 48 trips of MAE in both families), then calendar. Closures add nothing measurable.
4. Flagged anomalies concentrate in snow and extreme cold, which is where the model under-fits.

---

## 2. Repository layout and run order

```
data/raw/            downloaded trips, weather, closures, events (large raw files are git-ignored)
data/processed/      daily_panel_features.csv  <- the modeling table
results/             metrics, predictions, anomaly tables (CSV)
figures/             eda/  spectral/  xgb/  importance/  anomalies/
```

```
pip install -r requirements.txt            # includes xgboost, holidays
python 01_download_trip_data.py            # 54 monthly files, May 2022 to Oct 2026
python 02_download_weather.py              # Open-Meteo daily
python 03_clean_and_merge.py               # clean, merge, daily panel
python 03b_spectral_analysis.py            # periodogram, ACF/PACF, ADF
python 03c_eda.py                          # figures/eda
python 04_build_event_features.py          # closure + event features (re-run after filling events CSV)
python 05a_order_selection.py              # DSP owner: ARMA orders from ACF/PACF
python 05_baselines.py                     # DSP owner: writes results/baseline_metrics.csv
python 06_xgboost.py                       # tuned XGBoost (needs baseline_metrics.csv for the all-model table)
python 07_ablation_importance.py           # needs results/xgb_best_params.json from 06
python 08_anomaly_detection.py             # needs results/xgb_predictions.csv from 06
python 08_anomaly_detection.py --backtest  # three out-of-sample years
python 09_station_anomalies.py             # optional, needs xgb_predictions.csv
```

Run every script from the repository root (relative paths). Modeling table: `data/processed/daily_panel_features.csv`. Evaluation always uses `metrics.chrono_split` (never shuffle).

---

## 3. Data and preprocessing (midterm work, done)

- **Sources:** POGOH trip data (WPRDC), Open-Meteo daily weather, DOMI Street Closures (WPRDC), Downtown Pittsburgh Partnership events calendar (no bulk download; hand-entered CSV).
- **Range:** 2022-05-02 to 2026-10-31, 1,644 days, no gaps, no missing values. WPRDC has **no April 2022 file** (earliest is May 2022), contrary to the TA note; state this in the report.
- **Cleaning:** schema harmonization across monthly files, timestamp validation, de-duplication, duration filter (1 min to 24 h). Rows: 1,876,752 to 1,876,747 (valid time) to 1,876,230 (dedup) to 1,755,478 (duration), about 6.4% removed.
- **Growth:** mean daily trips 267 (2022, partial), 544 (2023), 1,206 (2024), 1,499 (2025), 1,656 (2026, partial). Overall mean 1,068, median 931, min 3, max 3,991.
- **Weekly pattern (weak):** Thursday highest (1,132), Sunday lowest (924), about a 20% swing.
- **Weather:** snow days average 519 trips against 1,130 without snow (n = 168); wet days 967 against 1,134 dry. Correlations with trips: temperature +0.32, wind -0.21, snowfall -0.12, precipitation -0.10.
- **Calendar:** `is_weekend` -0.07, `is_holiday` -0.06, `dow` -0.04 (campus-area stations dominate, so the weekend effect is weak).
- **Stations:** the 10 busiest correlate 0.75 to 0.95 with the system total. S Bouquet & Sennott St is busiest (161,913 trips).
- **Closure features (04):** permits longer than 30 days are dropped (27,285 of 54,415 kept) because long permits stay "active" for years and just track the trend. Averages: about 158 active permits and 15 closed miles per day. Correlations with trips are 0.40 to 0.45, **very likely shared trend and construction season, not causal**.

### Spectral analysis (answers TA comment 2)
- Periodogram peaks at about 183 and 329 days (semi-annual and annual; the 329-day peak is mixed with the growth trend). Small but real 7.0-day peak (about 3.5% of the top peak).
- ADF: raw p = 0.066 (borderline); first difference, seasonal difference (lag 7) and both together all p approximately 0. So **d = 1 suffices**.
- ACF/PACF-based orders: AR 9 / ARMA (9,2) and differenced (8,1,2) (`05a_order_selection.py`).
- Figures: `figures/spectral/periodogram.png`, `acf_pacf_raw.png`, `acf_pacf_seasonal_diff_s7.png`, `acf_pacf_seasonal_plus_first_diff.png`.

### EDA figures (`figures/eda/`)
`01_overview_growth`, `02_monthly_by_year`, `03_dow_month_boxplots`, `06_weather_scatter`, `07_correlation_matrix`, `08_top_stations`.

---

## 4. Evaluation protocol (shared by every model)

- **Split:** train 2022-05-02 to 2025-10-31 (1,279 days); **test 2025-11-01 to 2026-10-31 (365 days)**, every season once.
- **One-step-ahead:** the forecast for day t uses actual trips up to day t-1 and the observed weather, calendar and closure values of day t. Parameters fitted once, never updated. Observed weather stands in for a weather forecast (state this).
- **Metrics:** MAE, RMSE, MAPE and **WMAPE** (headline percentage error). WMAPE is preferred because near-zero winter days make plain MAPE blow up (XGBoost MAPE 46% sits next to WMAPE 14.2%). Errors are also reported by season.

---

## 5. DSP models (slot for the DSP owner, expected Dec 2)

> **To be completed by the DSP owner.** Everything in this section marked TBD should be filled from the final `results/baseline_metrics.csv`. After it is pushed, Aadya re-runs `06` (all-model table and `figures/xgb/wmape_by_season.png`) and `07 --arma-order 9,0,2`.

### 5.1 To-do for the DSP owner

| # | Task | Output / note |
|---|---|---|
| 1 | Finish the hyperparameter / order re-tune | update `05_baselines.py`, `05a_order_selection.py` |
| 2 | Add a **SARIMAX** baseline (weekly seasonal period 7), promised in the proposal | new row in `baseline_metrics.csv` |
| 3 | Save the final DSP forecasts as `results/dsp_predictions.csv` (columns `date,actual,pred`) | enables `python 08_anomaly_detection.py --pred results/dsp_predictions.csv` and an ensemble test |
| 4 | Coefficient table for the exogenous regressors (temperature, precipitation, snowfall, wind, weekend, holiday; closures in a second run) | fills the placeholder in the midterm report too |
| 5 | Decide the training start (all data vs 2023 onward, since 2022 is launch ramp-up) and report both if cheap | one extra run |
| 6 | Introduction and related work (verify every reference in `references.bib`, entries marked VERIFY) | report text |

### 5.2 Midterm DSP results (to be replaced by the re-tuned numbers)

Test year, one-step-ahead. **Refresh these rows (TBD).**

| Model | MAE | RMSE | MAPE (%) | WMAPE (%) |
|---|---|---|---|---|
| Same weekday | 433.9 | 582.7 | 94.6 | 27.52 |
| ARX(1) | 239.2 | 318.3 | 40.4 | 15.17 |
| ARMAX(9,2) | 224.5 | 298.4 | 44.9 | 14.24 |
| ARIMAX(8,1,2) | 224.3 | 299.4 | 45.2 | 14.23 |
| SARIMAX (period 7) | TBD | TBD | TBD | TBD |
| Re-tuned best DSP model | TBD | TBD | TBD | TBD |

By season, WMAPE % (MAE in brackets):

| Model | Winter | Spring | Summer | Fall |
|---|---|---|---|---|
| Same weekday | 62.9 (439) | 31.8 (525) | 20.5 (334) | 18.9 (438) |
| ARX(1) | 22.4 (156) | 17.2 (283) | 13.9 (227) | 12.5 (289) |
| ARMAX(9,2) | 24.1 (168) | 16.5 (272) | 12.8 (209) | 10.7 (248) |
| ARIMAX(8,1,2) | 24.3 (169) | 16.6 (273) | 12.8 (208) | 10.6 (246) |
| SARIMAX / re-tuned | TBD | TBD | TBD | TBD |

Implementation notes: statsmodels `ARIMA` with Powell optimizer, regressors `temperature_2m_mean`, `precipitation_sum`, `snowfall_sum`, `windspeed_10m_max`, `is_weekend`, `is_holiday`; consider `log1p(system_trips)` because variance grows with level; test closure columns with trend and month terms.

---

## 6. XGBoost forecast (final-stage work, done)

`06_xgboost.py`. Same split and metrics as the DSP models.

- **Ratio target.** Trips grew from about 270 to about 1,650 a day and trees cannot predict above what they saw in training. The model predicts `trips / (mean of previous 28 days)` and the forecast is scaled back; lag and rolling features are divided by the same mean. Training loss is weighted so it equals squared error in trips.
- **Features (25):** lags 7 (trips 1, 2, 7, 14, 28 days ago, 7-day mean and SD), calendar 6, weather 6, closures 6. **Excluded on purpose:** per-station `trips_*` columns (same-day station counts add up to the target = leakage) and `year` (cannot extrapolate). Constant columns (`closure_any`, all event columns while the events file is empty) are dropped automatically.
- **Tuning:** random search, 40 configurations, validation = Nov 2024 to Oct 2025 (test year never seen), early stopping, best validation MAE 196.6; then refit on train + validation and score once on test.
- **Chosen:** max_depth 4, learning_rate 0.03, min_child_weight 20, subsample 0.6, colsample_bytree 1.0, reg_lambda 0.1, reg_alpha 0.1, gamma 0.5, 179 trees.
- **Outputs:** `results/xgb_metrics.csv`, `xgb_predictions.csv`, `xgb_best_params.json`, `xgb_search_log.csv`, `xgb_importance.csv`, `xgb_ablation.csv`, `all_models_metrics.csv` (only if `baseline_metrics.csv` exists), `figures/xgb/{forecast_vs_actual,feature_importance,wmape_by_season}.png`.

### 6.1 Results (test year)

| Model | MAE | RMSE | MAPE (%) | WMAPE (%) |
|---|---|---|---|---|
| Same weekday | 433.9 | 582.7 | 94.6 | 27.52 |
| Best DSP (midterm, TBD) | 224.3 | 299.4 | 45.2 | 14.23 |
| **XGBoost (ratio target)** | **223.2** | 304.7 | 46.1 | **14.16** |

- XGBoost cuts same-weekday error by 49% (WMAPE 27.5% to 14.2%).
- Against the best DSP models the MAE gain is about 1 trip (0.5%), inside the seed noise (3 to 4 trips). RMSE is slightly worse (304.7 against 298.4). **A tie, not a win**; report it that way.

| XGBoost by season | Winter | Spring | Summer | Fall |
|---|---|---|---|---|
| WMAPE % (MAE) | 30.4 (212) | 18.0 (297) | **11.0 (180)** | **8.8 (204)** |

- Better than DSP in summer (MAE 180 against 208) and fall (204 against 246); worse in winter (212 against 168) and spring (297 against 272). Why it loses in winter is untested; hypotheses: few winters in training, extreme cold/snow combinations trees cannot extrapolate to, unstable ratios at low volume.

---

## 7. Ablation, importance and SHAP (`07_ablation_importance.py`, done)

Outputs in `results/` (`xgb_ablation_multiseed.csv`, `xgb_permutation_importance.csv`, `xgb_shap_features.csv`, `xgb_shap_groups_by_season.csv`, `xgb_conditional_effects.csv`, `dsp_ablation.csv`) and `figures/importance/`.

**XGBoost ablation, 5 seeds** (full model MAE 221.5 ± 3.8)

| Configuration | MAE (± SD) | Change vs full |
|---|---|---|
| Drop lags | 317.3 ± 5.4 | **+95.9** |
| Drop weather | 269.3 ± 1.1 | **+47.9** |
| Drop calendar | 236.7 ± 1.3 | +15.3 |
| Drop closures | 213.5 ± 3.4 | **-8.0** |
| Only lags / calendar / weather / closures | 277.4 / 337.2 / 425.7 / 576.1 | |

- Closures do not help (removing them improved MAE by about 8 trips, roughly two seed SDs): "no evidence closures improve the forecast".
- Caveat: in ratio mode the trailing 28-day mean still scales the target, so "drop lags" removes the day-to-day lag features only.
- Permutation importance (test MAE increase): lags 348 ± 22, weather 89 ± 8, calendar 48 ± 6, closures 7 ± 3. Top single features: `lag_1` 225, `precipitation_sum` 68, `roll_mean_7` 65, `temperature_2m_mean` 28, `month` 21, `dow` 18.

**DSP ablation** (regression with ARMA(1,1) errors; **re-run after the DSP re-tune with `--arma-order 9,0,2`, TBD**)

| Configuration | MAE | WMAPE (%) | vs baseline six |
|---|---|---|---|
| Weather + calendar + closures | 228.3 | 14.48 | -1.0 |
| Weather + calendar (baseline six) | 229.3 | 14.54 | 0 |
| Drop weather | 274.7 | 17.42 | **+45.4** |
| Drop calendar flags | 234.0 | 14.84 | +4.7 |
| No regressors (ARMA only) | 285.8 | 18.13 | +56.5 |

Dropping weather costs about 45 trips in the DSP model and about 48 in XGBoost, so two model families agree on the weather effect. Closures are negligible in both.

**TreeSHAP in trips per day**

| Group | Winter | Spring | Summer | Fall | All |
|---|---|---|---|---|---|
| Lags | 289 | 328 | 231 | 348 | 299 |
| Weather | 73 | 163 | 111 | 171 | 130 |
| Calendar | 37 | 76 | 35 | 84 | 58 |
| Closures | 18 | 31 | 28 | 59 | 34 |

| Feature | Condition | Days | Mean contribution (trips) |
|---|---|---|---|
| Precipitation | rain >= 5 mm | 86 | **-268** |
| Precipitation | dry (< 0.1 mm) | 135 | +89 |
| Temperature | below 0 C / 0 to 10 C | 62 / 90 | -75 / -73 |
| Temperature | 10 to 20 C / 20 C and above | 105 / 108 | +5 / +61 |
| Snowfall | snow day / no snow | 53 / 312 | -29 / +2 |
| Weekend / Holiday | | 105 / 12 | 0.0 / -0.7 |

Notes: rain is the biggest single weather effect; the small snowfall value is because temperature, rain and seasonal terms already carry the winter signal; the weekend value is exactly 0 because the model splits on `dow` instead (do not write "weekends have no effect").

---

## 8. Anomaly detection (`08_anomaly_detection.py`, done)

Definition: residual = actual minus forecast, relative to the forecast; robust z = (r - median) / (1.4826 x MAD); flag |z| > 3. Default forecast is the XGBoost test year.

- **28 of 365 days flagged (7.7%)**: 15 surges, 13 drops, 12 episodes. A Gaussian would flag about 0.3%, so residuals are heavy-tailed. Robust centre -0.011, robust SD 0.161.
- **Threshold sensitivity:** 41 days at 2.5, **28 at 3.0**, 20 at 3.5, 14 at 4.0.

| Context | Days | Flagged | Flag rate (%) | Rate on other days (%) | p (Fisher) |
|---|---|---|---|---|---|
| Snow day | 53 | 12 | 22.6 | 5.1 | < 0.001 |
| Extreme cold (<= -5 C) | 30 | 11 | 36.7 | 5.1 | < 0.001 |
| Weekend | 105 | 9 | 8.6 | 7.3 | 0.67 |
| Heavy rain (>= 10 mm) | 42 | 4 | 9.5 | 7.4 | 0.55 |
| Closure load, top decile | 38 | 1 | 2.6 | 8.3 | 0.34 |
| Holiday | 13 | 0 | 0 | 8.0 | 0.61 |

Flags cluster in snow and extreme cold, not holidays, weekends, rain or closures. Weather is already a model input, so these are **under-fit extreme winter days**. Event days cannot be tested until the events file is filled.

**Most extreme flagged days** (actual / forecast in trips)

| Date | Actual | Forecast | z | Hint |
|---|---|---|---|---|
| 2026-01-12 (Mon) | 1,459 | 459 | **+13.6** | none of the checked factors |
| 2025-11-30 (Sun) | 729 | 268 | +10.7 | snow 0.2 cm |
| 2026-01-13 (Tue) | 1,543 | 609 | +9.6 | none |
| 2026-01-26 (Mon) | 11 | 630 | -6.0 | extreme cold -10 C |
| 2026-02-20 (Fri) | 1,648 | 850 | +5.9 | none |
| 2026-01-27 (Tue) | 13 | 294 | -5.9 | extreme cold -13 C |
| 2026-01-25 (Sun) | 41 | 464 | -5.6 | snow 20.9 cm; extreme cold |
| 2025-12-01 (Mon) | 1,701 | 984 | +4.6 | none |

Episodes: 25 Jan to 1 Feb 2026 is an **8-day drop** (11 to 64 trips a day, near-total shutdown after a 20.9 cm snowstorm and -8 to -17 C); 11 to 16 Jan 2026 is a 5-day surge; 2 to 5 Jan a 3-day surge; 30 Nov to 1 Dec 2025 a 2-day surge; 14 to 15 Dec 2025 a 2-day drop. **9 of 28 flagged days have none of the checked factors.**

### Per-station anomalies (`09_station_anomalies.py`, **(not run on real data)**)
Expected station count = system forecast x trailing 28-day station share (past only). "Local" z removes the system-wide miss using the median across stations (so one jumping station cannot bend the others). Flags need |z| > 3 and |actual - expected| >= 5 trips; stations need a trailing mean >= 5 trips a day. It answers whether a storm flags many stations at once or one station jumps alone. Outputs: `results/station_anomalies_{all,flagged,by_day,by_station}.csv`, `figures/anomalies/station_flag_counts.png`, `station_heatmap.png`. Tested on synthetic data only; expect to tune `--threshold`, `--min-mean`, `--min-abs` on the real data.

---

## 9. What is left (prioritized)

| # | Task | Owner | Blocks |
|---|---|---|---|
| 1 | Finish DSP re-tune + SARIMAX, push `baseline_metrics.csv` and `dsp_predictions.csv` (section 5.1) | DSP owner, Dec 2 | final tables |
| 2 | After 1: re-run `06` (all-model table, `wmape_by_season.png`) and `07 --arma-order 9,0,2` | Aadya | results section |
| 3 | Run `09` on real data and read the console summary | Aadya | optional section |
| 4 | Run `08` variants and compare flag counts: `--backtest`, `--scale-by season`, `--residual absolute`, `--threshold 3.5`; also `--pred results/dsp_predictions.csv` (days both families flag are the robust anomalies) | Aadya | robustness paragraph |
| 5 | Fill `data/raw/events/downtown_events.csv` (major downtown events Nov 2025 to Oct 2026, `major=1`), then re-run `04` to `08`; `08` then reports event-day enrichment automatically | Open | event analysis (proposal requirement, currently unmet) |
| 6 | Investigate unexplained flags by hand (news, university calendar, POGOH notices). Start with 2026-01-12/13 (tripling in mid-winter): check `trips_clean.parquet` for data artifacts, rider types, stations, durations | Team | case studies |
| 7 | Optional: ensemble of XGBoost and best DSP (each wins different seasons); extreme-cold feature test for the winter weakness; 7-day-ahead horizon | Aadya | extension |
| 8 | Station coordinates (`data/raw/stations.csv`) only if station-proximity features are attempted | Open | optional |
| 9 | Verify every reference in `references.bib` (VERIFY entries); fill the midterm coefficient table | DSP owner | report |
| 10 | Write the final report | Team | |

---

## 10. Final report outline

1. **Introduction and related work** (DSP owner): bikeshare demand forecasting, gradient boosting with exogenous features, robust residual-based anomaly detection, interpretable statistical baselines.
2. **Data and preprocessing** (section 3): add the 30-day closure filter and the events limitation; note the missing April 2022 file.
3. **Exploratory and spectral analysis** (section 3): 4 to 6 EDA figures, periodogram, ACF/PACF, ADF table, how these set `d = 1` and the orders.
4. **Models:** same-weekday, ARX/ARMAX/ARIMAX/SARIMAX (DSP owner), XGBoost (ratio target, features, leakage exclusions, tuning, hyperparameters).
5. **Results:** overall and by-season tables, `figures/xgb/wmape_by_season.png`, `forecast_vs_actual.png`.
6. **What drives ridership:** ablation (both families), SHAP by season, weather dependence, permutation importance, conditional-effects table.
7. **Anomaly detection and event analysis:** definition, threshold sensitivity, `flagged_timeseries.png`, `z_distribution.png`, enrichment table, 3 to 5 case studies from `case_studies.png` (25 Jan to 1 Feb 2026 shutdown, 11 to 16 Jan 2026 surge, 30 Nov to 1 Dec 2025 surge, one of 20 Feb or 19 Mar 2026, 14 to 15 Dec 2025 drop), station-level results if 09 is used, event enrichment once events are filled.
8. **Discussion:** tie overall and why; complementary by season; closures as a negative result; flags concentrated in extreme winter weather.
9. **Limitations and future work.**
10. **References, and data/code availability** (repo link).

---

## 11. Limitations to state

- **One test year.** A few trips of difference between models is not meaningful (seed noise alone is 3 to 4 trips of MAE).
- **One-step-ahead with actual lags.** `lag_1` alone is worth about 225 trips of MAE, so the model is largely "yesterday plus weather". Multi-day forecasts would be harder.
- **Observed weather replaces a forecast** in both families, flattering both.
- **Closures are confounded with trend and season** and add nothing measurable; **events are not yet available**.
- **Anomalies depend on the forecast model.** A model weakness (extreme winter) creates flags, and the one-step-ahead structure anchors forecasts to the previous day, so a rebound after a shutdown can look like a surge. Read neighbouring episodes together.
- **Heavy tails in winter:** 7.7% of days exceed 3 robust SD; relative residuals on very low counts (11 to 64 trips) are extreme. State the sensitivity table and robustness variants.
- **Single city, single system** (POGOH, Pittsburgh); effect sizes (for example -268 trips on rainy days) do not transfer.
- **Training starts in the launch ramp-up** (2022); a shorter window is not compared (DSP owner task 5).

---

## 12. Notes

- `results/` and `figures/` are tracked in git (small), so partners can write from them. Large raw data and parquet files are git-ignored (see `.gitignore`).
- Known harmless warnings: pandas datetime-format, `SettingWithCopy` and `isin` FutureWarnings in `03`; matplotlib `labels` deprecation in `03c`; a datetime-format warning and a correlation warning for event columns in `04` until the events CSV has rows; `06` prints a note about dropped constant event features until the events CSV has rows, and "baseline_metrics.csv not found" until the DSP results are committed.
