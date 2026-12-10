# Predicting Visitor Demand in Pittsburgh: Forecasting Daily Bikeshare Ridership and Detecting Anomalous Days (Team 3)

Aadya Goel, Amisha Dhawan, Ziyue Qiu. 11-755 Machine Learning for Signal Processing, final project. This README matches the final report (ICASSP/ICIP two-column version).

Status: last updated Dec 10, 2026. All numbers come from real runs on the full data.

---

## 0. Status at a glance

| Part | Status |
|---|---|
| Data download, cleaning, merge (01 to 03) | Done |
| Spectral analysis, EDA, closure features (03b, 03c, 04) | Done |
| Metrics helper (`metrics.py`) | Done |
| DSP baselines: order selection and AR / ARMA / ARX / ARMAX / ARIMAX (05a, 05) | Done (SARIMAX **not run**, reason in section 5) |
| XGBoost forecast (06) | Done |
| Ablation, importance, SHAP (07) | Done |
| Anomaly detection and robustness variants (08) | Done |
| Per-station anomalies (09) | Done |
| Events file (`downtown_events.csv`) | **Uploaded** (43 verified events). Tested in a **separate run**, see sections 2 and 9 |
| Final report | Done |

---

## 1. Project in one paragraph

We forecast **daily system-wide POGOH bikeshare trips in Pittsburgh** and detect **anomalous days**. The forecasting side compares a same-weekday baseline, regression models with ARMA errors (the DSP baselines) and a tuned gradient-boosted model (XGBoost). The anomaly side flags days whose forecast residual exceeds 3 robust standard deviations (median and MAD) and checks them against weather, holidays, closures and the CMU academic calendar; events are tested in a separate run.

**Headline findings (main run, no event features)**
1. XGBoost and the best DSP models tie overall (MAE about 223 to 225, WMAPE about 14.2%); both cut the same-weekday error by about half.
2. They are complementary by season: XGBoost wins summer and fall, the linear models win winter and spring.
3. Recent demand matters most, then weather (about 47 to 48 trips of MAE in both families), then calendar. Closures add nothing measurable.
4. 28 of 365 test days are flagged, concentrated in snow and extreme cold, where the model under-fits.
5. Event features add almost nothing to the forecast (+0.7 MAE when dropped), but flagged days are over-represented on major event days (separate run, section 9).

---

## 2. Reproducibility: which run is which

**The figures and results behind the report's main tables (Secs. 3 to 9.4) were produced with NO event features.** `04_build_event_features.py` reads `data/raw/events/downtown_events.csv`; if that file has rows, the four event columns are added and XGBoost uses 29 features instead of 25, which slightly changes every XGBoost number (MAE 220.9 instead of 223.2, 21 flagged days instead of 28). So there are two runs:

| Run | Events file | XGBoost features | Used for | Output folders |
|---|---|---|---|---|
| **Main** | header only (empty) | 25 | Report Secs. 3 to 9.4, all tables and figures | `results/`, `figures/` |
| **Events** | `downtown_events.csv` (43 rows) | 29 | Report Sec. 9.5 only | `results_events/`, `figures_events/` |

**To reproduce the main results (no events):**

```bash
# keep the full list safe, then put a header-only file in its place
mv data/raw/events/downtown_events.csv data/raw/events/downtown_events_full.csv
echo "title,start_date,end_date,category,major,lat,lon" > data/raw/events/downtown_events.csv

python 04_build_event_features.py
python 06_xgboost.py
python 07_ablation_importance.py --arma-order 9,0,2
python 08_anomaly_detection.py
python 09_station_anomalies.py
```

**To reproduce the events experiment (report Sec. 9.5):**

```bash
cp data/raw/events/downtown_events_full.csv data/raw/events/downtown_events.csv   # or the uploaded file as is
python 04_build_event_features.py     # log: "Events loaded: 43 (dropping 1 longer than 7 days)"
python 06_xgboost.py
python 07_ablation_importance.py --arma-order 9,0,2
python 08_anomaly_detection.py
python 09_station_anomalies.py
```

These runs overwrite `results/` and `figures/`, so copy the outputs elsewhere if you want to keep both. Seeds are fixed, but XGBoost results can differ by a trip or two across library versions; seed-to-seed noise is 3 to 4 trips of MAE.

---

## 3. Repository layout and run order

```
data/raw/            downloaded trips, weather, closures, events (large raw files are git-ignored)
data/raw/events/     downtown_events.csv  <- 43 verified events (see section 9)
data/processed/      daily_panel_features.csv  <- the modeling table
results/             main-run metrics, predictions, anomaly tables (CSV)
figures/             eda/  spectral/  baselines/  xgb/  importance/  anomalies/
results_events/      events-run outputs (Sec. 9.5)
figures_events/      events-run figures
```

```
pip install -r requirements.txt            # includes xgboost, holidays
python 01_download_trip_data.py            # 54 monthly files, May 2022 to Oct 2026
python 02_download_weather.py              # Open-Meteo daily
python 03_clean_and_merge.py               # clean, merge, daily panel
python 03b_spectral_analysis.py            # periodogram, ACF/PACF, ADF
python 03c_eda.py                          # figures/eda
python 04_build_event_features.py          # closure + event features (see section 2 for the events file)
python 05a_order_selection.py              # ARMA orders from ACF/PACF
python 05_baselines.py                     # writes results/baseline_metrics.csv
python 06_xgboost.py                       # tuned XGBoost
python 07_ablation_importance.py --arma-order 9,0,2   # needs results/xgb_best_params.json from 06
python 08_anomaly_detection.py             # needs results/xgb_predictions.csv from 06
python 08_anomaly_detection.py --backtest  # three out-of-sample years
python 09_station_anomalies.py             # needs xgb_predictions.csv
```

Run every script from the repository root (relative paths). Evaluation always uses `metrics.chrono_split` (never shuffle).

---

## 4. Data and preprocessing

- **Sources:** POGOH trip data (WPRDC), Open-Meteo daily weather, DOMI Street Closures (WPRDC), and a hand-compiled list of 43 downtown events (section 9; the Downtown Pittsburgh Partnership calendar has no bulk download).
- **Range:** 2022-05-02 to 2026-10-31, 1,644 days, no gaps, no missing values. WPRDC has **no April 2022 file** (earliest is May 2022), contrary to the proposal feedback; the report states this.
- **Cleaning:** schema harmonization across monthly files, timestamp validation, de-duplication, duration filter (1 min to 24 h). Rows: 1,876,752 to 1,876,747 (valid time) to 1,876,230 (dedup) to 1,755,478 (duration), about 6.4% removed.
- **Growth:** mean daily trips 267 (2022, partial), 544 (2023), 1,206 (2024), 1,499 (2025), 1,656 (2026, partial). Overall mean 1,068, median 931, min 3, max 3,991.
- **Weekly pattern (weak):** Thursday highest (1,133), Sunday lowest (924), about 20% swing.
- **Weather:** snow days average 519 trips against 1,130 without snow (168 snow days); wet days (> 1 mm) 967 against 1,134 dry. Correlations with trips: temperature +0.32, wind -0.21, snowfall -0.12, precipitation -0.10.
- **Calendar:** `is_weekend` -0.07 (campus-area stations dominate, so the weekend effect is weak).
- **Stations:** the 10 busiest correlate 0.75 to 0.95 with the system total. S Bouquet Ave & Sennott St is busiest (161,913 trips).
- **Closure features (04):** permits longer than 30 days are dropped (27,285 of 54,415 kept) because long permits stay "active" for years and just track the trend. Averages: about 158 active permits, 199 closed segments, 15 closed miles per day. Correlations with trips are 0.40 to 0.45, **likely shared trend and construction season, not causal**.

### Spectral analysis
- Periodogram peaks at about 183 and 329 days (semi-annual and annual; the 329-day peak is mixed with the growth trend). Small 7.0-day peak (about 3.5% of the top peak).
- ADF: raw p = 0.066 (borderline); first difference, seasonal difference (lag 7) and both together all p < 0.001. So **d = 1 suffices**.
- ACF/PACF orders (training set only): raw series AR(9) / ARMA(9,2); differenced (8,1,2).
- Figures: `figures/spectral/periodogram.png`, `figures/baselines/acf_pacf_train.png`.

### EDA figures (`figures/eda/`)
`01_overview_growth`, `02_monthly_by_year`, `03_dow_month_boxplots`, `06_weather_scatter`, `08_top_stations`.

---

## 5. Evaluation protocol and DSP baselines

- **Split:** train 2022-05-02 to 2025-10-31 (1,279 days); **test 2025-11-01 to 2026-10-31 (365 days)**, every season once. XGBoost tuning uses the last training year (Nov 2024 to Oct 2025) as validation; the test year is never used for tuning.
- **One-step-ahead:** the forecast for day t uses actual trips up to day t-1 and the observed weather, calendar and closure values of day t. Parameters are fitted once and never updated. Observed weather stands in for a weather forecast (all models get this advantage).
- **Metrics:** MAE, RMSE, MAPE and **WMAPE** (headline percentage error, equal to the MAD/mean ratio). MAPE is dominated by a few very low-volume winter days. Errors are also reported by season (winter Dec to Feb, spring Mar to May, summer Jun to Aug, fall Sep to Nov).
- **DSP models** (`05_baselines.py`, statsmodels, Powell optimizer): AR, ARMA, ARX, ARMAX, ARIMAX, each with the smallest orders and with the ACF/PACF orders; the six regressors are mean temperature, precipitation, snowfall, maximum wind, weekend flag and holiday flag; ARIMAX drops the constant.
- **SARIMAX was not run.** The weekly cycle is weak (7-day peak at 3.5% of the strongest peak) and the AR(9) and ARIMAX(8,1,2) orders already reach back past lag 7. The differenced ACF still shows spikes at lags 7, 14, 21, 28, so a SARIMAX model might add a little accuracy (listed as a limitation).

---

## 6. Forecasting results (main run, test year)

| Model | MAE | RMSE | MAPE (%) | WMAPE (%) |
|---|---|---|---|---|
| Same weekday | 433.9 | 582.7 | 94.6 | 27.5 |
| AR(1) | 291.2 | 390.3 | **29.8** | 18.5 |
| AR(9) | 277.8 | 366.7 | 42.1 | 17.6 |
| ARMA(1,1) | 285.8 | 379.0 | 39.3 | 18.1 |
| ARMA(9,2) | 272.4 | 360.9 | 44.3 | 17.3 |
| ARX(1) | 239.2 | 318.3 | 40.4 | 15.2 |
| ARX(9) | 228.8 | 304.5 | 46.1 | 14.5 |
| ARMAX(1,1) | 229.3 | 308.5 | 44.3 | 14.5 |
| ARMAX(9,2) | 224.5 | **298.4** | 44.9 | 14.24 |
| ARIMAX(1,1,1) | 229.5 | 305.9 | 45.0 | 14.6 |
| ARIMAX(8,1,2) | 224.3 | 299.4 | 45.2 | 14.23 |
| **XGBoost (ratio target)** | **223.2** | 304.7 | 46.1 | **14.16** |

- Regressors matter most: AR(9) to ARX(9) cuts MAE from 277.8 to 228.8 (18%); ARMA(9,2) to ARMAX(9,2) from 272.4 to 224.5 (18%). Differencing and longer lags add little once regressors are in.
- XGBoost cuts same-weekday MAE by 49%. Against ARMAX(9,2) and ARIMAX(8,1,2) its gain is about 1 trip (0.5%), inside the seed noise of 3 to 4 trips, and its RMSE is worse. **A tie, not a win; report it that way.**
- MAPE ranks AR(1) best while MAE, RMSE and WMAPE favour the regressor models, which is why WMAPE is the headline.

WMAPE % by season (MAE in brackets):

| Model | Winter | Spring | Summer | Fall |
|---|---|---|---|---|
| Same weekday | 62.9 (439) | 31.8 (525) | 20.5 (334) | 18.9 (438) |
| ARX(1) | **22.4** (156) | 17.2 (283) | 13.9 (227) | 12.5 (289) |
| ARMAX(9,2) | 24.1 (168) | **16.5** (272) | 12.8 (209) | 10.7 (248) |
| ARIMAX(8,1,2) | 24.3 (169) | 16.6 (273) | 12.8 (208) | 10.6 (246) |
| **XGBoost** | 30.4 (212) | 18.0 (297) | **11.0** (180) | **8.8** (204) |

XGBoost is better in summer (MAE 180 against 208) and fall (204 against 246) and worse in winter (212 against 168) and spring (297 against 272). Why it loses in winter was not tested; hypotheses: few winters in training, extreme cold and snow combinations trees cannot extrapolate to, unstable ratios at low volume.

**DSP coefficients, ARMAX(9,2), training set:** temperature +21.2 trips per degree C (p < 0.001), precipitation -11.8 per mm (p < 0.001), wind -4.4 per km/h (p < 0.001), weekend -83.3 (p < 0.001); snowfall -13.7 (p = 0.35) and holiday -13.8 (p = 0.60) are not significant.

### XGBoost (`06_xgboost.py`)
- **Ratio target.** Trips grew from about 270 to about 1,650 a day and trees cannot predict above what they saw in training. The model predicts `trips / (mean of previous 28 days)` and the forecast is scaled back; lag and rolling features are divided by the same mean. Sample weights proportional to the squared 28-day mean make the loss equal squared error in trips.
- **Features (25, main run):** lags 7 (trips 1, 2, 7, 14, 28 days ago, 7-day mean and SD), calendar 6, weather 6, closures 6. **Excluded on purpose:** per-station `trips_*` columns (same-day station counts add up to the target = leakage) and `year` (cannot extrapolate). Constant columns (`closure_any`, and the event columns when the events file is empty) are dropped automatically.
- **Tuning:** random search, 40 configurations, validation = Nov 2024 to Oct 2025, early stopping, best validation MAE 196.6; then refit on train + validation and score once on test. Best configuration: max_depth 4, learning_rate 0.03, min_child_weight 20, subsample 0.6, colsample_bytree 1.0, reg_lambda 0.1, reg_alpha 0.1, gamma 0.5, 179 trees.
- **Outputs:** `results/xgb_metrics.csv`, `xgb_predictions.csv`, `xgb_best_params.json`, `xgb_search_log.csv`, `xgb_importance.csv`, `xgb_ablation.csv`, `all_models_metrics.csv`; figures `figures/xgb/{forecast_vs_actual,feature_importance,wmape_by_season}.png`.

---

## 7. What drives ridership (`07_ablation_importance.py`, main run)

Outputs in `results/` (`xgb_ablation_multiseed.csv`, `xgb_permutation_importance.csv`, `xgb_shap_features.csv`, `xgb_shap_groups_by_season.csv`, `xgb_conditional_effects.csv`, `dsp_ablation.csv`) and `figures/importance/`.

**XGBoost ablation, 5 seeds** (full model MAE 221.5 +- 3.8)

| Configuration | MAE (+- SD) | Change vs full |
|---|---|---|
| Drop lags | 317.3 +- 5.4 | **+95.9** |
| Drop weather | 269.3 +- 1.1 | **+47.9** |
| Drop calendar | 236.7 +- 1.3 | +15.3 |
| Drop closures | 213.5 +- 3.4 | **-8.0** |
| Only lags / calendar / weather / closures | 277.4 / 337.2 / 425.7 / 576.1 | |

- Closures do not help (removing them lowered MAE by about 8 trips, roughly two seed SDs): "no evidence closures improve the forecast".
- In ratio mode the trailing 28-day mean still scales the target, so "drop lags" removes the day-to-day lag features only.
- Permutation importance (test MAE increase): lags 348 +- 22, weather 89 +- 8, calendar 48 +- 6, closures 7 +- 3. Top single features: `lag_1` 225, `precipitation_sum` 68, `roll_mean_7` 65, `temperature_2m_mean` 28, `month` 21, `dow` 18.

**DSP ablation** (regression with ARMA(9,2) errors, `--arma-order 9,0,2`)

| Configuration | MAE | WMAPE (%) | vs base |
|---|---|---|---|
| Weather + calendar (base) | 224.5 | 14.24 | n/a |
| + closures | 224.6 | 14.25 | +0.1 |
| Drop weather | 271.4 | 17.22 | **+46.9** |
| Drop calendar flags | 225.8 | 14.32 | +1.3 |
| No regressors (ARMA only) | 272.4 | 17.28 | +47.9 |

Dropping weather costs about 47 trips in the DSP model and about 48 in XGBoost, so the two families agree on the weather effect. Closures are negligible in both.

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

Notes: rain is the biggest single weather effect; the small snowfall value is because temperature, rain and the seasonal terms already carry the winter signal; the weekend contribution is exactly 0 because the model splits on `dow` instead (do not write "weekends have no effect").

---

## 8. Anomaly detection (`08_anomaly_detection.py` and `09_station_anomalies.py`, main run)

Definition: relative residual r = (actual - forecast) / max(forecast, 1); robust z = (r - median) / (1.4826 x MAD); flag |z| > 3. The forecast used is the XGBoost test-year forecast.

- **28 of 365 days flagged (7.7%)**: 15 surges, 13 drops, 12 episodes. A Gaussian would flag about 0.3%, so residuals are heavy-tailed. Robust centre -0.011, robust SD 0.161.
- **Threshold sensitivity:** 41 days at 2.5, **28 at 3.0**, 20 at 3.5, 14 at 4.0.

| Context | Days | Flagged | Flag rate (%) | Other days (%) | p (Fisher) |
|---|---|---|---|---|---|
| Snow day | 53 | 12 | 22.6 | 5.1 | < 0.001 |
| Extreme cold (<= -5 C) | 30 | 11 | 36.7 | 5.1 | < 0.001 |
| Weekend | 105 | 9 | 8.6 | 7.3 | 0.67 |
| Heavy rain (>= 10 mm) | 42 | 4 | 9.5 | 7.4 | 0.55 |
| Closure load, top decile | 38 | 1 | 2.6 | 8.3 | 0.34 |
| Holiday | 13 | 0 | 0 | 8.0 | 0.61 |

Flags cluster in snow and extreme cold, not holidays, weekends, rain or closures. Weather is already a model input, so these are **under-fit extreme winter days**. Events are tested separately (section 9).

**Most extreme flagged days** (actual / forecast in trips)

| Date | Actual | Forecast | z | Context |
|---|---|---|---|---|
| 2026-01-12 (Mon) | 1,459 | 459 | **+13.6** | none of the checked weather/holiday/closure factors |
| 2025-11-30 (Sun) | 729 | 268 | +10.7 | snow 0.2 cm |
| 2026-01-13 (Tue) | 1,543 | 609 | +9.6 | none |
| 2026-01-26 (Mon) | 11 | 630 | -6.0 | extreme cold -10 C |
| 2026-02-20 (Fri) | 1,648 | 850 | +5.9 | none |
| 2026-01-27 (Tue) | 13 | 294 | -5.9 | extreme cold -13 C |
| 2026-01-25 (Sun) | 41 | 464 | -5.6 | snow 20.9 cm; extreme cold |
| 2025-12-01 (Mon) | 1,701 | 984 | +4.6 | none |

**Case studies**
- **25 Jan to 1 Feb 2026, 8-day drop:** 11 to 98 trips a day after a 20.9 cm snowstorm and -8 to -17 C; a near-total shutdown the linear weather terms cannot forecast.
- **11 to 16 Jan 2026, surge:** 1,459 and 1,543 trips on 12 and 13 Jan, about three times the forecast. Candidate explanations: the first day of spring classes at CMU (Mon 12 Jan; the forecast is anchored to the low winter-break counts) and the **Steelers Wild Card home playoff game against the Texans on 12 Jan** (found while building the events list). We cannot separate them with daily counts; neither is confirmed. 9 to 10 of 10 stations deviate on both days, which looks like a system-wide demand change, not a data artifact.
- **30 Nov to 1 Dec 2025:** follows Thanksgiving week (221 to 596 trips a day); a Steelers home game (vs Bills) also fell on 30 Nov.
- **14 to 15 Dec 2025:** 2-day drop at -10 to -11 C; a Steelers home game on 15 Dec did not offset the cold.
- **19 March 2026 (2,048 trips against 1,257) and 19 to 20 Feb 2026:** no explanation found. 19 March, 12 and 13 January are the only days flagged by every detector variant.
- **9 of 28 flagged days have none of the checked factors.**

**Per-station check (`09`)**: expected station count = system forecast x trailing 28-day station share (past only); local z subtracts the median deviation across stations that day; flags need |z| > 3 and |actual - expected| >= 5 trips; stations need a trailing mean >= 5 trips a day. On the 15 days when 5 or more of the 10 stations deviate, the system itself is flagged (citywide events: 25 to 28 Jan, 14 to 15 Dec, 12 and 13 Jan). On days when the system is not flagged, on average only 2.4% of stations deviate. Local flags: 153 station-days on 94 days, mostly drops; S Bouquet Ave & Sennott St has 37 (35 drops, several with zero trips), which suggests outages or removals, not demand (service notices not checked). Outputs: `results/station_anomalies_{all,flagged,by_day,by_station}.csv`, `figures/anomalies/station_flag_counts.png`, `station_heatmap.png`.

**Robustness**: season-scaled statistics flag 14 days, absolute residuals 15, threshold 3.5 gives 20 (baseline 28). Season scaling removes most winter flags (23 of 28 baseline flags are in winter, 2 of 14 after scaling), so part of the winter concentration comes from larger relative residuals at low counts. Only 12 and 13 Jan and 19 March 2026 are flagged by all variants. The three-year backtest (`--backtest`, 1,096 days) flags 55 days (5.0%), 32 in winter. The detector was not run on the DSP forecasts.

---

## 9. Events (`data/raw/events/downtown_events.csv`, separate run)

**What the file contains:** 43 rows, format `title,start_date,end_date,category,major,lat,lon`.
- Steelers home games at Acrisure Stadium, 2022 to 2025 seasons and Sep to Oct 2026 (the Dublin and Paris games are excluded), plus the Week 18 game vs Ravens (4 Jan 2026) and the Wild Card game vs Texans (12 Jan 2026). These cover the training years so the model can learn from them.
- Test-year events: Light Up Night (22 Nov 2025), Nike Steel City Freeze volleyball (31 Jan to 1 Feb 2026), Atlantic 10 men's basketball tournament (11 to 15 Mar 2026, `major=0`), NFL Draft (23 to 25 Apr 2026), Pittsburgh Marathon weekend (1 to 3 May 2026), Three Rivers Arts Festival (5 to 14 Jun 2026), Anthrocon (2 to 5 Jul 2026), Picklesburgh (16 to 19 Jul 2026).
- Dates come from official team schedules, venue and city press releases. Lat/lon are approximate venue coordinates. `major=1` for 42 of 43 rows.
- **Known gaps:** the Steelers Week 18 home games of Jan 2023 (Browns) and Jan 2025 (Bengals) are missing because their dates were not confirmed; Pirates and Penguins games are not included (about 120 a year); `04` drops events longer than 7 days, so the 10-day Arts Festival is not used (log: "dropping 1 longer than 7 days"). Splitting it into 5 to 7 Jun and 11 to 14 Jun would include it but changes the numbers below.
- Event features built by `04`: `event_count`, `major_event_count` and two indicator columns; about 3% of days have an event.

**Results of the events run (29 features), test year**

| Quantity | Value |
|---|---|
| XGBoost MAE / RMSE / WMAPE | 220.9 / 292.9 / 14.01% |
| Drop events, 5 seeds | full 219.4 +- 1.7, drop events 220.1 +- 1.6 (**+0.7**, within seed noise) |
| Single-run drop of events | +0.73 MAE |
| Permutation importance of events | -0.13 +- 0.19 trips |
| Share of total gain | 1.9% (SHAP mean abs 1.1 trips a day) |
| Flagged days (threshold 3) | 21 (11 surges, 10 drops), 9 episodes |
| Flag rate, major event days | 5 of 26 (19.2%) against 4.7% on other days, **Fisher p = 0.011** |
| Flag rate, any event day | 5 of 31 (16.1%) against 4.8%, p = 0.024 |

Reading: **events add almost nothing to one-step-ahead forecasts** (only about 3% of days, and yesterday's demand already carries the recent signal), but flagged days are over-represented on event days. The flagged event days include 30 Nov 2025 (Steelers vs Bills) and 12 Jan 2026 (Wild Card game); 15 Dec 2025 (Steelers home game) was flagged as a drop caused by extreme cold; the NFL Draft days (23 to 25 Apr 2026) were **not** flagged despite a large positive residual. 19 March and 20 Feb 2026 remain unexplained. With few flagged days the tests have little power, so use them to guide the case studies, not as proof. In the events run `09` finds 155 local station flags.

The main-run report tables are unchanged by this experiment; the report presents it in its own subsection (Sec. 9.5) and labels the numbers as coming from the separate run.

---

## 10. Limitations to state

- **One test year.** A few trips of difference between models is not meaningful (seed noise alone is 3 to 4 trips of MAE).
- **One-step-ahead with actual lags.** `lag_1` alone is worth about 225 trips of MAE, so the models are largely "yesterday plus weather". Multi-day forecasts would be harder.
- **Observed weather replaces a forecast** in both families, flattering both.
- **Closures are confounded with trend and season** and add nothing measurable. **The event list is incomplete** (major downtown events only; no Pirates or Penguins games, university calendars or smaller events), so some flagged days remain unexplained.
- **Anomalies depend on the forecast model.** A model weakness (extreme winter) creates flags, and one-step-ahead forecasts are anchored to the previous day, so a rebound after a shutdown can look like a surge. Relative residuals on very low counts (11 to 98 trips) are extreme.
- **Single city and system** (POGOH, Pittsburgh); effect sizes (for example -268 trips on rainy days) do not transfer.
- **Training starts in the launch ramp-up** (2022); a shorter window is not compared.
- **No seasonal ARIMA term** (SARIMAX not run).

---

## 11. Possible future work

Ensemble of XGBoost and the best DSP model (each wins different seasons); extreme-cold and academic-calendar-break features for the winter weakness; multi-day forecast horizon; a more complete event calendar; running the detector on the DSP forecasts to find the flags that survive a change of model; checking 12 Jan against rider-type and trip-duration records.

---

## 12. Notes

- `results/` and `figures/` are tracked in git (small), so partners can write from them. Large raw data and parquet files are git-ignored (see `.gitignore`).
- Known harmless warnings: pandas datetime-format, `SettingWithCopy` and `isin` FutureWarnings in `03`; matplotlib `labels` deprecation in `03c`; a datetime-format warning in `04`; `04` notes that no station coordinates were found and skips station-proximity features (put POGOH station locations in `data/raw/stations.csv` if you want them).
- Report: `main.tex` (two-column ICASSP/ICIP version), `references.bib`.
