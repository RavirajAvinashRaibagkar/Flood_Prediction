# MODEL_CARD.md — FloodSentinel AI Honest Gauge ML Forecaster
================================================================

**Version:** v4 (Audited, Leak-Free Machine Learning Stack)  
**Trained:** November 2026 / Updated December 2026  
**Status:** Active Product Model (Archived LSTM v3 and U-Net)

---

## 1. Model Overview

| Field | Value |
|---|---|
| **Model ID** | `gbm_gauge_model_v4` |
| **Task** | River gauge danger-level baseline + calibrated uncertainty & danger exceedance ranking |
| **Product Presentation** | "Danger-level baseline + calibrated uncertainty" (not as a forecast) |
| **Inputs** | 36 leak-free antecedent meteorological, temporal & catchment features |
| **Continuous Target** | Residual $y = \text{Peak Flood Level} - \text{Danger Level}$ (metres) |
| **Binary Target** | Danger exceedance $y > 0$ (Peak Level > Danger Level) |
| **Core Architecture** | Tuned XGBoost (L1 objective) + Gauge-Grouped Split-Conformal Interval ($\pm 2.516\text{ m}$) + Isotonic-Calibrated XGBoost Classifier |
| **Primary Baseline** | **Predict 0** ($y = 0$, predicting station crests at danger level; Test MAE 2.77 m, MedAE 0.75 m) |
| **Training Data** | INDOFLOODS (Zenodo 14584655) + IFI-Impacts (Zenodo 16994648) (4,451 events across 155 gauges) |
| **Validation Strategy** | 5-fold × 3-repeat GroupKFold by GaugeID (primary), temporal holdout (<=2017 vs 2018+), untouched held-out gauge test set |

---

## 2. Leak-Free Feature Specification (36 Features)

All features represent antecedent conditions strictly available **before** the flood peak. The rating-curve leak (`peak_discharge_cumec`) present in v3 has been permanently removed.

| Index | Feature Name | Description |
|---|---|---|
| 0–9 | `rainfall_t1d` – `rainfall_t10d` | Daily rainfall for 1 to 10 days preceding peak (mm) |
| 10–13 | `rainfall_sum_1d`, `3d`, `5d`, `10d` | Rolling multi-day cumulative precipitation sums (mm) |
| 14 | `rainfall_max_daily` | Maximum single-day rainfall during antecedent window (mm) |
| 15 | `days_since_last_rain` | Consecutive days with zero precipitation prior to event |
| 16 | `antecedent_precipitation_index` | Soil wetness proxy: $API_t = 0.85 API_{t-1} + P_t$ |
| 17 | `event_duration_days` | Antecedent storm duration |
| 18 | `dfsi_severity_index` | State-level historical flood severity index |
| 19–20 | `lat`, `lon` | Geographic coordinates of river gauging station |
| 21–22 | `danger_level_m`, `warning_level_m` | Official Central Water Commission (CWC) station thresholds |
| 23–27 | Catchment Attributes | `catchment_area_km2`, `catchment_relief_m`, `drainage_density`, `relief_ratio`, `annual_precipitation_mm` |
| 28–29 | Seasonality | `start_month` (1–12), `is_monsoon` (binary June–September flag) |
| 30 | `rainfall_intensity` | Peak storm intensity ratio: `rainfall_max_daily / (rainfall_sum_10d + 1)` |
| 31 | `antecedent_rain_ratio` | Wetness build-up ratio: `rainfall_sum_3d / (rainfall_sum_10d + 1)` |
| 32–33 | Area-Normalized Rain | `catchment_rain_norm_3d`, `catchment_rain_norm_10d` (rainfall per $\ln(\text{area})$) |
| 34–35 | Threshold Geometry | `danger_warning_spread` ($m$), `danger_relief_ratio` |

---

## 3. Honest Benchmark Results (Train vs Val vs Test)

Evaluated on the exact same untouched grouped test set of 24 unseen river gauges (549 events, zero gauge leakage).

| Model / Baseline | Split | MAE (m) | RMSE (m) | MedAE (m) | Exceedance MAE (m) | NSE | KGE | Test MAE 95% CI (m) |
|---|---|---:|---:|---:|---:|---:|---:|:---:|
| **Primary Baseline: Predict 0** | Train | 4.623 | 64.037 | 0.960 | 10.191 | -0.002 | -inf | — |
| *(River crests at Danger Level)* | Val | 11.916 | 34.713 | 1.350 | 25.776 | -0.098 | -inf | — |
| | **Test** | **2.772** | **29.195** | **0.750** | **7.014** | **-0.004** | **-inf** | **[1.004, 7.238]** |
| **Tuned XGBoost (L1 Objective)** | Train | 4.152 | 63.958 | 0.736 | 10.191 | 0.000 | -0.738 | — |
| | Val | 10.711 | 31.909 | 0.888 | 25.776 | 0.072 | -0.198 | — |
| | **Test** | **2.684** | **29.152** | **0.688** | **6.944** | **-0.001** | **-0.830** | **[0.994, 7.237]** |
| **LightGBM Median (Q50)** | Train | 4.140 | 63.961 | 0.589 | 10.191 | -0.000 | -0.743 | — |
| | Val | 9.272 | 27.288 | 0.801 | 25.776 | 0.321 | -0.115 | — |
| | **Test** | **2.615** | **29.168** | **0.391** | **6.933** | **-0.002** | **-0.835** | **[0.837, 7.217]** |
| **Secondary Baseline: Train Mean Excess** | Train | 6.711 | 63.964 | 3.621 | 10.191 | 0.000 | -inf | — |
| | Val | 13.471 | 33.925 | 3.821 | 25.776 | -0.049 | -inf | — |
| | **Test** | **4.978** | **29.175** | **3.311** | **7.014** | **-0.002** | **-inf** | **[3.375, 9.255]** |
| **Ridge Regression** | Train | 14.243 | 60.501 | 8.630 | 10.191 | 0.107 | 0.032 | — |
| | Val | 21.621 | 35.120 | 11.299 | 25.776 | -0.154 | -0.076 | — |
| | **Test** | **27.818** | **38.640** | **26.140** | **28.910** | **-0.751** | **-4.812** | **[21.297, 35.793]** |

*Note: 95% Confidence Intervals are computed by bootstrapping 1,000 cluster resamples of river gauges.*

---

## 4. Honest Assessment Against Baselines

### The "Predict 0" Reality:
On unseen river gauges, tuned machine learning models (XGBoost Test MAE **2.68 m**, LightGBM Q50 Test MAE **2.61 m**) do **not** demonstrate statistically significant skill beyond the simple primary baseline of predicting the station danger level (Predict 0 Test MAE **2.77 m**, MedAE **0.75 m**).
- **Paired Bootstrap Difference (Model − Predict 0)**:
  - Tuned XGBoost: **−0.068 m** [95% CI: −0.257 m to +0.171 m]
  - LightGBM Q50: **−0.129 m** [95% CI: −0.359 m to +0.184 m]
- **Conclusion**: Because zero is contained inside the 95% confidence intervals, tree-based continuous stage forecasting adds no statistically verifiable value over station danger thresholds on unseen river basins. The continuous output is therefore formally framed as a **"danger-level baseline + calibrated uncertainty"**, not as a stage forecast.
- **Demoted Claims**: The previous claim of "60% improvement over train-mean" has been demoted: the train-mean baseline (4.98 m) is heavily skewed by a handful of extreme outlier stations, making it an uninformative primary comparison.

---

## 5. Where the Model Actually Has Skill

### Danger-Exceedance Risk Classification & Ranking:
While stage prediction on unseen gauges is dominated by channel geometry, classifying and ranking whether a gauge will **exceed its danger level** ($y > 0$) possesses genuine predictive skill:
- **Test Base Rate (No-Skill Baseline)**: **0.3206 (32.06%)**
- **Calibrated XGBoost PR-AUC**: **0.6336** (+0.3130 skill above base rate)
- **ROC-AUC**: **0.7549**
- **Brier Score**: **0.1830**
- **Recall @ Precision $\ge 0.70$**: **0.3977**
- **Ranking Quality in Top 20% Alerts**:
  - **Recall**: **0.4318** (captures 43.2% of all danger exceedances in the top 20% highest risk alerts)
  - **Precision**: **0.6972** (alerting operators with nearly 70% precision)

### Conformal Prediction Intervals:
Nominal 80% quantiles produced 92% coverage with uncalibrated width (~9.8 m). Split-conformal calibration on validation folds was applied to provide calibrated intervals:
- **Shipped Production Interval (Gauge-Grouped Equal-Weight)**: **$q_{\text{conf}} = \pm 2.516\text{ m}$** (Mean Width: **5.032 m**), achieving **92.90%** [85.00%, 97.25%] event coverage and **85.73%** [74.85%, 94.32%] gauge-mean coverage.
- **Event-Pooled Reference ($q_{\text{conf}}$)**: $\pm 1.882\text{ m}$ (Mean Width: **3.765 m**)
  - **Event-Level Test Coverage**: **89.07%** [95% Gauge-Bootstrap CI: **77.80%, 94.96%**]
  - **Gauge-Mean Test Coverage**: **77.38%** [95% Gauge-Bootstrap CI: **66.34%, 87.11%**] (under-covers smaller-count gauges)
- **Why 89% vs 80% Target**: (1) Distribution shift: `train_val` (131 gauges) has heavier tails (`30.7%` of events with $|y| > 1.882\text{ m}$) than `test` (22 gauges, `12.9%`), pushing the validation threshold higher; (2) Calibration/test cluster size: with only 22 unseen test gauges, the 95% bootstrap CI `[77.80%, 94.96%]` spans 80%; (3) Gauge grouping: event-weighted pooling gives 89.07% event coverage but under-covers smaller-count gauges (77.38% gauge-mean).
- **Gauge-Grouped Re-Calibration (Equal Weight Per Gauge)**: $q_{\text{conf}} = \pm 2.516\text{ m}$ (Mean Width: **5.03 m**), achieving **92.90%** [85.00%, 97.25%] event coverage and **85.73%** [74.85%, 94.32%] gauge-mean coverage.

---

## 6. Satellite Imagery Classifier (MobileNetV2 Transfer)

### Split Hygiene & Dataset
- **Data**: Sen1Floods11 HandLabeled Sentinel-1 SAR imagery (4,085 patches across 446 chips).
- **Split Strategy**: Grouped strictly by source chip. Train (252 chips), Val (89 chips), Test (88 chips), and Bolivia Holdout (15 chips). Zero chip overlap.
- **Calibration**: Temperature scaling ($T = 0.8723$), optimal decision threshold $\tau = 0.6000$ fitted on calibrated validation probabilities.
- **Bootstrap 95% CIs**: Resampled over **chips** (clusters), not individual patches.
- **Consistency Audit**: Previous discrepancy (Test PR-AUC `0.8357` vs `0.9201`, Bolivia Acc `53.79%` vs `78.03%`) was caused by `eval_cnn_audit.py` evaluating the legacy `cnn_flood_classifier_phase3.keras` checkpoint (224×224, `T=10.0`, `th=0.05`) instead of the production `cnn_v2_best.keras` checkpoint (128×128). Note also that `flood_test_data.csv` lists 90 chips, of which 88 have extracted PNG patches (`Ghana_83483` and `USA_527077` have 0 patches). `eval_cnn_audit.py` and `cnn_audit_report.json` are now the single source of truth; `cnn_clean_benchmark.json` has been archived.

### Side-by-Side Benchmark & Chip Bootstrap CIs (`cnn_v2_best.keras`)

| Split | Chips | Patches | Accuracy [95% CI] | F1 Score [95% CI] | PR-AUC [95% CI] | ROC-AUC [95% CI] |
|---|---:|---:|:---:|:---:|:---:|:---:|
| **Train** | 252 | 2,337 | 0.8579 | 0.8223 | 0.9248 | 0.9299 |
| **Val** | 89 | 802 | 0.8603 | 0.8328 | 0.9223 | 0.9273 |
| **Test** | **88** | **814** | **0.8722** [0.8183, 0.9141] | **0.8519** [0.7765, 0.9046] | **0.9201** [0.8518, 0.9659] | **0.9108** [0.8255, 0.9642] |
| **Bolivia Holdout** | **15** | **132** | **0.7803** [0.6739, 0.8909] | **0.7680** [0.6619, 0.8733] | **0.9403** [0.8725, 0.9833] | **0.9222** [0.8428, 0.9776] |

### 11-Event Leave-One-Event-Out & Threshold Transfer:
Cross-event generalization varies across different flood geographies:
- **Accuracy Spread**: [0.7061 (Pakistan), 0.8621 (Paraguay median), 0.9688 (Mekong)]
- **PR-AUC Spread**: [0.6494 (Pakistan), 0.9337 (USA median), 0.9857 (India)]
- **F1 Spread**: [0.5698 (Pakistan), 0.7862 (Ghana median), 0.9704 (Mekong)]
- **Threshold Transfer**: A single global threshold ($\tau = 0.60$) does **not** transfer uniformly across events (per-event oracle thresholds range from `0.26` for Bolivia to `0.72` for Pakistan). Furthermore, selecting a threshold from a small per-event calibration subset (~20% of event chips) overfits and **hurts F1 on 7 of 11 events** compared to the global threshold (e.g., Paraguay F1 drops `0.801 -> 0.683`, Sri-Lanka `0.677 -> 0.629`, Bolivia `0.815 -> 0.800`), with only 3 events improving slightly (Ghana `+0.017`, India `+0.028`, Nigeria `+0.029`).
- **Weak Supervision Status**: Pretraining on weak-labelled Sen1Floods11 or MMFlood is marked as future work.

---

## 7. Composite Flood Risk Model Status

- **Status**: Demo-calibrated on synthetic profiles — not validated against real events (**Badge: Unvalidated**).
- **Why Real-Label Evaluation Is Not Feasible Here**: Building a real-label dataset of INDOFLOODS flood events plus same-gauge, same-season non-event negatives requires continuous daily rainfall and river discharge time-series on non-flood dates. The INDOFLOODS files (`floodevents_indofloods.csv`, `precipitation_variables_indofloods.csv`) are strictly **event-only** (only 10-day antecedent windows around recorded flood peaks exist), with no continuous daily non-event hydrographs or precipitation records. Until continuous daily gauge/weather series are ingested, the `"Unvalidated"` badge remains in the API and UI.
- **Removed Claims**: Circular evaluation claims (e.g., Brier score 0.0099, AUC 0.9987, and "40.7% improvement" calculated on synthetic labels) have been completely removed from this project.

---

## 8. Segmentation Model Status

Segmentation model archived pending retrain (`archive/unet/`).
- **Known issues**: EMA decay 0.9999 with ~2,000 steps left ~82% of model weights mostly at initial (ImageNet/random) values due to the EMA decay (not "frozen at random initialization"), early stopping during warmup, and only 252 labelled training chips.

---

## 9. Known Limitations

1. **Event-Only River Gauge Data**: The INDOFLOODS training dataset contains discrete historical flood peak events rather than continuous daily hydrographs.
2. **155 River Gauges**: Regional coverage is restricted to 155 monitored river stations across India.
3. **Weak Cross-Basin Generalization**: Physical stage rating curves are unique to local river cross-sections. Antecedent precipitation and catchment proxies alone cannot replace localized bathymetry and rating curves on unseen rivers.
4. **Synthetic Risk Labels**: The multi-modal composite risk model is calibrated on simulated hydrological profiles and has not been validated against real non-event river days.
5. **Small Bolivia Holdout Set**: The global geographic generalization set contains only 15 satellite chips (132 patches).
