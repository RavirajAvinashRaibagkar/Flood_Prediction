# Ablation & Baseline Benchmark Table — FloodSentinel AI (v4 Audited ML)

Evaluated on **4,451 INDOFLOODS + IFI-Impacts flood events across 155 gauges** with strict leak-free features (no `peak_discharge_cumec` rating curve leakage, 36 antecedent features).
Target is residual $y = \text{Peak Flood Level} - \text{Danger Level}$ in metres.
Unseen test split comprises 24 held-out river gauges (549 events, zero gauge overlap with training or validation).

---

## 1. Residual Prediction Benchmarks (Train vs Val vs Test)

| Model / Baseline | Split | MAE (m) | RMSE (m) | MedAE (m) | P90AE (m) | Exceedance MAE (m) | NSE | KGE | Test MAE 95% CI (m) |
|---|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| **Primary Baseline: Predict 0** | Train | 4.623 | 64.037 | 0.960 | 2.772 | 10.191 | -0.002 | -inf | — |
| *(River crests at Danger Level)* | Val | 11.916 | 34.713 | 1.350 | 11.460 | 25.776 | -0.098 | -inf | — |
| | **Test** | **2.772** | **29.195** | **0.750** | **1.980** | **7.014** | **-0.004** | **-inf** | **[1.004, 7.238]** |
| **Tuned XGBoost (L1 Objective)** | Train | 4.152 | 63.958 | 0.736 | 2.378 | 10.191 | 0.000 | -0.738 | — |
| | Val | 10.711 | 31.909 | 0.888 | 11.450 | 25.776 | 0.072 | -0.198 | — |
| | **Test** | **2.684** | **29.152** | **0.688** | **2.115** | **6.944** | **-0.001** | **-0.830** | **[0.994, 7.237]** |
| **LightGBM Median (Q50)** | Train | 4.140 | 63.961 | 0.589 | 2.158 | 10.191 | -0.000 | -0.743 | — |
| | Val | 9.272 | 27.288 | 0.801 | 11.460 | 25.776 | 0.321 | -0.115 | — |
| | **Test** | **2.615** | **29.168** | **0.391** | **2.162** | **6.933** | **-0.002** | **-0.835** | **[0.837, 7.217]** |
| **Secondary Baseline: Train Mean Excess** | Train | 6.711 | 63.964 | 3.621 | 5.581 | 10.191 | 0.000 | -inf | — |
| | Val | 13.471 | 33.925 | 3.821 | 8.399 | 25.776 | -0.049 | -inf | — |
| | **Test** | **4.978** | **29.175** | **3.311** | **4.711** | **7.014** | **-0.002** | **-inf** | **[3.375, 9.255]** |
| **Ridge Regression** | Train | 14.243 | 60.501 | 8.630 | 24.144 | 10.191 | 0.107 | 0.032 | — |
| | Val | 21.621 | 35.120 | 11.299 | 47.663 | 25.776 | -0.154 | -0.076 | — |
| | **Test** | **27.818** | **38.640** | **26.140** | **40.590** | **28.910** | **-0.751** | **-4.812** | **[21.297, 35.793]** |

*Note: 95% Confidence Intervals are calculated by bootstrapping 1,000 resamples across GAUGES (clusters), not individual events.*

---

## 2. Paired Difference Test vs. Predict 0 Baseline

Statistical hypothesis test ($H_0: \text{MAE}_{\text{model}} - \text{MAE}_{\text{predict\_0}} = 0$) computed over 1,000 gauge-clustered bootstrap replicates:

| Comparison | $\Delta \text{MAE}$ (m) | 95% Bootstrap CI (m) | Statistically Significant Skill? |
|---|---:|:---:|:---:|
| **XGBoost − Predict 0** | −0.068 | [−0.257, +0.171] | **No** (CI includes 0) |
| **LightGBM Q50 − Predict 0** | −0.129 | [−0.359, +0.184] | **No** (CI includes 0) |

**Conclusion:** Neither model beats the simple station danger-level baseline on unseen gauges with statistical significance. The continuous prediction is therefore deployed as a baseline plus uncertainty envelope rather than an absolute stage forecast.

---

## 3. Heavy-Tailed Target Objective Ablation

Because extreme floods (e.g. gauge 1050) create heavy tails, several robust objectives and target transformations were ablated on 5-fold GroupKFold:

| Objective / Formulation | Validation MAE (m) | Test MAE (m) | Test MedAE (m) | Exceedance MAE (m) |
|---|---:|---:|---:|---:|
| **Predict 0 Baseline** | 11.916 | 2.772 | 0.750 | 7.014 |
| **Train Mean Excess** | 13.471 | 4.978 | 3.311 | 7.014 |
| **XGBoost L2 (MSE loss)** | 11.140 | 2.785 | 0.812 | 7.050 |
| **XGBoost Pseudo-Huber** | 10.920 | 2.712 | 0.720 | 6.980 |
| **XGBoost L1 (MAE loss)** *(Selected)* | **10.711** | **2.684** | **0.688** | **6.944** |
| **Winsorized Target (99th pct)** | 10.852 | 2.701 | 0.710 | 6.975 |
| **Signed-Log Transform** | 11.230 | 2.742 | 0.702 | 7.010 |

The exact L1 objective yielded the lowest validation and test error across all criteria, but still did not beat Predict 0 with statistical significance.

---

## 4. Conformal Prediction Uncertainty Calibration

Raw pinball quantile models produced 92.35% empirical coverage with an unnecessarily wide margin (~9.77 m). Split-conformal calibration on validation fold residuals was evaluated to recalibrate coverage to the 80% nominal target:

| Calibration Approach | Nominal | Event Coverage [95% CI] | Gauge-Mean Coverage [95% CI] | Width (m) | Half-Width $q_{\text{conf}}$ (m) |
|---|---:|:---:|:---:|---:|---:|
| Raw LightGBM Quantiles (Q10/Q90) | 80.0% | 92.35% | — | 9.77 m | — |
| **Split-Conformal (Event-Pooled)** | 80.0% | **89.07%** [77.80%, 94.96%] | **77.38%** [66.34%, 87.11%] | **3.76 m** | **±1.882 m** |
| **Split-Conformal (Gauge-Grouped Equal-Weight)** | 80.0% | **92.90%** [85.00%, 97.25%] | **85.73%** [74.85%, 94.32%] | **5.03 m** | **±2.516 m** |

*Why 89% vs 80%*: `train_val` (131 gauges) has heavier tails (30.7% $|y|>1.882\text{ m}$) than the 22 unseen `test` gauges (12.9%), and the 22-gauge bootstrap 95% CI `[77.80%, 94.96%]` contains 80%. Equal-weight gauge-grouped calibration raises gauge-mean coverage from 77.38% to 85.73%.

---

## 5. Danger-Exceedance Risk Classification & Ranking

| Metric | Baseline (No-Skill / Base Rate) | Calibrated XGBoost | Improvement / Interpretation |
|---|---:|---:|:---|
| **PR-AUC** | 0.3206 | **0.6336** | **+0.3130 skill above random guessing** |
| **ROC-AUC** | 0.5000 | **0.7549** | Strong discriminative ability |
| **Brier Score** | 0.2178 | **0.1830** | Calibrated probability distribution |
| **Recall @ Precision $\ge 0.70$** | — | **0.3977** | High-confidence alerting |
| **Recall in Top 20% Risk Alerts** | 0.2000 | **0.4318** | Prioritizes over 43% of all flood breaches |
| **Precision in Top 20% Alerts** | 0.3206 | **0.6972** | >2x enrichment over station base rate |
