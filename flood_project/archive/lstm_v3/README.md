# Archived: LSTM Gauge Model (v3)

**Status:** Archived. Replaced by leak-free Gradient Boosted Decision Tree gauge model (`gbm_gauge_model.py` / `train_gbm.py`).

### Reason for Archiving:
1. **Target and Feature Leakage in v3:**
   - The sequence dataset included `peak_discharge_cumec`, which is measured at flood peak and effectively leaks the peak stage through the rating curve.
   - Event duration was used without onset truncation.
   - Historical reported R² of 0.9977 was an artifact of absolute-level target auto-correlation with gauge danger levels and peak discharge.
2. **Honest ML Replacement (v4 GBM):**
   - Strictly leak-free features: antecedent rainfall (t1d..t10d, sums, API k=0.85), days since rain, static catchment morphology (relief, drainage density, relief ratio, catchment area).
   - Target is residual $y = \text{peak\_level} - \text{danger\_level}$ in metres, plus calibrated binary danger-exceedance.
   - Evaluated using 5-fold x 3-repeat GroupKFold cross-validation by GaugeID, temporal holdouts (<=2017 vs 2018+), and unseen gauge test sets.
   - Prediction intervals computed via honest quantile gradient boosting (LightGBM Q10/Q50/Q90) with empirical 80% coverage on unseen gauges.
