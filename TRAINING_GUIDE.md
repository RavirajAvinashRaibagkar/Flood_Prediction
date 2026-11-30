# FloodSentinel AI — Model Training & Evaluation Guide (v4 Honest ML)

This guide documents the procedures for training and evaluating the three production models of FloodSentinel AI:
1. **GBM River Gauge Model** (XGBoost Regressor + LightGBM Quantile Regressors)
2. **Satellite Flood Classifier** (MobileNetV2 Fine-Tuned + Temperature Scaling)
3. **Calibrated Flood Risk Model** (Isotonic-Calibrated LightGBM Classifier)

> **Note on Archived Models**:
> - **U-Net Segmentation** has been archived in `flood_project/archive/unet/`.
> - **BiLSTM Forecaster (v3)** has been archived in `flood_project/archive/lstm_v3/`.

---

## 1. Environment Setup

From PowerShell / Command Prompt on Windows:
```cmd
python -m pip install -r requirements.txt
python -m pip install optuna lightgbm xgboost shap mapie
```

---

## 2. Training the Models

### Step 1: Build Leak-Free Tabular Dataset
```cmd
python flood_project/ml_training/scripts/download_data.py --verify-only
python flood_project/ml_training/data_pipeline_v4.py
```
Constructs 28 antecedent meteorological and catchment attributes with zero discharge leakage. Outputs are saved in `flood_project/ml_training/data/processed_v4/`.

### Step 2: Train & Tune GBM Gauge Model
```cmd
python flood_project/ml_training/train_gbm.py
```
- Performs Optuna hyperparameter optimization inside training folds.
- Evaluates 5-fold × 3-repeat GroupKFold on GaugeID.
- Trains LightGBM Quantiles ($\alpha=0.10, 0.50, 0.90$) for 80% prediction intervals.
- Trains Isotonic-Calibrated Danger Exceedance Classifier.
- Saves models to `saved_models/gbm_residual.json`, `gbm_q10.txt`, `gbm_q50.txt`, `gbm_q90.txt`, `gbm_exceed.json`, and `calibrator.pkl`.

### Step 3: Train Satellite Flood Classifier
```cmd
python flood_project/ml_training/train_cnn_clean.py
```
- Trains MobileNetV2 with two-stage transfer learning and balanced class weights on Sen1Floods11 HandLabeled patches.
- Strict chip-grouped split hygiene: Train (252 chips), Val (89 chips), Test (90 chips), Bolivia Holdout (15 chips).
- Computes optimal temperature $T = 0.8723$ and decision threshold $\tau = 0.5900$.
- Saves model to `saved_models/cnn_v2_best.keras` and `saved_models/cnn_metadata.json`.

### Step 4: Train Calibrated Composite Risk Model
```cmd
python flood_project/ml_training/train_risk_model.py
```
- Fits shallow gradient boosted decision tree with isotonic calibration on grouped cross-validation.
- Saves model bundle to `saved_models/risk_model.pkl`.

---

## 3. Comprehensive Evaluation

Run the evaluation suite to reproduce all honest metric tables and confidence intervals:
```cmd
python flood_project/ml_training/eval_gbm.py
python flood_project/ml_training/eval_cnn_audit.py
```

---

## 4. Testing

Run the full automated test suite:
```cmd
cmd /c "set PYTHONPATH=d:\Projects\Flood_Prediction\flood_project\backend&& pytest flood_project/ml_training/tests -v"
```
