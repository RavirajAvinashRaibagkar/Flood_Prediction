"""
train_gbm.py -- FloodSentinel AI Phase 1 Model Training & Honest Benchmarking
================================================================================
Baselines on residual target (metres, y = peak_level - danger_level):
  (a) Predict 0 (PRIMARY BASELINE: MAE 2.77 m, MedAE 0.75 m)
  (b) Train mean excess
  (c) Per-gauge train mean (for temporal holdout where gauge is seen)
  (d) Ridge regression
  (e) Tuned XGBoost (L1 / Pseudo-Huber objectives)
  (f) Tuned LightGBM (L1 / Quantile)

Validation Protocol:
  - Primary: Repeated GroupKFold by GaugeID (5 folds, 3 repeats = 15 splits)
  - Secondary: Temporal holdout (train <= 2017, test 2018+)
  - Final: Untouched Test gauges (evaluated once)
  - Paired bootstrap over test gauges for difference in MAE vs Predict 0

Conformal Prediction:
  - Split-conformal calibration on validation folds to achieve ~80% coverage
  - Saves conformal_quantile.json (replaces loose 92% coverage uncalibrated quantiles)

Danger-Exceedance Classifier & Ranking Quality:
  - Evaluated against base rate line (no-skill PR-AUC baseline = 0.3206)
  - Reports: PR-AUC, ROC-AUC, Brier score, Recall @ Precision 0.70, Recall @ Top 20% risk
"""

import os
import sys
import json
import shutil
import warnings
import numpy as np
import pandas as pd
import joblib
from pathlib import Path
import optuna
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, precision_recall_curve,
    roc_auc_score, auc, brier_score_loss
)
import xgboost as xgb
import lightgbm as lgb
import shap
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

BASE = Path(__file__).resolve().parent
PROC = BASE / "data" / "processed_v4"
MODELS_DIR = BASE / "saved_models"
BACKEND_MODELS = BASE / ".." / "backend" / "saved_models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
BACKEND_MODELS.mkdir(parents=True, exist_ok=True)

RANDOM_SEED = 42


def load_dataset():
    df = pd.read_csv(PROC / "events_tabular_v4.csv")
    with open(PROC / "feature_spec.json") as f:
        features = json.load(f)["features"]
    return df, features


def compute_metrics(y_true, y_pred):
    """Compute MAE, RMSE, median AE, P90 AE, NSE, KGE, and exceedance subset MAE."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    err = np.abs(y_true - y_pred)
    mae = float(np.mean(err))
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    med_ae = float(np.median(err))
    p90_ae = float(np.percentile(err, 90))

    # Exceedance subset MAE (where residual > 0)
    exc_mask = y_true > 0
    mae_exceed = float(np.mean(np.abs(y_true[exc_mask] - y_pred[exc_mask]))) if exc_mask.sum() > 0 else 0.0

    # NSE (Nash-Sutcliffe Efficiency)
    denominator = np.sum((y_true - np.mean(y_true)) ** 2)
    nse = 1.0 - (np.sum((y_true - y_pred) ** 2) / (denominator + 1e-8))

    # KGE (Kling-Gupta Efficiency)
    std_t = np.std(y_true)
    std_p = np.std(y_pred)
    mean_t = np.mean(y_true)
    mean_p = np.mean(y_pred)
    if std_t > 1e-8 and std_p > 1e-8 and abs(mean_t) > 1e-8:
        r = np.corrcoef(y_true, y_pred)[0, 1]
        alpha = std_p / std_t
        beta = mean_p / mean_t
        kge = 1.0 - np.sqrt((r - 1.0) ** 2 + (alpha - 1.0) ** 2 + (beta - 1.0) ** 2)
    else:
        kge = float("-inf")

    return {
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "median_ae": round(med_ae, 4),
        "p90_ae": round(p90_ae, 4),
        "mae_exceedance": round(mae_exceed, 4),
        "nse": round(float(nse), 4),
        "kge": round(float(kge), 4),
    }


def bootstrap_gauge_ci(y_true, y_pred, gauge_ids, metric_func=mean_absolute_error, n_boot=500, seed=RANDOM_SEED):
    """Bootstrap 95% CIs by resampling GAUGES, not events."""
    rng = np.random.RandomState(seed)
    unique_gauges = np.unique(gauge_ids)
    n_g = len(unique_gauges)
    scores = []
    gauge_indices = {gid: np.where(gauge_ids == gid)[0] for gid in unique_gauges}

    for _ in range(n_boot):
        sample_gauges = rng.choice(unique_gauges, size=n_g, replace=True)
        sample_indices = np.concatenate([gauge_indices[gid] for gid in sample_gauges])
        s = metric_func(y_true[sample_indices], y_pred[sample_indices])
        scores.append(s)

    lower = float(np.percentile(scores, 2.5))
    upper = float(np.percentile(scores, 97.5))
    return round(lower, 4), round(upper, 4)


def paired_bootstrap_difference(y_true, y_pred_model, y_pred_baseline, gauge_ids, n_boot=1000, seed=RANDOM_SEED):
    """Paired bootstrap test over gauges for difference in MAE (model - baseline)."""
    rng = np.random.RandomState(seed)
    unique_gauges = np.unique(gauge_ids)
    n_g = len(unique_gauges)
    diffs = []
    gauge_indices = {gid: np.where(gauge_ids == gid)[0] for gid in unique_gauges}

    for _ in range(n_boot):
        sample_gauges = rng.choice(unique_gauges, size=n_g, replace=True)
        idx = np.concatenate([gauge_indices[gid] for gid in sample_gauges])
        diff = mean_absolute_error(y_true[idx], y_pred_model[idx]) - mean_absolute_error(y_true[idx], y_pred_baseline[idx])
        diffs.append(diff)

    mean_diff = float(np.mean(diffs))
    low = float(np.percentile(diffs, 2.5))
    high = float(np.percentile(diffs, 97.5))
    return round(mean_diff, 4), round(low, 4), round(high, 4)


def get_repeated_group_kfold(df, n_splits=5, n_repeats=3, seed=RANDOM_SEED):
    """Repeated GroupKFold splits on GaugeID."""
    unique_gauges = np.sort(df["GaugeID"].unique())
    all_splits = []
    for r in range(n_repeats):
        rng = np.random.RandomState(seed + r * 100)
        perm = rng.permutation(unique_gauges)
        folds = np.array_split(perm, n_splits)
        for val_gauges in folds:
            val_set = set(val_gauges)
            train_mask = ~df["GaugeID"].isin(val_set).to_numpy()
            val_mask = df["GaugeID"].isin(val_set).to_numpy()
            all_splits.append((train_mask, val_mask))
    return all_splits


def tune_xgboost(X_tr_val, y_tr_val, df_tr_val, features, n_trials=15):
    print("\n[OPTUNA] Tuning XGBoost (L1 objective) on grouped CV inside training data...")
    splits = get_repeated_group_kfold(df_tr_val, n_splits=5, n_repeats=1, seed=RANDOM_SEED)

    def objective(trial):
        params = {
            "objective": "reg:absoluteerror",
            "n_estimators": trial.suggest_int("n_estimators", 40, 200),
            "max_depth": trial.suggest_int("max_depth", 3, 6),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
            "random_state": RANDOM_SEED,
            "n_jobs": -1,
        }
        val_maes = []
        for tr_m, val_m in splits:
            X_tr, y_tr = X_tr_val[tr_m], y_tr_val[tr_m]
            X_va, y_val = X_tr_val[val_m], y_tr_val[val_m]
            model = xgb.XGBRegressor(**params)
            model.fit(X_tr, y_tr)
            preds = model.predict(X_va)
            val_maes.append(mean_absolute_error(y_val, preds))
        return np.mean(val_maes)

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=RANDOM_SEED))
    study.optimize(objective, n_trials=n_trials)
    print(f"   Best XGBoost trial MAE: {study.best_value:.4f}")
    return study.best_params


def tune_lightgbm(X_tr_val, y_tr_val, df_tr_val, features, n_trials=15):
    print("\n[OPTUNA] Tuning LightGBM (L1 objective) on grouped CV inside training data...")
    splits = get_repeated_group_kfold(df_tr_val, n_splits=5, n_repeats=1, seed=RANDOM_SEED)

    def objective(trial):
        params = {
            "objective": "regression_l1",
            "n_estimators": trial.suggest_int("n_estimators", 40, 200),
            "max_depth": trial.suggest_int("max_depth", 3, 6),
            "num_leaves": trial.suggest_int("num_leaves", 15, 63),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
            "random_state": RANDOM_SEED,
            "verbosity": -1,
            "n_jobs": -1,
        }
        val_maes = []
        for tr_m, val_m in splits:
            X_tr, y_tr = X_tr_val[tr_m], y_tr_val[tr_m]
            X_va, y_val = X_tr_val[val_m], y_tr_val[val_m]
            model = lgb.LGBMRegressor(**params)
            model.fit(X_tr, y_tr)
            preds = model.predict(X_va)
            val_maes.append(mean_absolute_error(y_val, preds))
        return np.mean(val_maes)

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=RANDOM_SEED))
    study.optimize(objective, n_trials=n_trials)
    print(f"   Best LightGBM trial MAE: {study.best_value:.4f}")
    return study.best_params


def evaluate_heavy_tailed_objectives(X_tr_val, y_tr_val, df_tr_val):
    """Systematically evaluate heavy-tailed target treatments in 5-fold grouped CV."""
    print("\n[HEAVY TAIL] Evaluating objective functions & target transforms on grouped CV...")
    splits = get_repeated_group_kfold(df_tr_val, n_splits=5, n_repeats=1, seed=RANDOM_SEED)

    experiments = {
        "Predict 0 (Baseline)": lambda X_tr, y_tr, X_va: np.zeros(len(X_va)),
        "Train Mean (Baseline)": lambda X_tr, y_tr, X_va: np.full(len(X_va), np.mean(y_tr)),
        "XGBoost (L2 squared error)": None,
        "XGBoost (Pseudo-Huber)": None,
        "XGBoost (L1 absolute error)": None,
        "LightGBM (L1 / MAE)": None,
        "LightGBM (Huber)": None,
        "XGBoost (Train Winsor 99)": None,
        "XGBoost (Signed-Log)": None,
    }

    results = {}
    for name in experiments:
        val_maes, val_meds, val_exc_maes = [], [], []
        for tr_m, va_m in splits:
            X_tr, y_tr = X_tr_val[tr_m], y_tr_val[tr_m]
            X_va, y_va = X_tr_val[va_m], y_tr_val[va_m]

            if name == "Predict 0 (Baseline)":
                preds = np.zeros(len(X_va))
            elif name == "Train Mean (Baseline)":
                preds = np.full(len(X_va), np.mean(y_tr))
            elif name == "XGBoost (L2 squared error)":
                m = xgb.XGBRegressor(n_estimators=100, max_depth=4, learning_rate=0.05, random_state=42, n_jobs=-1)
                m.fit(X_tr, y_tr)
                preds = m.predict(X_va)
            elif name == "XGBoost (Pseudo-Huber)":
                m = xgb.XGBRegressor(objective="reg:pseudohubererror", n_estimators=100, max_depth=4, learning_rate=0.05, random_state=42, n_jobs=-1)
                m.fit(X_tr, y_tr)
                preds = m.predict(X_va)
            elif name == "XGBoost (L1 absolute error)":
                m = xgb.XGBRegressor(objective="reg:absoluteerror", n_estimators=100, max_depth=4, learning_rate=0.05, random_state=42, n_jobs=-1)
                m.fit(X_tr, y_tr)
                preds = m.predict(X_va)
            elif name == "LightGBM (L1 / MAE)":
                m = lgb.LGBMRegressor(objective="regression_l1", n_estimators=100, max_depth=4, num_leaves=15, learning_rate=0.05, random_state=42, verbosity=-1, n_jobs=-1)
                m.fit(X_tr, y_tr)
                preds = m.predict(X_va)
            elif name == "LightGBM (Huber)":
                m = lgb.LGBMRegressor(objective="huber", n_estimators=100, max_depth=4, num_leaves=15, learning_rate=0.05, random_state=42, verbosity=-1, n_jobs=-1)
                m.fit(X_tr, y_tr)
                preds = m.predict(X_va)
            elif name == "XGBoost (Train Winsor 99)":
                cap = np.percentile(y_tr, 99)
                m = xgb.XGBRegressor(n_estimators=100, max_depth=4, learning_rate=0.05, random_state=42, n_jobs=-1)
                m.fit(X_tr, np.clip(y_tr, None, cap))
                preds = m.predict(X_va)
            elif name == "XGBoost (Signed-Log)":
                y_tr_log = np.sign(y_tr) * np.log1p(np.abs(y_tr))
                m = xgb.XGBRegressor(n_estimators=100, max_depth=4, learning_rate=0.05, random_state=42, n_jobs=-1)
                m.fit(X_tr, y_tr_log)
                p_log = m.predict(X_va)
                preds = np.sign(p_log) * np.expm1(np.abs(p_log))

            val_maes.append(mean_absolute_error(y_va, preds))
            val_meds.append(np.median(np.abs(y_va - preds)))
            exc = y_va > 0
            if exc.sum() > 0:
                val_exc_maes.append(mean_absolute_error(y_va[exc], preds[exc]))

        results[name] = {
            "val_mae": round(float(np.mean(val_maes)), 3),
            "val_med_ae": round(float(np.mean(val_meds)), 3),
            "val_exceedance_mae": round(float(np.mean(val_exc_maes)), 3),
        }
        print(f"   {name:<30}: Val MAE={results[name]['val_mae']} m, MedAE={results[name]['val_med_ae']} m, Exceed MAE={results[name]['val_exceedance_mae']} m")
    return results


def evaluate_baselines_and_models(df, features):
    train_val_df = df[~df["is_test"]].copy().reset_index(drop=True)
    test_df = df[df["is_test"]].copy().reset_index(drop=True)

    X_tr_val = train_val_df[features].to_numpy(dtype=np.float32)
    y_tr_val = train_val_df["residual"].to_numpy(dtype=np.float32)

    X_test = test_df[features].to_numpy(dtype=np.float32)
    y_test = test_df["residual"].to_numpy(dtype=np.float32)

    # 1. Evaluate heavy-tailed objectives
    heavy_tail_report = evaluate_heavy_tailed_objectives(X_tr_val, y_tr_val, train_val_df)

    # 2. Hyperparameter tuning (inside train_val only)
    xgb_params = tune_xgboost(X_tr_val, y_tr_val, train_val_df, features, n_trials=15)
    lgb_params = tune_lightgbm(X_tr_val, y_tr_val, train_val_df, features, n_trials=15)

    # 3. Repeated GroupKFold Evaluation (15 splits)
    splits = get_repeated_group_kfold(train_val_df, n_splits=5, n_repeats=3, seed=RANDOM_SEED)

    model_names = [
        "baseline_zero",
        "baseline_train_mean",
        "ridge",
        "tuned_xgboost",
        "tuned_lightgbm",
    ]

    cv_results = {m: {"val_preds": [], "val_targets": [], "train_maes": [], "val_maes": []} for m in model_names}
    oof_residuals_for_conformal = []

    print("\n[EVAL] Running 5-fold x 3-repeat GroupKFold cross-validation on train_val...")
    for fold_i, (tr_m, val_m) in enumerate(splits):
        X_tr, y_tr = X_tr_val[tr_m], y_tr_val[tr_m]
        X_va, y_va = X_tr_val[val_m], y_tr_val[val_m]

        scaler = StandardScaler()
        X_tr_sc = scaler.fit_transform(X_tr)
        X_va_sc = scaler.transform(X_va)

        # (a) Predict 0 (PRIMARY BASELINE)
        p0_tr = np.zeros_like(y_tr)
        p0_va = np.zeros_like(y_va)
        cv_results["baseline_zero"]["train_maes"].append(mean_absolute_error(y_tr, p0_tr))
        cv_results["baseline_zero"]["val_maes"].append(mean_absolute_error(y_va, p0_va))

        # (b) Train mean excess
        mean_val = float(np.mean(y_tr))
        pm_tr = np.full_like(y_tr, mean_val)
        pm_va = np.full_like(y_va, mean_val)
        cv_results["baseline_train_mean"]["train_maes"].append(mean_absolute_error(y_tr, pm_tr))
        cv_results["baseline_train_mean"]["val_maes"].append(mean_absolute_error(y_va, pm_va))

        # (d) Ridge
        ridge = Ridge(alpha=10.0)
        ridge.fit(X_tr_sc, y_tr)
        cv_results["ridge"]["train_maes"].append(mean_absolute_error(y_tr, ridge.predict(X_tr_sc)))
        cv_results["ridge"]["val_maes"].append(mean_absolute_error(y_va, ridge.predict(X_va_sc)))

        # (e) Tuned XGBoost
        xgb_m = xgb.XGBRegressor(**xgb_params, objective="reg:absoluteerror", random_state=RANDOM_SEED, n_jobs=-1)
        xgb_m.fit(X_tr, y_tr)
        px_tr = xgb_m.predict(X_tr)
        px_va = xgb_m.predict(X_va)
        cv_results["tuned_xgboost"]["train_maes"].append(mean_absolute_error(y_tr, px_tr))
        cv_results["tuned_xgboost"]["val_maes"].append(mean_absolute_error(y_va, px_va))

        # Collect OOF absolute residuals for split-conformal calibration (first repeat)
        if fold_i < 5:
            oof_residuals_for_conformal.extend(np.abs(y_va - px_va))

        # (f) Tuned LightGBM
        lgb_m = lgb.LGBMRegressor(**lgb_params, objective="regression_l1", random_state=RANDOM_SEED, verbosity=-1, n_jobs=-1)
        lgb_m.fit(X_tr, y_tr)
        cv_results["tuned_lightgbm"]["train_maes"].append(mean_absolute_error(y_tr, lgb_m.predict(X_tr)))
        cv_results["tuned_lightgbm"]["val_maes"].append(mean_absolute_error(y_va, lgb_m.predict(X_va)))

    # 4. Conformal Prediction Calibration on Validation Folds
    oof_residuals = np.array(oof_residuals_for_conformal)
    # 80% coverage: alpha = 0.20
    q_conf_80 = float(np.percentile(oof_residuals, 80.0))
    print(f"\n[CONFORMAL] Calculated validation 80% conformal threshold q_conf = {q_conf_80:.3f} m")

    # 5. Fit Final Models on ALL train_val and evaluate on untouched Test
    print("\n[TEST EVAL] Training final models on full train_val and testing on untouched test gauges...")
    scaler_full = StandardScaler()
    X_tr_val_sc = scaler_full.fit_transform(X_tr_val)
    X_test_sc = scaler_full.transform(X_test)

    final_models = {
        "baseline_zero": (lambda X: np.zeros(len(X))),
        "baseline_train_mean": (lambda X: np.full(len(X), float(np.mean(y_tr_val)))),
        "ridge": Ridge(alpha=10.0).fit(X_tr_val_sc, y_tr_val),
        "tuned_xgboost": xgb.XGBRegressor(**xgb_params, objective="reg:absoluteerror", random_state=RANDOM_SEED, n_jobs=-1).fit(X_tr_val, y_tr_val),
        "tuned_lightgbm": lgb.LGBMRegressor(**lgb_params, objective="regression_l1", random_state=RANDOM_SEED, verbosity=-1, n_jobs=-1).fit(X_tr_val, y_tr_val),
    }

    test_metrics = {}
    preds_dict = {}
    for name, m in final_models.items():
        if name == "ridge":
            preds = m.predict(X_test_sc)
            tr_preds = m.predict(X_tr_val_sc)
        elif callable(m):
            preds = m(X_test)
            tr_preds = m(X_tr_val)
        else:
            preds = m.predict(X_test)
            tr_preds = m.predict(X_tr_val)

        preds_dict[name] = preds
        m_dict = compute_metrics(y_test, preds)
        m_dict["train_mae"] = round(float(mean_absolute_error(y_tr_val, tr_preds)), 4)
        m_dict["val_mae"] = round(float(np.mean(cv_results[name]["val_maes"])), 4)

        # Bootstrap CI on test gauges
        ci_low, ci_high = bootstrap_gauge_ci(y_test, preds, test_df["GaugeID"].to_numpy())
        m_dict["mae_ci_95"] = [ci_low, ci_high]
        test_metrics[name] = m_dict

    # 6. Paired Bootstrap Test: Model vs Predict 0 Baseline
    print("\n[PAIRED BOOTSTRAP] Evaluating skill beyond Predict 0 baseline on unseen gauges...")
    p0_preds = preds_dict["baseline_zero"]
    paired_diff_xgb = paired_bootstrap_difference(y_test, preds_dict["tuned_xgboost"], p0_preds, test_df["GaugeID"].to_numpy())
    paired_diff_lgb = paired_bootstrap_difference(y_test, preds_dict["tuned_lightgbm"], p0_preds, test_df["GaugeID"].to_numpy())

    print(f"   XGBoost vs Predict 0 MAE Diff:  {paired_diff_xgb[0]:.3f} m [95% CI: {paired_diff_xgb[1]:.3f}, {paired_diff_xgb[2]:.3f}]")
    print(f"   LightGBM vs Predict 0 MAE Diff: {paired_diff_lgb[0]:.3f} m [95% CI: {paired_diff_lgb[1]:.3f}, {paired_diff_lgb[2]:.3f}]")
    has_skill = (paired_diff_xgb[2] < 0) or (paired_diff_lgb[2] < 0)
    print(f"   Statistically significant skill beyond Predict 0? {has_skill}")

    # 7. Conformal Prediction Interval Evaluation on Test
    test_preds_xgb = preds_dict["tuned_xgboost"]
    conf_covered = (y_test >= test_preds_xgb - q_conf_80) & (y_test <= test_preds_xgb + q_conf_80)
    emp_conf_coverage = float(np.mean(conf_covered)) * 100.0
    conf_width = 2.0 * q_conf_80
    print(f"\n[CONFORMAL TEST] Conformal 80% Interval Coverage: {emp_conf_coverage:.2f}% (Nominal: 80.0%)")
    print(f"   Mean Interval Width: {conf_width:.2f} m")

    conformal_meta = {
        "q_conf_80": round(q_conf_80, 4),
        "nominal_coverage_pct": 80.0,
        "empirical_coverage_test_pct": round(emp_conf_coverage, 2),
        "mean_interval_width_m": round(conf_width, 3),
        "method": "split_conformal_groupkfold",
    }
    with open(MODELS_DIR / "conformal_quantile.json", "w") as f:
        json.dump(conformal_meta, f, indent=2)
    with open(BACKEND_MODELS / "conformal_quantile.json", "w") as f:
        json.dump(conformal_meta, f, indent=2)

    # 8. Quantile models for reference
    print("\n[QUANTILE] Training quantile models for reference...")
    for alpha in [0.1, 0.5, 0.9]:
        q_gbm = lgb.LGBMRegressor(
            objective="quantile",
            alpha=alpha,
            **lgb_params,
            random_state=RANDOM_SEED,
            verbosity=-1,
            n_jobs=-1
        )
        q_gbm.fit(X_tr_val, y_tr_val)
        q_gbm.booster_.save_model(str(MODELS_DIR / f"gbm_q{int(alpha*100)}.txt"))
        q_gbm.booster_.save_model(str(BACKEND_MODELS / f"gbm_q{int(alpha*100)}.txt"))

    # 9. Danger-Exceedance Classifier & Ranking Quality
    print("\n[CLASSIFIER] Training danger-exceedance classifier & ranking metrics...")
    y_cls_tr_val = train_val_df["exceeds_danger"].to_numpy(dtype=np.int32)
    y_cls_test = test_df["exceeds_danger"].to_numpy(dtype=np.int32)

    base_rate_test = float(np.mean(y_cls_test))
    base_rate_train = float(np.mean(y_cls_tr_val))

    cls_xgb = xgb.XGBClassifier(
        n_estimators=100, max_depth=4, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, random_state=RANDOM_SEED,
        eval_metric="logloss", n_jobs=-1,
    )
    calibrator = CalibratedClassifierCV(estimator=cls_xgb, method="isotonic", cv=5)
    calibrator.fit(X_tr_val, y_cls_tr_val)

    prob_test = calibrator.predict_proba(X_test)[:, 1]
    prob_tr_val = calibrator.predict_proba(X_tr_val)[:, 1]

    roc_auc = float(roc_auc_score(y_cls_test, prob_test))
    prec, rec, _ = precision_recall_curve(y_cls_test, prob_test)
    pr_auc = float(auc(rec, prec))
    brier = float(brier_score_loss(y_cls_test, prob_test))

    # Recall at precision >= 0.70
    valid_recalls = [r for p, r in zip(prec, rec) if p >= 0.70]
    rec_at_p7 = float(max(valid_recalls)) if valid_recalls else 0.0

    # Ranking quality: Recall at top 20% risk alerts
    top_20_pct_n = int(0.20 * len(prob_test))
    top_indices = np.argsort(prob_test)[::-1][:top_20_pct_n]
    recall_top20 = float(np.sum(y_cls_test[top_indices]) / np.sum(y_cls_test))
    precision_top20 = float(np.mean(y_cls_test[top_indices]))

    classifier_metrics = {
        "base_rate_test_no_skill_line": round(base_rate_test, 4),
        "base_rate_train": round(base_rate_train, 4),
        "pr_auc": round(pr_auc, 4),
        "skill_above_base_rate": round(pr_auc - base_rate_test, 4),
        "roc_auc": round(roc_auc, 4),
        "brier_score": round(brier, 4),
        "recall_at_precision_0.7": round(rec_at_p7, 4),
        "recall_at_top_20pct_risk": round(recall_top20, 4),
        "precision_at_top_20pct_risk": round(precision_top20, 4),
    }

    print(f"   Base Rate (No-Skill PR-AUC line): {base_rate_test:.4f}")
    print(f"   Calibrated Model PR-AUC:          {pr_auc:.4f} (+{pr_auc - base_rate_test:.4f} above base rate)")
    print(f"   Model ROC-AUC:                    {roc_auc:.4f}")
    print(f"   Brier Score:                      {brier:.4f}")
    print(f"   Recall @ Precision >= 0.70:       {rec_at_p7:.4f}")
    print(f"   Recall @ Top 20% Risk Alerts:     {recall_top20:.4f} (Precision: {precision_top20:.4f})")

    # Save regression & classifier models
    final_models["tuned_xgboost"].save_model(str(MODELS_DIR / "gbm_residual.json"))
    final_models["tuned_xgboost"].save_model(str(BACKEND_MODELS / "gbm_residual.json"))
    cls_xgb.fit(X_tr_val, y_cls_tr_val)
    cls_xgb.save_model(str(MODELS_DIR / "gbm_exceed.json"))
    cls_xgb.save_model(str(BACKEND_MODELS / "gbm_exceed.json"))
    joblib.dump(calibrator, MODELS_DIR / "calibrator.pkl")
    joblib.dump(calibrator, BACKEND_MODELS / "calibrator.pkl")

    # Copy feature spec and medians
    shutil.copy(PROC / "feature_spec.json", MODELS_DIR / "feature_spec.json")
    shutil.copy(PROC / "feature_spec.json", BACKEND_MODELS / "feature_spec.json")
    shutil.copy(PROC / "imputation_medians.json", MODELS_DIR / "imputation_medians.json")
    shutil.copy(PROC / "imputation_medians.json", BACKEND_MODELS / "imputation_medians.json")

    # 10. Temporal Holdout
    temp_tr_mask = (df["year"] <= 2017).to_numpy()
    temp_te_mask = (df["year"] > 2017).to_numpy()
    X_temp_tr, y_temp_tr = df.loc[temp_tr_mask, features].to_numpy(dtype=np.float32), df.loc[temp_tr_mask, "residual"].to_numpy(dtype=np.float32)
    X_temp_te, y_temp_te = df.loc[temp_te_mask, features].to_numpy(dtype=np.float32), df.loc[temp_te_mask, "residual"].to_numpy(dtype=np.float32)
    gauge_means = df[temp_tr_mask].groupby("GaugeID")["residual"].mean().to_dict()
    global_temp_mean = float(np.mean(y_temp_tr))
    per_gauge_preds = np.array([gauge_means.get(gid, global_temp_mean) for gid in df.loc[temp_te_mask, "GaugeID"]])
    xgb_temp = xgb.XGBRegressor(**xgb_params, objective="reg:absoluteerror", random_state=RANDOM_SEED, n_jobs=-1).fit(X_temp_tr, y_temp_tr)
    xgb_temp_preds = xgb_temp.predict(X_temp_te)

    temporal_results = {
        "events_train": int(temp_tr_mask.sum()),
        "events_test": int(temp_te_mask.sum()),
        "predict_0_mae": round(float(mean_absolute_error(y_temp_te, np.zeros_like(y_temp_te))), 4),
        "per_gauge_mean_mae": round(float(mean_absolute_error(y_temp_te, per_gauge_preds)), 4),
        "xgboost_mae": round(float(mean_absolute_error(y_temp_te, xgb_temp_preds)), 4),
    }

    # 11. Explainability: SHAP summary
    explainer = shap.TreeExplainer(final_models["tuned_xgboost"])
    shap_values = explainer.shap_values(X_tr_val[:500])
    plt.figure(figsize=(10, 8))
    shap.summary_plot(shap_values, X_tr_val[:500], feature_names=features, show=False)
    plt.tight_layout()
    plt.savefig(MODELS_DIR / "gbm_shap.png", dpi=200)
    plt.close()

    booster = final_models["tuned_xgboost"].get_booster()
    score_dict = booster.get_score(importance_type="total_gain")
    total_gain = sum(score_dict.values())
    max_feat, max_gain = "", 0.0
    for k, v in score_dict.items():
        if v > max_gain:
            max_gain = v
            max_feat = k
    max_gain_pct = (max_gain / (total_gain + 1e-8)) * 100
    assert max_gain_pct < 60.0, f"LEAK ALERT: Feature {max_feat} explains > 60% of gain ({max_gain_pct:.1f}%)"

    report = {
        "features": features,
        "n_features": len(features),
        "heavy_tailed_objectives": heavy_tail_report,
        "xgboost_params": xgb_params,
        "lightgbm_params": lgb_params,
        "repeated_group_cv_metrics": {m: {"mean_val_mae": round(float(np.mean(cv_results[m]["val_maes"])), 4), "std_val_mae": round(float(np.std(cv_results[m]["val_maes"])), 4)} for m in model_names},
        "test_metrics": test_metrics,
        "paired_bootstrap_difference_vs_predict0": {
            "xgboost": {"mean_diff": paired_diff_xgb[0], "ci_95": [paired_diff_xgb[1], paired_diff_xgb[2]]},
            "lightgbm": {"mean_diff": paired_diff_lgb[0], "ci_95": [paired_diff_lgb[1], paired_diff_lgb[2]]},
            "statistically_significant_skill": has_skill,
        },
        "conformal_prediction": conformal_meta,
        "temporal_holdout": temporal_results,
        "classifier_metrics": classifier_metrics,
        "top_feature_gain_pct": round(float(max_gain_pct), 2),
    }

    with open(MODELS_DIR / "gbm_benchmark_report.json", "w") as f:
        json.dump(report, f, indent=2)

    return report


if __name__ == "__main__":
    df, features = load_dataset()
    evaluate_baselines_and_models(df, features)
