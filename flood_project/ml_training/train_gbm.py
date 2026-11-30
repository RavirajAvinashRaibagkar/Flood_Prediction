"""
train_gbm.py -- FloodSentinel AI Phase 1 Model Training & Baseline Benchmarking
================================================================================
Baselines on residual target (metres):
  (a) predict 0
  (b) train mean excess
  (c) per-gauge train mean (for temporal holdout where gauge is seen)
  (d) Ridge regression
  (e) tuned XGBoost
  (f) tuned LightGBM

Validation Protocol:
  - Primary: Repeated GroupKFold by GaugeID (5 folds, 3 repeats = 15 splits) on Train+Val data
  - Secondary: Temporal holdout (train <= 2017, test 2018+)
  - Final: Untouched Test gauges (evaluated once)

Quantile Models:
  - alpha = 0.1, 0.5, 0.9 (for 80% prediction interval)

Danger-Exceedance Classifier:
  - XGBoost classifier with isotonic calibration on validation folds
"""

import os
import sys
import json
import warnings
import numpy as np
import pandas as pd
import joblib
from pathlib import Path
import optuna
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, precision_recall_curve,
    auc, brier_score_loss, log_loss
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
MODELS_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_SEED = 42


def load_dataset():
    df = pd.read_csv(PROC / "events_tabular_v4.csv")
    with open(PROC / "feature_spec.json") as f:
        features = json.load(f)["features"]
    return df, features


def compute_metrics(y_true, y_pred):
    """Compute MAE, RMSE, median AE, P90 AE, NSE, KGE on residual in metres."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    err = np.abs(y_true - y_pred)
    mae = float(np.mean(err))
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    med_ae = float(np.median(err))
    p90_ae = float(np.percentile(err, 90))

    # NSE (Nash-Sutcliffe Efficiency)
    denominator = np.sum((y_true - np.mean(y_true)) ** 2)
    nse = 1.0 - (np.sum((y_true - y_pred) ** 2) / (denominator + 1e-8))

    # KGE (Kling-Gupta Efficiency)
    r = np.corrcoef(y_true, y_pred)[0, 1] if np.std(y_true) > 1e-8 and np.std(y_pred) > 1e-8 else 0.0
    alpha = np.std(y_pred) / (np.std(y_true) + 1e-8)
    beta = np.mean(y_pred) / (np.mean(y_true) + 1e-8)
    kge = 1.0 - np.sqrt((r - 1.0) ** 2 + (alpha - 1.0) ** 2 + (beta - 1.0) ** 2)

    return {
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "median_ae": round(med_ae, 4),
        "p90_ae": round(p90_ae, 4),
        "nse": round(float(nse), 4),
        "kge": round(float(kge), 4),
    }


def bootstrap_gauge_ci(y_true, y_pred, gauge_ids, metric_func=mean_absolute_error, n_boot=500, seed=RANDOM_SEED):
    """Bootstrap 95% CIs by resampling GAUGES, not events."""
    rng = np.random.RandomState(seed)
    unique_gauges = np.unique(gauge_ids)
    n_g = len(unique_gauges)
    scores = []

    # Pre-index indices by gauge for fast lookup
    gauge_indices = {gid: np.where(gauge_ids == gid)[0] for gid in unique_gauges}

    for _ in range(n_boot):
        sample_gauges = rng.choice(unique_gauges, size=n_g, replace=True)
        sample_indices = np.concatenate([gauge_indices[gid] for gid in sample_gauges])
        s = metric_func(y_true[sample_indices], y_pred[sample_indices])
        scores.append(s)

    lower = float(np.percentile(scores, 2.5))
    upper = float(np.percentile(scores, 97.5))
    return round(lower, 4), round(upper, 4)


def get_repeated_group_kfold(df, n_splits=5, n_repeats=3, seed=RANDOM_SEED):
    """Repeated GroupKFold splits on GaugeID."""
    unique_gauges = np.sort(df["GaugeID"].unique())
    n_gauges = len(unique_gauges)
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


def tune_xgboost(X_tr_val, y_tr_val, df_tr_val, features, n_trials=50):
    print("\n[OPTUNA] Tuning XGBoost on grouped CV inside training data...")
    splits = get_repeated_group_kfold(df_tr_val, n_splits=5, n_repeats=1, seed=RANDOM_SEED)

    def objective(trial):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 40, 200),
            "max_depth": trial.suggest_int("max_depth", 3, 7),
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


def tune_lightgbm(X_tr_val, y_tr_val, df_tr_val, features, n_trials=50):
    print("\n[OPTUNA] Tuning LightGBM on grouped CV inside training data...")
    splits = get_repeated_group_kfold(df_tr_val, n_splits=5, n_repeats=1, seed=RANDOM_SEED)

    def objective(trial):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 40, 200),
            "max_depth": trial.suggest_int("max_depth", 3, 7),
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


def evaluate_baselines_and_models(df, features):
    train_val_df = df[~df["is_test"]].copy().reset_index(drop=True)
    test_df = df[df["is_test"]].copy().reset_index(drop=True)

    X_tr_val = train_val_df[features].to_numpy(dtype=np.float32)
    y_tr_val = train_val_df["residual"].to_numpy(dtype=np.float32)

    X_test = test_df[features].to_numpy(dtype=np.float32)
    y_test = test_df["residual"].to_numpy(dtype=np.float32)

    # 1. Hyperparameter tuning (inside train_val only)
    xgb_params = tune_xgboost(X_tr_val, y_tr_val, train_val_df, features, n_trials=50)
    lgb_params = tune_lightgbm(X_tr_val, y_tr_val, train_val_df, features, n_trials=50)

    # 2. Repeated GroupKFold Evaluation (15 splits)
    splits = get_repeated_group_kfold(train_val_df, n_splits=5, n_repeats=3, seed=RANDOM_SEED)

    model_names = [
        "baseline_zero",
        "baseline_train_mean",
        "ridge",
        "tuned_xgboost",
        "tuned_lightgbm",
    ]

    cv_results = {m: {"val_preds": [], "val_targets": [], "train_maes": [], "val_maes": []} for m in model_names}

    print("\n[EVAL] Running 5-fold x 3-repeat GroupKFold cross-validation on train_val...")
    for fold_i, (tr_m, val_m) in enumerate(splits):
        X_tr, y_tr = X_tr_val[tr_m], y_tr_val[tr_m]
        X_va, y_va = X_tr_val[val_m], y_tr_val[val_m]

        # Scaler fit on fold train only
        scaler = StandardScaler()
        X_tr_sc = scaler.fit_transform(X_tr)
        X_va_sc = scaler.transform(X_va)

        # (a) Predict 0
        p0_tr = np.zeros_like(y_tr)
        p0_va = np.zeros_like(y_va)
        cv_results["baseline_zero"]["train_maes"].append(mean_absolute_error(y_tr, p0_tr))
        cv_results["baseline_zero"]["val_maes"].append(mean_absolute_error(y_va, p0_va))
        cv_results["baseline_zero"]["val_preds"].extend(p0_va)
        cv_results["baseline_zero"]["val_targets"].extend(y_va)

        # (b) Train mean excess
        mean_val = float(np.mean(y_tr))
        pm_tr = np.full_like(y_tr, mean_val)
        pm_va = np.full_like(y_va, mean_val)
        cv_results["baseline_train_mean"]["train_maes"].append(mean_absolute_error(y_tr, pm_tr))
        cv_results["baseline_train_mean"]["val_maes"].append(mean_absolute_error(y_va, pm_va))
        cv_results["baseline_train_mean"]["val_preds"].extend(pm_va)
        cv_results["baseline_train_mean"]["val_targets"].extend(y_va)

        # (d) Ridge
        ridge = Ridge(alpha=10.0)
        ridge.fit(X_tr_sc, y_tr)
        pr_tr = ridge.predict(X_tr_sc)
        pr_va = ridge.predict(X_va_sc)
        cv_results["ridge"]["train_maes"].append(mean_absolute_error(y_tr, pr_tr))
        cv_results["ridge"]["val_maes"].append(mean_absolute_error(y_va, pr_va))
        cv_results["ridge"]["val_preds"].extend(pr_va)
        cv_results["ridge"]["val_targets"].extend(y_va)

        # (e) Tuned XGBoost
        xgb_m = xgb.XGBRegressor(**xgb_params, random_state=RANDOM_SEED, n_jobs=-1)
        xgb_m.fit(X_tr, y_tr)
        px_tr = xgb_m.predict(X_tr)
        px_va = xgb_m.predict(X_va)
        cv_results["tuned_xgboost"]["train_maes"].append(mean_absolute_error(y_tr, px_tr))
        cv_results["tuned_xgboost"]["val_maes"].append(mean_absolute_error(y_va, px_va))
        cv_results["tuned_xgboost"]["val_preds"].extend(px_va)
        cv_results["tuned_xgboost"]["val_targets"].extend(y_va)

        # (f) Tuned LightGBM
        lgb_m = lgb.LGBMRegressor(**lgb_params, random_state=RANDOM_SEED, verbosity=-1, n_jobs=-1)
        lgb_m.fit(X_tr, y_tr)
        pl_tr = lgb_m.predict(X_tr)
        pl_va = lgb_m.predict(X_va)
        cv_results["tuned_lightgbm"]["train_maes"].append(mean_absolute_error(y_tr, pl_tr))
        cv_results["tuned_lightgbm"]["val_maes"].append(mean_absolute_error(y_va, pl_va))
        cv_results["tuned_lightgbm"]["val_preds"].extend(pl_va)
        cv_results["tuned_lightgbm"]["val_targets"].extend(y_va)

    # 3. Fit Final Models on ALL train_val and evaluate on untouched Test
    print("\n[TEST EVAL] Training final models on full train_val and testing on untouched test gauges...")
    scaler_full = StandardScaler()
    X_tr_val_sc = scaler_full.fit_transform(X_tr_val)
    X_test_sc = scaler_full.transform(X_test)

    final_models = {
        "baseline_zero": (lambda X: np.zeros(len(X))),
        "baseline_train_mean": (lambda X: np.full(len(X), float(np.mean(y_tr_val)))),
        "ridge": Ridge(alpha=10.0).fit(X_tr_val_sc, y_tr_val),
        "tuned_xgboost": xgb.XGBRegressor(**xgb_params, random_state=RANDOM_SEED, n_jobs=-1).fit(X_tr_val, y_tr_val),
        "tuned_lightgbm": lgb.LGBMRegressor(**lgb_params, random_state=RANDOM_SEED, verbosity=-1, n_jobs=-1).fit(X_tr_val, y_tr_val),
    }

    test_metrics = {}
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

        m_dict = compute_metrics(y_test, preds)
        m_dict["train_mae"] = round(float(mean_absolute_error(y_tr_val, tr_preds)), 4)
        m_dict["val_mae"] = round(float(np.mean(cv_results[name]["val_maes"])), 4)

        # Bootstrap CI on test gauges
        ci_low, ci_high = bootstrap_gauge_ci(y_test, preds, test_df["GaugeID"].to_numpy())
        m_dict["mae_ci_95"] = [ci_low, ci_high]
        test_metrics[name] = m_dict

    # 4. Secondary: Temporal Holdout (train <= 2017, test 2018+)
    print("\n[TEMPORAL EVAL] Running secondary temporal holdout (train <= 2017, test 2018+)...")
    temp_tr_mask = (df["year"] <= 2017).to_numpy()
    temp_te_mask = (df["year"] > 2017).to_numpy()

    X_temp_tr, y_temp_tr = df.loc[temp_tr_mask, features].to_numpy(dtype=np.float32), df.loc[temp_tr_mask, "residual"].to_numpy(dtype=np.float32)
    X_temp_te, y_temp_te = df.loc[temp_te_mask, features].to_numpy(dtype=np.float32), df.loc[temp_te_mask, "residual"].to_numpy(dtype=np.float32)

    # Per-gauge train mean where gauge is seen
    gauge_means = df[temp_tr_mask].groupby("GaugeID")["residual"].mean().to_dict()
    global_temp_mean = float(np.mean(y_temp_tr))
    per_gauge_preds = np.array([gauge_means.get(gid, global_temp_mean) for gid in df.loc[temp_te_mask, "GaugeID"]])

    xgb_temp = xgb.XGBRegressor(**xgb_params, random_state=RANDOM_SEED, n_jobs=-1).fit(X_temp_tr, y_temp_tr)
    xgb_temp_preds = xgb_temp.predict(X_temp_te)

    temporal_results = {
        "events_train": int(temp_tr_mask.sum()),
        "events_test": int(temp_te_mask.sum()),
        "per_gauge_mean_mae": round(float(mean_absolute_error(y_temp_te, per_gauge_preds)), 4),
        "xgboost_mae": round(float(mean_absolute_error(y_temp_te, xgb_temp_preds)), 4),
        "xgboost_rmse": round(float(np.sqrt(mean_squared_error(y_temp_te, xgb_temp_preds))), 4),
    }

    # 5. Quantile Models (alpha = 0.1, 0.5, 0.9) for prediction intervals
    print("\n[QUANTILE] Training quantile gradient boosting models (alpha = 0.1, 0.5, 0.9)...")
    q_models = {}
    q_preds = {}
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
        q_models[f"q{int(alpha*100)}"] = q_gbm
        q_preds[f"q{int(alpha*100)}"] = q_gbm.predict(X_test)
        # Save model
        q_gbm.booster_.save_model(str(MODELS_DIR / f"gbm_q{int(alpha*100)}.txt"))

    # Empirical coverage on test
    cov_80 = np.mean((y_test >= q_preds["q10"]) & (y_test <= q_preds["q90"]))
    print(f"   Empirical 80% coverage on test: {cov_80*100:.2f}% (Target: 80%)")

    # 6. Danger-Exceedance Classifier (XGBoost + Isotonic Calibration)
    print("\n[CLASSIFIER] Training danger-exceedance classifier (XGBoost)...")
    y_cls_tr_val = train_val_df["exceeds_danger"].to_numpy(dtype=np.int32)
    y_cls_test = test_df["exceeds_danger"].to_numpy(dtype=np.int32)

    cls_xgb = xgb.XGBClassifier(
        n_estimators=100,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=RANDOM_SEED,
        eval_metric="logloss",
        n_jobs=-1,
    )

    # Calibrate with isotonic regression fitted via cv='prefit' or GroupKFold
    # Use 5-fold CV calibration
    calibrator = CalibratedClassifierCV(estimator=cls_xgb, method="isotonic", cv=5)
    calibrator.fit(X_tr_val, y_cls_tr_val)

    prob_test = calibrator.predict_proba(X_test)[:, 1]
    prob_tr_val = calibrator.predict_proba(X_tr_val)[:, 1]

    prec, rec, _ = precision_recall_curve(y_cls_test, prob_test)
    pr_auc = auc(rec, prec)
    brier = brier_score_loss(y_cls_test, prob_test)

    # Recall at precision >= 0.7
    rec_at_p7 = 0.0
    for p_val, r_val in zip(prec, rec):
        if p_val >= 0.70:
            rec_at_p7 = max(rec_at_p7, float(r_val))

    classifier_metrics = {
        "pr_auc": round(float(pr_auc), 4),
        "brier_score": round(float(brier), 4),
        "recall_at_precision_0.7": round(float(rec_at_p7), 4),
        "test_prevalence": round(float(np.mean(y_cls_test)), 4),
        "train_prevalence": round(float(np.mean(y_cls_tr_val)), 4),
    }
    print(f"   Classifier PR-AUC: {pr_auc:.4f}, Brier: {brier:.4f}, Recall@P0.7: {rec_at_p7:.4f}")

    # Save artifacts
    # Save main regression model (XGBoost)
    final_models["tuned_xgboost"].save_model(str(MODELS_DIR / "gbm_residual.json"))
    # Save classifier
    cls_xgb.fit(X_tr_val, y_cls_tr_val)
    cls_xgb.save_model(str(MODELS_DIR / "gbm_exceed.json"))
    joblib.dump(calibrator, MODELS_DIR / "calibrator.pkl")

    # 7. Explainability: SHAP summary + per-feature importance
    print("\n[SHAP] Generating SHAP values and feature importance...")
    explainer = shap.TreeExplainer(final_models["tuned_xgboost"])
    shap_values = explainer.shap_values(X_tr_val[:500])

    plt.figure(figsize=(10, 8))
    shap.summary_plot(shap_values, X_tr_val[:500], feature_names=features, show=False)
    plt.tight_layout()
    plt.savefig(MODELS_DIR / "gbm_shap.png", dpi=200)
    plt.close()
    print(f"   Saved SHAP plot -> {MODELS_DIR / 'gbm_shap.png'}")

    # Check feature gains
    booster = final_models["tuned_xgboost"].get_booster()
    score_dict = booster.get_score(importance_type="total_gain")
    total_gain = sum(score_dict.values())
    max_feat, max_gain = "", 0.0
    for k, v in score_dict.items():
        if v > max_gain:
            max_gain = v
            max_feat = k
    max_gain_pct = (max_gain / (total_gain + 1e-8)) * 100
    print(f"   Top feature by gain: {max_feat} ({max_gain_pct:.1f}% of total gain)")
    assert max_gain_pct < 60.0, f"LEAK ALERT: Feature {max_feat} explains > 60% of gain ({max_gain_pct:.1f}%)"

    report = {
        "features": features,
        "n_features": len(features),
        "xgboost_params": xgb_params,
        "lightgbm_params": lgb_params,
        "repeated_group_cv_metrics": {m: {"mean_val_mae": round(float(np.mean(cv_results[m]["val_maes"])), 4), "std_val_mae": round(float(np.std(cv_results[m]["val_maes"])), 4)} for m in model_names},
        "test_metrics": test_metrics,
        "temporal_holdout": temporal_results,
        "quantile_coverage_80": round(float(cov_80), 4),
        "classifier_metrics": classifier_metrics,
        "top_feature_gain_pct": round(float(max_gain_pct), 2),
    }

    with open(MODELS_DIR / "gbm_benchmark_report.json", "w") as f:
        json.dump(report, f, indent=2)

    return report


if __name__ == "__main__":
    df, features = load_dataset()
    evaluate_baselines_and_models(df, features)
