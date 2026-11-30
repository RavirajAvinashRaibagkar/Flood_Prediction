"""
eval_gbm.py — Comprehensive Evaluation for Leak-Free GBM Gauge Models
====================================================================
Evaluates:
  1. XGBoost Residual Regressor (y = peak_level - danger_level)
  2. Baselines: Predict 0, Train Mean Excess, Ridge, LightGBM
  3. Temporal Holdout (Train <= 2017, Test 2018+) including Per-Gauge Mean
  4. Quantile Regression (Q10, Q50, Q90) & 80% Prediction Interval Coverage
  5. Calibrated Danger-Exceedance Classifier (PR-AUC, Brier Score, Recall@Precision 0.7)
  6. Bootstrap 95% Confidence Intervals by Resampling GAUGES

All metric tables report Train, Val, and Test side-by-side.
"""

import json
import logging
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import xgboost as xgb
import lightgbm as lgb
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    precision_recall_curve,
    auc,
    brier_score_loss,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("eval_gbm")

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "processed_v4"
MODELS_DIR = BASE_DIR / "saved_models"


def compute_metrics(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    err = np.abs(y_true - y_pred)
    mae = float(np.mean(err))
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    med_ae = float(np.median(err))
    p90_ae = float(np.percentile(err, 90))

    denom = np.sum((y_true - np.mean(y_true)) ** 2)
    nse = float(1.0 - np.sum((y_true - y_pred) ** 2) / denom) if denom > 1e-9 else float("-inf")

    # Kling-Gupta Efficiency (KGE)
    std_t = np.std(y_true)
    std_p = np.std(y_pred)
    mean_t = np.mean(y_true)
    mean_p = np.mean(y_pred)
    if std_t > 1e-9 and std_p > 1e-9 and abs(mean_t) > 1e-9:
        r = np.corrcoef(y_true, y_pred)[0, 1]
        alpha = std_p / std_t
        beta = mean_p / mean_t
        kge = float(1.0 - np.sqrt((r - 1.0) ** 2 + (alpha - 1.0) ** 2 + (beta - 1.0) ** 2))
    else:
        kge = float("-inf")

    return {
        "MAE": round(mae, 3),
        "RMSE": round(rmse, 3),
        "MedAE": round(med_ae, 3),
        "P90AE": round(p90_ae, 3),
        "NSE": round(nse, 3),
        "KGE": round(kge, 3),
    }


def bootstrap_gauge_ci(df_test, y_true, y_pred, metric_fn, n_boot=1000, seed=42):
    """Bootstrap 95% CI by resampling GAUGES (clusters), not individual events."""
    rng = np.random.default_rng(seed)
    unique_gauges = df_test["GaugeID"].unique()
    scores = []

    gauge_to_pos = {}
    for pos, gid in enumerate(df_test["GaugeID"].to_numpy()):
        if gid not in gauge_to_pos:
            gauge_to_pos[gid] = []
        gauge_to_pos[gid].append(pos)

    for _ in range(n_boot):
        sample_gauges = rng.choice(unique_gauges, size=len(unique_gauges), replace=True)
        sampled_pos = []
        for g in sample_gauges:
            sampled_pos.extend(gauge_to_pos[g])

        y_t_samp = y_true[sampled_pos]
        y_p_samp = y_pred[sampled_pos]
        scores.append(metric_fn(y_t_samp, y_p_samp))

    low = float(np.percentile(scores, 2.5))
    high = float(np.percentile(scores, 97.5))
    return round(low, 3), round(high, 3)


def evaluate_all():
    df = pd.read_csv(DATA_DIR / "events_tabular_v4.csv")
    with open(DATA_DIR / "feature_spec.json") as f:
        spec = json.load(f)
    feature_names = spec["features"]

    train_val_df = df[~df["is_test"]].copy().reset_index(drop=True)
    test_df = df[df["is_test"]].copy().reset_index(drop=True)

    # Within train_val, use a reproducible 80/20 gauge-grouped split for train/val reporting
    rng = np.random.default_rng(42)
    unique_tr_gauges = np.sort(train_val_df["GaugeID"].unique())
    perm = rng.permutation(unique_tr_gauges)
    n_val_g = int(0.2 * len(perm))
    val_gauges = set(perm[:n_val_g])

    tr_mask = ~train_val_df["GaugeID"].isin(val_gauges).to_numpy()
    va_mask = train_val_df["GaugeID"].isin(val_gauges).to_numpy()

    X_train = train_val_df.loc[tr_mask, feature_names].to_numpy(dtype=np.float32)
    y_train = train_val_df.loc[tr_mask, "residual"].to_numpy(dtype=np.float32)

    X_val = train_val_df.loc[va_mask, feature_names].to_numpy(dtype=np.float32)
    y_val = train_val_df.loc[va_mask, "residual"].to_numpy(dtype=np.float32)

    X_test = test_df[feature_names].to_numpy(dtype=np.float32)
    y_test = test_df["residual"].to_numpy(dtype=np.float32)

    logger.info("Splits: Train=%d events, Val=%d events, Test=%d events", len(y_train), len(y_val), len(y_test))

    # 1. Load models
    xgb_reg = xgb.XGBRegressor()
    xgb_reg.load_model(str(MODELS_DIR / "gbm_residual.json"))

    q10_model = lgb.Booster(model_file=str(MODELS_DIR / "gbm_q10.txt"))
    q50_model = lgb.Booster(model_file=str(MODELS_DIR / "gbm_q50.txt"))
    q90_model = lgb.Booster(model_file=str(MODELS_DIR / "gbm_q90.txt"))

    xgb_clf = xgb.XGBClassifier()
    xgb_clf.load_model(str(MODELS_DIR / "gbm_exceed.json"))
    calibrator = joblib.load(MODELS_DIR / "calibrator.pkl")

    # Fit Ridge baseline on Train only with Standard Scaler
    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_val_sc = scaler.transform(X_val)
    X_test_sc = scaler.transform(X_test)

    ridge = Ridge(alpha=100.0)
    ridge.fit(X_train_sc, y_train)

    train_mean_excess = float(np.mean(y_train))

    # Evaluate Residual Models
    models = {
        "Baseline (Predict 0)": {
            "train": np.zeros_like(y_train),
            "val": np.zeros_like(y_val),
            "test": np.zeros_like(y_test),
        },
        "Baseline (Train Mean)": {
            "train": np.full_like(y_train, train_mean_excess),
            "val": np.full_like(y_val, train_mean_excess),
            "test": np.full_like(y_test, train_mean_excess),
        },
        "Ridge Baseline": {
            "train": ridge.predict(X_train_sc),
            "val": ridge.predict(X_val_sc),
            "test": ridge.predict(X_test_sc),
        },
        "Tuned XGBoost": {
            "train": xgb_reg.predict(X_train),
            "val": xgb_reg.predict(X_val),
            "test": xgb_reg.predict(X_test),
        },
        "LightGBM Median (Q50)": {
            "train": q50_model.predict(X_train),
            "val": q50_model.predict(X_val),
            "test": q50_model.predict(X_test),
        },
    }

    report = {"residual_models": {}, "quantile_coverage": {}, "exceedance_classifier": {}, "temporal_holdout": {}}

    print("\n" + "=" * 95)
    print("RESIDUAL PREDICTION BENCHMARK (y = peak_level - danger_level, metres)")
    print("=" * 95)
    header = f"{'Model':<25} | {'Split':<6} | {'MAE (m)':<8} | {'RMSE (m)':<8} | {'MedAE':<8} | {'P90AE':<8} | {'NSE':<7} | {'KGE':<7} | {'Test MAE 95% CI':<18}"
    print(header)
    print("-" * 95)

    for name, preds in models.items():
        m_tr = compute_metrics(y_train, preds["train"])
        m_va = compute_metrics(y_val, preds["val"])
        m_te = compute_metrics(y_test, preds["test"])

        ci_low, ci_high = bootstrap_gauge_ci(
            test_df, y_test, preds["test"], lambda yt, yp: float(np.mean(np.abs(yt - yp)))
        )
        ci_str = f"[{ci_low:.2f}, {ci_high:.2f}]"

        report["residual_models"][name] = {
            "train": m_tr,
            "val": m_va,
            "test": m_te,
            "test_mae_95_ci": [ci_low, ci_high],
        }

        print(f"{name:<25} | {'Train':<6} | {m_tr['MAE']:<8} | {m_tr['RMSE']:<8} | {m_tr['MedAE']:<8} | {m_tr['P90AE']:<8} | {m_tr['NSE']:<7} | {m_tr['KGE']:<7} | {'-':<18}")
        print(f"{'':<25} | {'Val':<6} | {m_va['MAE']:<8} | {m_va['RMSE']:<8} | {m_va['MedAE']:<8} | {m_va['P90AE']:<8} | {m_va['NSE']:<7} | {m_va['KGE']:<7} | {'-':<18}")
        print(f"{'':<25} | {'Test':<6} | {m_te['MAE']:<8} | {m_te['RMSE']:<8} | {m_te['MedAE']:<8} | {m_te['P90AE']:<8} | {m_te['NSE']:<7} | {m_te['KGE']:<7} | {ci_str:<18}")
        print("-" * 95)

    # 2. Quantile interval coverage
    test_q10 = q10_model.predict(X_test)
    test_q90 = q90_model.predict(X_test)
    test_in_interval = (y_test >= test_q10) & (y_test <= test_q90)
    coverage = float(np.mean(test_in_interval)) * 100
    mean_width = float(np.mean(test_q90 - test_q10))

    report["quantile_coverage"] = {
        "nominal_coverage_pct": 80.0,
        "empirical_coverage_pct": round(coverage, 2),
        "mean_interval_width_m": round(mean_width, 3),
    }
    print(f"\n80% PREDICTION INTERVAL (Q10 to Q90):")
    print(f"  Empirical Coverage on Unseen Test Gauges: {coverage:.2f}% (Nominal: 80.0%)")
    print(f"  Mean Interval Width: {mean_width:.2f} m")

    # 3. Danger-Exceedance Classifier
    y_test_exceed = test_df["exceeds_danger"].astype(int).to_numpy()
    cal_probs = calibrator.predict_proba(X_test)[:, 1]

    precision, recall, _ = precision_recall_curve(y_test_exceed, cal_probs)
    pr_auc = float(auc(recall, precision))
    brier = float(brier_score_loss(y_test_exceed, cal_probs))

    # Recall at Precision >= 0.70
    valid_recalls = [r for p, r in zip(precision, recall) if p >= 0.70]
    rec_at_p70 = float(max(valid_recalls)) if valid_recalls else 0.0

    report["exceedance_classifier"] = {
        "pr_auc": round(pr_auc, 4),
        "brier_score": round(brier, 4),
        "recall_at_precision_0.70": round(rec_at_p70, 4),
    }
    print(f"\nDANGER EXCEEDANCE CLASSIFIER:")
    print(f"  PR-AUC: {pr_auc:.4f}")
    print(f"  Brier Score: {brier:.4f}")
    print(f"  Recall @ Precision >= 0.70: {rec_at_p70:.4f}")

    # 4. Temporal Holdout (<= 2017 vs 2018+)
    if "year" in df.columns:
        temp_tr = df[df["year"] <= 2017]
        temp_te = df[df["year"] > 2017]
        if len(temp_te) > 0:
            X_temp_tr = temp_tr[feature_names].to_numpy(dtype=np.float32)
            y_temp_tr = temp_tr["residual"].to_numpy(dtype=np.float32)
            X_temp_te = temp_te[feature_names].to_numpy(dtype=np.float32)
            y_temp_te = temp_te["residual"].to_numpy(dtype=np.float32)

            gauge_means = temp_tr.groupby("GaugeID")["residual"].mean().to_dict()
            global_temp_mean = float(y_temp_tr.mean())
            per_gauge_pred = temp_te["GaugeID"].map(gauge_means).fillna(global_temp_mean).to_numpy()

            temp_xgb = xgb.XGBRegressor(n_estimators=100, max_depth=4, learning_rate=0.05, random_state=42)
            temp_xgb.fit(X_temp_tr, y_temp_tr)
            temp_xgb_pred = temp_xgb.predict(X_temp_te)

            m_gauge_mean = compute_metrics(y_temp_te, per_gauge_pred)
            m_temp_xgb = compute_metrics(y_temp_te, temp_xgb_pred)

            report["temporal_holdout"] = {
                "per_gauge_mean": m_gauge_mean,
                "tuned_xgboost": m_temp_xgb,
            }
            print(f"\nTEMPORAL HOLDOUT (Train <= 2017 [{len(temp_tr)}], Test 2018+ [{len(temp_te)}]):")
            print(f"  Per-gauge train mean MAE: {m_gauge_mean['MAE']} m, RMSE: {m_gauge_mean['RMSE']} m")
            print(f"  Tuned XGBoost MAE:       {m_temp_xgb['MAE']} m, RMSE: {m_temp_xgb['RMSE']} m")

    out_file = MODELS_DIR / "eval_gbm_report.json"
    with open(out_file, "w") as f:
        json.dump(report, f, indent=2)
    logger.info("Saved eval report to %s", out_file)
    return report


if __name__ == "__main__":
    evaluate_all()
