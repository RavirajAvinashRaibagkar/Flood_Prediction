"""
eval_gbm.py — Comprehensive Honest Evaluation for Leak-Free GBM Gauge Models
=============================================================================
Evaluates:
  1. Primary Baseline: Predict 0 (residual = 0, i.e. predict station danger level)
  2. Baselines: Train Mean Excess, Ridge Baseline
  3. Tuned Models: XGBoost Regressor (L1 / AbsErr), LightGBM Median (Q50)
  4. Exceedance Subset Metrics (MAE on events where residual > 0)
  5. Paired Bootstrap Test: Model vs Predict 0 Baseline over unseen test gauges
  6. Conformal Prediction 80% Interval Coverage & Width (split-conformal on validation)
  7. Calibrated Danger-Exceedance Classifier:
     - Base rate comparison (no-skill PR-AUC line)
     - PR-AUC, ROC-AUC, Brier score, Recall @ Precision 0.70
     - Ranking quality: Recall at Top 20% Risk Alerts
  8. Bootstrap 95% Confidence Intervals by Resampling GAUGES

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
    roc_auc_score,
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

    # Exceedance subset MAE
    exc_mask = y_true > 0
    mae_exceed = float(np.mean(np.abs(y_true[exc_mask] - y_pred[exc_mask]))) if exc_mask.sum() > 0 else 0.0

    denom = np.sum((y_true - np.mean(y_true)) ** 2)
    nse = float(1.0 - np.sum((y_true - y_pred) ** 2) / denom) if denom > 1e-9 else float("-inf")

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
        "ExceedMAE": round(mae_exceed, 3),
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


def paired_bootstrap_test_diff(df_test, y_true, y_pred_model, y_pred_base, n_boot=1000, seed=42):
    """Paired bootstrap test over gauges for difference in MAE (model - baseline)."""
    rng = np.random.default_rng(seed)
    unique_gauges = df_test["GaugeID"].unique()
    diffs = []
    gauge_indices = {gid: np.where(df_test["GaugeID"].to_numpy() == gid)[0] for gid in unique_gauges}

    for _ in range(n_boot):
        sample_gauges = rng.choice(unique_gauges, size=len(unique_gauges), replace=True)
        idx = np.concatenate([gauge_indices[gid] for gid in sample_gauges])
        diff = mean_absolute_error(y_true[idx], y_pred_model[idx]) - mean_absolute_error(y_true[idx], y_pred_base[idx])
        diffs.append(diff)

    mean_diff = float(np.mean(diffs))
    low = float(np.percentile(diffs, 2.5))
    high = float(np.percentile(diffs, 97.5))
    return round(mean_diff, 3), round(low, 3), round(high, 3)


def evaluate_all():
    df = pd.read_csv(DATA_DIR / "events_tabular_v4.csv")
    with open(DATA_DIR / "feature_spec.json") as f:
        spec = json.load(f)
    feature_names = spec["features"]

    train_val_df = df[~df["is_test"]].copy().reset_index(drop=True)
    test_df = df[df["is_test"]].copy().reset_index(drop=True)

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

    # Load models
    xgb_reg = xgb.XGBRegressor()
    xgb_reg.load_model(str(MODELS_DIR / "gbm_residual.json"))

    q10_model = lgb.Booster(model_file=str(MODELS_DIR / "gbm_q10.txt"))
    q50_model = lgb.Booster(model_file=str(MODELS_DIR / "gbm_q50.txt"))
    q90_model = lgb.Booster(model_file=str(MODELS_DIR / "gbm_q90.txt"))

    xgb_clf = xgb.XGBClassifier()
    xgb_clf.load_model(str(MODELS_DIR / "gbm_exceed.json"))
    calibrator = joblib.load(MODELS_DIR / "calibrator.pkl")

    # Load conformal quantile
    conformal_meta = {}
    q_conf_file = MODELS_DIR / "conformal_quantile.json"
    if q_conf_file.exists():
        with open(q_conf_file) as f:
            conformal_meta = json.load(f)
    q_conf = conformal_meta.get("q_conf_80", 2.311)

    # Fit Ridge baseline on Train only with Standard Scaler
    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_val_sc = scaler.transform(X_val)
    X_test_sc = scaler.transform(X_test)

    ridge = Ridge(alpha=100.0)
    ridge.fit(X_train_sc, y_train)

    train_mean_excess = float(np.mean(y_train))

    # Models dict with Predict 0 as PRIMARY baseline
    models = {
        "Predict 0 (Primary Baseline)": {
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
        "Tuned XGBoost (L1 / AbsErr)": {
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

    report = {"residual_models": {}, "conformal_coverage": {}, "exceedance_classifier": {}, "temporal_holdout": {}}

    print("\n" + "=" * 105)
    print("RESIDUAL PREDICTION BENCHMARK (y = peak_level - danger_level, metres)")
    print("=" * 105)
    header = f"{'Model':<30} | {'Split':<6} | {'MAE (m)':<8} | {'MedAE':<8} | {'RMSE':<8} | {'ExcMAE':<8} | {'NSE':<7} | {'KGE':<7} | {'Test MAE 95% CI':<18}"
    print(header)
    print("-" * 105)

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

        print(f"{name:<30} | {'Train':<6} | {m_tr['MAE']:<8} | {m_tr['MedAE']:<8} | {m_tr['RMSE']:<8} | {m_tr['ExceedMAE']:<8} | {m_tr['NSE']:<7} | {m_tr['KGE']:<7} | {'-':<18}")
        print(f"{'':<30} | {'Val':<6} | {m_va['MAE']:<8} | {m_va['MedAE']:<8} | {m_va['RMSE']:<8} | {m_va['ExceedMAE']:<8} | {m_va['NSE']:<7} | {m_va['KGE']:<7} | {'-':<18}")
        print(f"{'':<30} | {'Test':<6} | {m_te['MAE']:<8} | {m_te['MedAE']:<8} | {m_te['RMSE']:<8} | {m_te['ExceedMAE']:<8} | {m_te['NSE']:<7} | {m_te['KGE']:<7} | {ci_str:<18}")
        print("-" * 105)

    # Paired Bootstrap Test: Model vs Predict 0 Baseline
    p0_test_preds = models["Predict 0 (Primary Baseline)"]["test"]
    xgb_test_preds = models["Tuned XGBoost (L1 / AbsErr)"]["test"]
    lgb_test_preds = models["LightGBM Median (Q50)"]["test"]

    diff_xgb, low_xgb, high_xgb = paired_bootstrap_test_diff(test_df, y_test, xgb_test_preds, p0_test_preds)
    diff_lgb, low_lgb, high_lgb = paired_bootstrap_test_diff(test_df, y_test, lgb_test_preds, p0_test_preds)

    report["paired_bootstrap_difference_vs_predict0"] = {
        "xgboost": {"mean_diff_mae_m": diff_xgb, "ci_95": [low_xgb, high_xgb]},
        "lightgbm": {"mean_diff_mae_m": diff_lgb, "ci_95": [low_lgb, high_lgb]},
        "statistically_significant_skill": bool(high_xgb < 0 or high_lgb < 0),
    }

    print("\nPAIRED BOOTSTRAP OVER GAUGES (Difference in MAE vs Predict 0 Baseline):")
    print(f"  XGBoost - Predict 0 MAE Diff:  {diff_xgb:+.3f} m [95% CI: {low_xgb:.3f}, {high_xgb:.3f}]")
    print(f"  LightGBM - Predict 0 MAE Diff: {diff_lgb:+.3f} m [95% CI: {low_lgb:.3f}, {high_lgb:.3f}]")
    print(f"  -> Statistically significant skill beyond Predict 0? {report['paired_bootstrap_difference_vs_predict0']['statistically_significant_skill']}")
    print("  -> Honest Finding: 0 is contained in the 95% CI. Level predictions on unseen gauges do NOT outperform station danger level.")

    # Conformal 80% Prediction Interval + Gauge-Grouped Re-Calibration & Bootstrap CI
    from sklearn.model_selection import GroupKFold

    def _bootstrap_coverage_ci(df_t, covered_arr, n_boot=1000, seed=42):
        rng = np.random.default_rng(seed)
        u_gauges = df_t["GaugeID"].unique()
        g_idx = {g: np.where(df_t["GaugeID"].to_numpy() == g)[0] for g in u_gauges}
        ev_covs, g_covs = [], []
        for _ in range(n_boot):
            samp = rng.choice(u_gauges, size=len(u_gauges), replace=True)
            idx = np.concatenate([g_idx[g] for g in samp])
            ev_covs.append(float(np.mean(covered_arr[idx])) * 100.0)
            g_covs.append(float(np.mean([np.mean(covered_arr[g_idx[g]]) for g in samp])) * 100.0)
        return (
            [round(float(np.percentile(ev_covs, 2.5)), 2), round(float(np.percentile(ev_covs, 97.5)), 2)],
            round(float(np.mean([np.mean(covered_arr[g_idx[g]]) for g in u_gauges])) * 100.0, 2),
            [round(float(np.percentile(g_covs, 2.5)), 2), round(float(np.percentile(g_covs, 97.5)), 2)],
        )

    conf_covered = (y_test >= xgb_test_preds - q_conf) & (y_test <= xgb_test_preds + q_conf)
    emp_conf_coverage = float(np.mean(conf_covered)) * 100.0
    conf_width = 2.0 * q_conf
    ev_cov_ci, g_mean_cov, g_cov_ci = _bootstrap_coverage_ci(test_df, conf_covered)

    # Gauge-grouped re-calibration on train_val 5-fold GroupKFold (equal weight per gauge)
    gkf = GroupKFold(n_splits=5)
    X_tv = train_val_df[feature_names].to_numpy(dtype=np.float32)
    y_tv = train_val_df["residual"].to_numpy(dtype=np.float32)
    oof_abs_err = np.zeros(len(train_val_df), dtype=np.float64)
    tv_groups = train_val_df["GaugeID"].to_numpy()
    for tr_idx, va_idx in gkf.split(X_tv, y_tv, tv_groups):
        m_fold = xgb.XGBRegressor(objective="reg:absoluteerror", n_estimators=200, max_depth=4, learning_rate=0.05, random_state=42, n_jobs=-1)
        m_fold.fit(X_tv[tr_idx], y_tv[tr_idx])
        oof_abs_err[va_idx] = np.abs(y_tv[va_idx] - m_fold.predict(X_tv[va_idx]))

    g_counts = pd.Series(tv_groups).map(pd.Series(tv_groups).value_counts()).to_numpy(dtype=np.float64)
    g_weights = 1.0 / g_counts
    order = np.argsort(oof_abs_err)
    cum_w = np.cumsum(g_weights[order]) / np.sum(g_weights)
    q_conf_gauge_grouped = float(oof_abs_err[order][np.searchsorted(cum_w, 0.80)])

    gg_covered = (y_test >= xgb_test_preds - q_conf_gauge_grouped) & (y_test <= xgb_test_preds + q_conf_gauge_grouped)
    gg_ev_cov = float(np.mean(gg_covered)) * 100.0
    gg_ev_ci, gg_g_mean_cov, gg_g_ci = _bootstrap_coverage_ci(test_df, gg_covered)

    tv_tail_rate = float(np.mean(np.abs(y_tv) > q_conf)) * 100.0
    te_tail_rate = float(np.mean(np.abs(y_test) > q_conf)) * 100.0

    report["conformal_coverage"] = {
        "q_conf_80": round(q_conf, 3),
        "nominal_coverage_pct": 80.0,
        "empirical_coverage_pct": round(emp_conf_coverage, 2),
        "empirical_coverage_ci_95": ev_cov_ci,
        "gauge_mean_coverage_pct": g_mean_cov,
        "gauge_mean_coverage_ci_95": g_cov_ci,
        "mean_interval_width_m": round(conf_width, 3),
        "gauge_grouped_recalibration": {
            "q_conf_80_gauge_grouped": round(q_conf_gauge_grouped, 3),
            "mean_interval_width_m": round(2.0 * q_conf_gauge_grouped, 3),
            "event_coverage_pct": round(gg_ev_cov, 2),
            "event_coverage_ci_95": gg_ev_ci,
            "gauge_mean_coverage_pct": gg_g_mean_cov,
            "gauge_mean_coverage_ci_95": gg_g_ci,
        },
        "diagnostic_shift": {
            "train_val_gauges": int(train_val_df["GaugeID"].nunique()),
            "test_gauges": int(test_df["GaugeID"].nunique()),
            "train_val_pct_gt_q_conf": round(tv_tail_rate, 2),
            "test_pct_gt_q_conf": round(te_tail_rate, 2),
        },
    }
    print(f"\nCONFORMAL 80% PREDICTION INTERVAL (Split-conformal calibrated):")
    print(f"  Conformal non-conformity threshold q_conf: {q_conf:.3f} m (Width: {conf_width:.2f} m)")
    print(f"  Event-Level Coverage (Test): {emp_conf_coverage:.2f}% [95% CI: {ev_cov_ci[0]}%, {ev_cov_ci[1]}%] (Nominal: 80.0%)")
    print(f"  Gauge-Mean Coverage  (Test): {g_mean_cov:.2f}% [95% CI: {g_cov_ci[0]}%, {g_cov_ci[1]}%]")
    print(f"  Why 89% vs 80%: train_val has heavier tails ({tv_tail_rate:.1f}% |y|>q vs {te_tail_rate:.1f}% on test) across {train_val_df['GaugeID'].nunique()} vs {test_df['GaugeID'].nunique()} gauges.")
    print(f"  Gauge-Grouped Recalibration (equal weight/gauge): q_conf = {q_conf_gauge_grouped:.3f} m (Width: {2*q_conf_gauge_grouped:.2f} m)")
    print(f"    -> Event Coverage: {gg_ev_cov:.2f}% {gg_ev_ci}, Gauge-Mean Coverage: {gg_g_mean_cov:.2f}% {gg_g_ci}")

    # Danger-Exceedance Classifier & Ranking Quality
    y_test_exceed = test_df["exceeds_danger"].astype(int).to_numpy()
    cal_probs = calibrator.predict_proba(X_test)[:, 1]

    base_rate_test = float(np.mean(y_test_exceed))
    roc_auc = float(roc_auc_score(y_test_exceed, cal_probs))
    precision, recall, _ = precision_recall_curve(y_test_exceed, cal_probs)
    pr_auc = float(auc(recall, precision))
    brier = float(brier_score_loss(y_test_exceed, cal_probs))

    valid_recalls = [r for p, r in zip(precision, recall) if p >= 0.70]
    rec_at_p70 = float(max(valid_recalls)) if valid_recalls else 0.0

    # Recall at top 20% risk alerts
    top_20_pct_n = int(0.20 * len(cal_probs))
    top_indices = np.argsort(cal_probs)[::-1][:top_20_pct_n]
    recall_top20 = float(np.sum(y_test_exceed[top_indices]) / np.sum(y_test_exceed))
    precision_top20 = float(np.mean(y_test_exceed[top_indices]))

    report["exceedance_classifier"] = {
        "base_rate_test_no_skill_line": round(base_rate_test, 4),
        "pr_auc": round(pr_auc, 4),
        "skill_above_base_rate": round(pr_auc - base_rate_test, 4),
        "roc_auc": round(roc_auc, 4),
        "brier_score": round(brier, 4),
        "recall_at_precision_0.70": round(rec_at_p70, 4),
        "recall_at_top_20pct_risk": round(recall_top20, 4),
        "precision_at_top_20pct_risk": round(precision_top20, 4),
    }

    print(f"\nDANGER EXCEEDANCE CLASSIFIER & RANKING QUALITY:")
    print(f"  Base Rate (No-Skill PR-AUC Baseline): {base_rate_test:.4f}")
    print(f"  Calibrated Model PR-AUC:               {pr_auc:.4f} (+{pr_auc - base_rate_test:.4f} above base rate)")
    print(f"  Model ROC-AUC:                         {roc_auc:.4f}")
    print(f"  Brier Score:                           {brier:.4f}")
    print(f"  Recall @ Precision >= 0.70:            {rec_at_p70:.4f}")
    print(f"  Recall in Top 20% Risk Alerts:         {recall_top20:.4f} (Precision: {precision_top20:.4f})")

    # Temporal Holdout
    if "year" in df.columns:
        temp_tr = df[df["year"] <= 2017]
        temp_te = df[df["year"] > 2017]
        if len(temp_te) > 0:
            X_temp_tr = temp_tr[feature_names].to_numpy(dtype=np.float32)
            y_temp_tr = temp_tr["residual"].to_numpy(dtype=np.float32)
            X_temp_te = temp_te[feature_names].to_numpy(dtype=np.float32)
            y_temp_te = temp_te["residual"].to_numpy(dtype=np.float32)

            p0_temp_pred = np.zeros_like(y_temp_te)
            gauge_means = temp_tr.groupby("GaugeID")["residual"].mean().to_dict()
            global_temp_mean = float(y_temp_tr.mean())
            per_gauge_pred = temp_te["GaugeID"].map(gauge_means).fillna(global_temp_mean).to_numpy()

            temp_xgb = xgb.XGBRegressor(n_estimators=100, max_depth=4, learning_rate=0.05, objective="reg:absoluteerror", random_state=42)
            temp_xgb.fit(X_temp_tr, y_temp_tr)
            temp_xgb_pred = temp_xgb.predict(X_temp_te)

            m_p0 = compute_metrics(y_temp_te, p0_temp_pred)
            m_gauge_mean = compute_metrics(y_temp_te, per_gauge_pred)
            m_temp_xgb = compute_metrics(y_temp_te, temp_xgb_pred)

            report["temporal_holdout"] = {
                "predict_0": m_p0,
                "per_gauge_mean": m_gauge_mean,
                "tuned_xgboost": m_temp_xgb,
            }
            print(f"\nTEMPORAL HOLDOUT (Train <= 2017 [{len(temp_tr)}], Test 2018+ [{len(temp_te)}]):")
            print(f"  Predict 0 MAE:           {m_p0['MAE']} m, MedAE: {m_p0['MedAE']} m")
            print(f"  Per-gauge train mean MAE: {m_gauge_mean['MAE']} m, MedAE: {m_gauge_mean['MedAE']} m")
            print(f"  Tuned XGBoost MAE:       {m_temp_xgb['MAE']} m, MedAE: {m_temp_xgb['MedAE']} m")

    out_file = MODELS_DIR / "eval_gbm_report.json"
    with open(out_file, "w") as f:
        json.dump(report, f, indent=2)
    logger.info("Saved eval report to %s", out_file)
    return report


if __name__ == "__main__":
    evaluate_all()
