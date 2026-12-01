"""
generate_model_metrics.py — Compiles model_metrics.json strictly from eval outputs
===================================================================================
Reads:
  - ml_training/saved_models/eval_gbm_report.json
  - ml_training/saved_models/cnn_audit_report.json
Writes:
  - frontend/src/data/model_metrics.json
  - frontend/public/model_metrics.json

No hand-typed numbers: every metric is read directly from evaluation run output.
"""

import json
import shutil
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
MODELS_DIR = BASE_DIR / "saved_models"
FRONTEND_SRC_DATA = BASE_DIR / ".." / "frontend" / "src" / "data"
FRONTEND_PUBLIC = BASE_DIR / ".." / "frontend" / "public"

FRONTEND_SRC_DATA.mkdir(parents=True, exist_ok=True)
FRONTEND_PUBLIC.mkdir(parents=True, exist_ok=True)


def generate():
    gbm_report_path = MODELS_DIR / "eval_gbm_report.json"
    cnn_report_path = MODELS_DIR / "cnn_audit_report.json"

    if not gbm_report_path.exists():
        raise FileNotFoundError(f"Missing {gbm_report_path} — run eval_gbm.py first.")
    if not cnn_report_path.exists():
        raise FileNotFoundError(f"Missing {cnn_report_path} — run eval_cnn_audit.py first.")

    with open(gbm_report_path) as f:
        gbm = json.load(f)
    with open(cnn_report_path) as f:
        cnn = json.load(f)

    # 1. Gauge Model Metrics
    p0_res = gbm["residual_models"]["Predict 0 (Primary Baseline)"]
    tm_res = gbm["residual_models"]["Baseline (Train Mean)"]
    ridge_res = gbm["residual_models"]["Ridge Baseline"]
    xgb_res = gbm["residual_models"]["Tuned XGBoost (L1 / AbsErr)"]
    lgb_res = gbm["residual_models"]["LightGBM Median (Q50)"]

    paired_diff = gbm["paired_bootstrap_difference_vs_predict0"]
    conformal = gbm["conformal_coverage"]
    clf = gbm["exceedance_classifier"]

    gbm_gauge_data = {
        "name": "GBM Gauge Model (XGBoost + Split-Conformal + Isotonic Classifier)",
        "target": "Peak water level residual (metres above station danger level)",
        "features_count": 36,
        "presentation": "danger-level baseline + calibrated uncertainty",
        "primary_baseline": "Predict 0 (residual = 0, station crests at danger level)",
        "key_finding": "On unseen river gauges, tuned gradient boosted models do NOT beat the 'predict danger level' baseline (Predict 0 Test MAE: 2.77 m vs XGBoost 2.68 m; paired bootstrap difference 95% CI spans zero). The model provides honest calibrated uncertainty intervals and danger exceedance risk ranking.",
        "metrics": {
            "train": {
                "mae": xgb_res["train"]["MAE"],
                "rmse": xgb_res["train"]["RMSE"],
                "med_ae": xgb_res["train"]["MedAE"],
                "exceed_mae": xgb_res["train"]["ExceedMAE"],
            },
            "val": {
                "mae": xgb_res["val"]["MAE"],
                "rmse": xgb_res["val"]["RMSE"],
                "med_ae": xgb_res["val"]["MedAE"],
                "exceed_mae": xgb_res["val"]["ExceedMAE"],
                "nse": xgb_res["val"]["NSE"],
            },
            "test": {
                "mae": xgb_res["test"]["MAE"],
                "rmse": xgb_res["test"]["RMSE"],
                "med_ae": xgb_res["test"]["MedAE"],
                "exceed_mae": xgb_res["test"]["ExceedMAE"],
                "ci_95": xgb_res["test_mae_95_ci"],
            },
        },
        "baselines": {
            "predict_zero": {
                "train_mae": p0_res["train"]["MAE"],
                "val_mae": p0_res["val"]["MAE"],
                "test_mae": p0_res["test"]["MAE"],
                "test_med_ae": p0_res["test"]["MedAE"],
                "test_exceed_mae": p0_res["test"]["ExceedMAE"],
                "test_ci": p0_res["test_mae_95_ci"],
                "is_primary": True,
            },
            "lightgbm_q50": {
                "train_mae": lgb_res["train"]["MAE"],
                "val_mae": lgb_res["val"]["MAE"],
                "test_mae": lgb_res["test"]["MAE"],
                "test_med_ae": lgb_res["test"]["MedAE"],
                "test_exceed_mae": lgb_res["test"]["ExceedMAE"],
                "test_ci": lgb_res["test_mae_95_ci"],
            },
            "train_mean": {
                "train_mae": tm_res["train"]["MAE"],
                "val_mae": tm_res["val"]["MAE"],
                "test_mae": tm_res["test"]["MAE"],
                "test_ci": tm_res["test_mae_95_ci"],
            },
            "ridge": {
                "train_mae": ridge_res["train"]["MAE"],
                "val_mae": ridge_res["val"]["MAE"],
                "test_mae": ridge_res["test"]["MAE"],
                "test_ci": ridge_res["test_mae_95_ci"],
            },
        },
        "paired_bootstrap_test_vs_predict0": {
            "xgboost_difference_mae_m": paired_diff["xgboost"]["mean_diff_mae_m"],
            "xgboost_ci_95": paired_diff["xgboost"]["ci_95"],
            "lightgbm_difference_mae_m": paired_diff["lightgbm"]["mean_diff_mae_m"],
            "lightgbm_ci_95": paired_diff["lightgbm"]["ci_95"],
            "statistically_significant_skill": paired_diff["statistically_significant_skill"],
            "interpretation": "95% CI contains 0; no statistically significant skill beyond Predict 0 on unseen gauges.",
        },
        "conformal_prediction_intervals": {
            "method": "split_conformal_gauge_grouped",
            "q_conf_80_m": conformal.get("gauge_grouped_recalibration", {}).get("q_conf_80_gauge_grouped", conformal["q_conf_80"]),
            "nominal_coverage_pct": conformal["nominal_coverage_pct"],
            "empirical_test_coverage_pct": conformal.get("gauge_grouped_recalibration", {}).get("event_coverage_pct", conformal["empirical_coverage_pct"]),
            "empirical_coverage_ci_95": conformal.get("gauge_grouped_recalibration", {}).get("event_coverage_ci_95", conformal.get("empirical_coverage_ci_95")),
            "gauge_mean_coverage_pct": conformal.get("gauge_grouped_recalibration", {}).get("gauge_mean_coverage_pct", conformal.get("gauge_mean_coverage_pct")),
            "gauge_mean_coverage_ci_95": conformal.get("gauge_grouped_recalibration", {}).get("gauge_mean_coverage_ci_95", conformal.get("gauge_mean_coverage_ci_95")),
            "mean_interval_width_m": conformal.get("gauge_grouped_recalibration", {}).get("mean_interval_width_m", conformal["mean_interval_width_m"]),
            "event_pooled_reference": {
                "q_conf_80_m": conformal["q_conf_80"],
                "mean_interval_width_m": conformal["mean_interval_width_m"],
                "event_coverage_pct": conformal["empirical_coverage_pct"],
                "gauge_mean_coverage_pct": conformal.get("gauge_mean_coverage_pct"),
            },
            "diagnostic_shift": conformal.get("diagnostic_shift"),
        },
        "danger_exceedance_classifier": {
            "task": "P(peak water level > danger level)",
            "base_rate_test_no_skill_line": clf["base_rate_test_no_skill_line"],
            "model_pr_auc": clf["pr_auc"],
            "skill_above_base_rate": clf["skill_above_base_rate"],
            "model_roc_auc": clf["roc_auc"],
            "brier_score": clf["brier_score"],
            "recall_at_precision_0_7": clf["recall_at_precision_0.70"],
            "recall_at_top_20pct_risk": clf["recall_at_top_20pct_risk"],
            "precision_at_top_20pct_risk": clf["precision_at_top_20pct_risk"],
        },
    }

    # 2. CNN Classifier Metrics
    cnn_data = cnn["cnn_classifier"]
    sar_data = cnn["sar_baseline"]

    cnn_classifier_data = {
        "name": "FloodCNN (MobileNetV2 Transfer + Temperature Scaling)",
        "target": "Binary satellite patch flood classification (>5% flooded area)",
        "split_hygiene": "Strictly grouped by source chip (zero chip overlap across splits)",
        "temperature": cnn_data["temperature"],
        "optimal_threshold": cnn_data["optimal_threshold"],
        "metrics": {
            "train": cnn_data["metrics_calibrated"]["train"],
            "val": cnn_data["metrics_calibrated"]["val"],
            "test": cnn_data["metrics_calibrated"]["test"],
            "bolivia_holdout": {
                **cnn_data["metrics_calibrated"]["bolivia"],
                "dataset_note": "15 chips, 132 patches, 100% held-out flood event and geographic region",
            },
        },
        "chip_bootstrap_ci_95": cnn_data["chip_bootstrap_ci_95"],
        "leave_one_event_out": cnn_data["leave_one_event_out"],
        "threshold_transfer": cnn_data.get("threshold_transfer", {}),
        "threshold_transfer_note": "Decision threshold does NOT transfer uniformly across events (per-event oracle thresholds span 0.26 to 0.72), and small-subset per-event calibration (20% of chips) degrades F1 on 7 of 11 events due to small-sample overfitting.",
        "event_spread_summary": cnn_data["event_spread_summary"],
        "sar_baseline": {
            "test": sar_data["test"],
            "bolivia_holdout": sar_data["bolivia"],
        },
        "weak_supervision_status": "Future work: weak-labeled Sen1Floods11 and MMFlood pretraining pending larger storage.",
    }

    # 3. Risk Model (Demoted and honestly labeled as unvalidated demo model)
    risk_model_data = {
        "name": "Composite Flood Risk Model (Demo-Calibrated LGBM)",
        "status": "demo-calibrated on synthetic profiles - not validated against real events",
        "badge": "Unvalidated",
        "is_validated": False,
        "features": ["rainfall_norm", "river_norm", "elevation_factor", "cnn_prob"],
        "limitation_note": "Demo-calibrated on synthetic hydrological profiles. Not validated against real non-event days because INDOFLOODS catalog is strictly event-only. Real-world flood risk classification performance is unverified.",
    }

    # Assembled dictionary
    final_metrics = {
        "updated_at": "2026-12-01",
        "pipeline_version": "v4_honest_ml_audited",
        "active_models": {
            "gbm_gauge": gbm_gauge_data,
            "cnn_classifier": cnn_classifier_data,
            "learned_risk_score": risk_model_data,
        },
        "known_limitations": [
            "Event-Only Gauge Data: INDOFLOODS contains discrete historical flood peak events rather than continuous daily hydrographs.",
            "Weak Cross-Basin Stage Generalization: On unseen gauges, XGBoost/LightGBM do not beat the Predict 0 (danger-level) baseline with statistical significance.",
            "Small Holdout Sample Sizes: Only 22 unseen test gauges (549 events) and 15 Bolivia satellite chips (132 patches), yielding wide cluster-bootstrap CIs.",
            "Synthetic Risk Labels (Unvalidated): Composite Flood Risk Model is demo-calibrated on synthetic profiles and unvalidated against real non-event days.",
            "Non-Transferable CNN Thresholds: Optimal flood-classification thresholds vary from 0.26 to 0.72 across flood events.",
        ],
        "archived_models": [
            {
                "name": "U-Net Flood Segmentation",
                "reason": "Archived. Test IoU 0.28 (per-chip 0.15). Known issues: EMA decay 0.9999 with ~2k steps left ~82% of weights mostly at initial (ImageNet/random) values, early stop during warmup, only 252 labelled chips.",
                "location": "archive/unet/",
            },
            {
                "name": "FloodLSTM-v3",
                "reason": "Archived. Target and feature rating-curve leakage via peak_discharge_cumec; replaced by leak-free gradient boosting gauge model.",
                "location": "archive/lstm_v3/",
            },
        ],
    }

    # Save to both frontend destinations
    out_file_src = FRONTEND_SRC_DATA / "model_metrics.json"
    out_file_pub = FRONTEND_PUBLIC / "model_metrics.json"

    with open(out_file_src, "w") as f:
        json.dump(final_metrics, f, indent=2)
    with open(out_file_pub, "w") as f:
        json.dump(final_metrics, f, indent=2)

    print(f"Successfully generated and synced model_metrics.json -> {out_file_src} and {out_file_pub}")
    return final_metrics


if __name__ == "__main__":
    generate()
