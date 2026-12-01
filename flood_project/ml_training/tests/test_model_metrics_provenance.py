"""
test_model_metrics_provenance.py — Provenance Verification for model_metrics.json
===================================================================================
Enforces requirement D.3:
Fails if model_metrics.json contains a metric not produced by the evaluation scripts.
"""

import json
from pathlib import Path
import pytest

BASE_DIR = Path(__file__).resolve().parents[1]
MODELS_DIR = BASE_DIR / "saved_models"
FRONTEND_JSON = BASE_DIR / ".." / "frontend" / "src" / "data" / "model_metrics.json"


def test_model_metrics_exists_and_synced():
    assert FRONTEND_JSON.exists(), f"Missing {FRONTEND_JSON}"
    pub_json = BASE_DIR / ".." / "frontend" / "public" / "model_metrics.json"
    assert pub_json.exists(), f"Missing {pub_json}"

    with open(FRONTEND_JSON) as f1, open(pub_json) as f2:
        d1 = json.load(f1)
        d2 = json.load(f2)
    assert d1 == d2, "frontend/src/data/model_metrics.json and public/model_metrics.json are out of sync"


def test_metrics_match_eval_reports():
    with open(FRONTEND_JSON) as f:
        metrics = json.load(f)

    gbm_report_path = MODELS_DIR / "eval_gbm_report.json"
    cnn_report_path = MODELS_DIR / "cnn_v2_report.json"

    assert gbm_report_path.exists(), "eval_gbm_report.json missing"
    if not cnn_report_path.exists():
        pytest.skip(f"Gitignored retrained CNN evaluation report is missing: {cnn_report_path}")
    checkpoint = MODELS_DIR / "cnn_v2_best.keras"
    if not checkpoint.exists():
        pytest.skip(f"Gitignored CNN checkpoint is missing: {checkpoint}")

    with open(gbm_report_path) as f:
        gbm_eval = json.load(f)
    with open(cnn_report_path) as f:
        cnn_eval = json.load(f)

    # 1. Gauge Model Provenance
    gbm_active = metrics["active_models"]["gbm_gauge"]
    test_mae = gbm_active["metrics"]["test"]["mae"]
    expected_test_mae = gbm_eval["residual_models"]["Tuned XGBoost (L1 / AbsErr)"]["test"]["MAE"]
    assert test_mae == expected_test_mae, f"GBM test MAE {test_mae} != eval report {expected_test_mae}"

    p0_test_mae = gbm_active["baselines"]["predict_zero"]["test_mae"]
    expected_p0_mae = gbm_eval["residual_models"]["Predict 0 (Primary Baseline)"]["test"]["MAE"]
    assert p0_test_mae == expected_p0_mae, f"Predict 0 test MAE {p0_test_mae} != eval report {expected_p0_mae}"

    conf_cov = gbm_active["conformal_prediction_intervals"]["empirical_test_coverage_pct"]
    expected_conf_cov = gbm_eval["conformal_coverage"]["gauge_grouped_recalibration"]["event_coverage_pct"]
    assert conf_cov == expected_conf_cov, f"Conformal coverage {conf_cov} != eval report {expected_conf_cov}"

    clf_prauc = gbm_active["danger_exceedance_classifier"]["model_pr_auc"]
    expected_clf_prauc = gbm_eval["exceedance_classifier"]["pr_auc"]
    assert clf_prauc == expected_clf_prauc, f"Classifier PR-AUC {clf_prauc} != eval report {expected_clf_prauc}"

    # 2. CNN Model Provenance
    cnn_active = metrics["active_models"]["cnn_classifier"]
    cnn_test_f1 = cnn_active["metrics"]["test"]["f1"]
    expected_cnn_f1 = cnn_eval["per_seed"][0]["test_metrics"]["f1"]
    assert cnn_test_f1 == expected_cnn_f1, f"CNN test F1 {cnn_test_f1} != eval report {expected_cnn_f1}"

    cnn_bolivia_pr = cnn_active["metrics"]["bolivia_holdout"]["pr_auc"]
    expected_bolivia_pr = cnn_eval["headline_metric"]["metrics"]["pr_auc"]
    assert cnn_bolivia_pr == expected_bolivia_pr, f"CNN Bolivia PR-AUC {cnn_bolivia_pr} != eval report {expected_bolivia_pr}"

    # 3. Risk Model Provenance (must be flagged unvalidated with NO circular numbers)
    risk_active = metrics["active_models"]["learned_risk_score"]
    assert risk_active["is_validated"] is False
    assert risk_active["badge"].lower() == "unvalidated"
    assert "brier_score" not in risk_active, "Circular synthetic brier_score present in risk_score!"
    assert "roc_auc" not in risk_active, "Circular synthetic roc_auc present in risk_score!"
