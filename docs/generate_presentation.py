"""
generate_presentation.py — Generates FloodSentinel_AI_Presentation.pptx
directly from flood_project/frontend/src/data/model_metrics.json.
"""

import json
from pathlib import Path
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor

ROOT = Path(__file__).resolve().parents[1]
METRICS_PATH = ROOT / "flood_project" / "frontend" / "src" / "data" / "model_metrics.json"
SHAP_IMG = ROOT / "flood_project" / "ml_training" / "saved_models" / "gbm_shap.png"
DASH_IMG = ROOT / "docs" / "screenshots" / "dashboard.png"
MODELS_IMG = ROOT / "docs" / "screenshots" / "ai_models_desktop.png"
OUT_PPTX = ROOT / "docs" / "FloodSentinel_AI_Presentation.pptx"

BG_DARK = RGBColor(10, 14, 26)
TEXT_LIGHT = RGBColor(226, 232, 240)
TEXT_MUTED = RGBColor(148, 163, 184)
ACCENT_CYAN = RGBColor(6, 182, 212)
ACCENT_AMBER = RGBColor(245, 158, 11)


def _style_slide(slide, title_text, subtitle_text=""):
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = BG_DARK

    title_box = slide.shapes.add_textbox(Inches(0.6), Inches(0.4), Inches(12.1), Inches(0.75))
    tf = title_box.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = title_text
    p.font.size = Pt(28)
    p.font.bold = True
    p.font.color.rgb = ACCENT_CYAN

    if subtitle_text:
        p2 = tf.add_paragraph()
        p2.text = subtitle_text
        p2.font.size = Pt(14)
        p2.font.color.rgb = TEXT_MUTED


def _add_bullets(slide, items, top=1.4, left=0.6, width=12.1, height=5.5, font_size=16):
    box = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = box.text_frame
    tf.word_wrap = True
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = f"•  {item}"
        p.font.size = Pt(font_size)
        p.font.color.rgb = TEXT_LIGHT
        p.space_after = Pt(10)


def build():
    with open(METRICS_PATH) as f:
        mm = json.load(f)

    gbm = mm["active_models"]["gbm_gauge"]
    cnn = mm["active_models"]["cnn_classifier"]
    risk = mm["active_models"]["learned_risk_score"]
    conf = gbm["conformal_prediction_intervals"]
    clf = gbm["danger_exceedance_classifier"]
    p0 = gbm["baselines"]["predict_zero"]

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # 1. Title
    s1 = prs.slides.add_slide(blank)
    _style_slide(
        s1,
        "FloodSentinel AI — Honest Hydro-Meteorological Early Warning",
        f"Pipeline {mm['pipeline_version']} | Audited {mm['updated_at']}",
    )
    _add_bullets(s1, [
        "End-to-end flood risk, satellite SAR classification, and evacuation routing platform.",
        "Leak-free ML stack: XGBoost + Gauge-Grouped Split-Conformal + MobileNetV2 (cnn_v2_best.keras).",
        "Strict split hygiene: zero gauge or chip leakage; all metrics sourced from model_metrics.json.",
        "Archived legacy models with known flaws: FloodLSTM-v3 (rating-curve leak) and U-Net (0.28 IoU).",
    ], top=2.0, font_size=18)

    # 2. Honest ML Audit
    s2 = prs.slides.add_slide(blank)
    _style_slide(s2, "Honest ML Audit: What We Fixed", "Retiring leaky, uncalibrated, and circular claims")
    _add_bullets(s2, [
        "Removed peak_discharge_cumec leakage from tabular gauge models (retired R² = 0.9977 LSTM).",
        "Archived U-Net segmentation (Test IoU 0.28; EMA 0.9999 left ~82% weights near init).",
        "Made Predict 0 (crests at danger level) the primary gauge baseline instead of train-mean excess.",
        "Removed circular synthetic risk metrics (Brier 0.0099 / AUC 0.9987); badged Risk Model as Unvalidated.",
        "Unified CNN evaluation on production cnn_v2_best.keras (128x128) and archived stale benchmark JSONs.",
    ])

    # 3. Gauge Model Stage Reality
    s3 = prs.slides.add_slide(blank)
    _style_slide(s3, "River Gauge Residual Model (36 Leak-Free Features)", gbm["presentation"])
    _add_bullets(s3, [
        f"Primary Baseline (Predict 0): Train {p0['train_mae']} m | Val {p0['val_mae']} m | Test {p0['test_mae']} m (MedAE {p0['test_med_ae']} m).",
        f"Tuned XGBoost (L1): Train {gbm['metrics']['train']['mae']} m | Val {gbm['metrics']['val']['mae']} m | Test {gbm['metrics']['test']['mae']} m (95% CI: {gbm['metrics']['test']['ci_95']}).",
        f"LightGBM Q50: Test MAE {gbm['baselines']['lightgbm_q50']['test_mae']} m (MedAE {gbm['baselines']['lightgbm_q50']['test_med_ae']} m).",
        f"Paired Gauge-Bootstrap vs Predict 0: {gbm['paired_bootstrap_test_vs_predict0']['xgboost_difference_mae_m']} m (CI {gbm['paired_bootstrap_test_vs_predict0']['xgboost_ci_95']} spans zero).",
        "Conclusion: Continuous stage on unseen gauges is presented as danger-level baseline + calibrated uncertainty.",
    ])

    # 4. Danger Exceedance & Gauge-Grouped Conformal Intervals
    s4 = prs.slides.add_slide(blank)
    _style_slide(s4, "Where Gauge ML Has Skill & Conformal Calibration", "Exceedance ranking + ±2.516 m gauge-grouped intervals")
    _add_bullets(s4, [
        f"Danger Exceedance PR-AUC: {clf['model_pr_auc']} vs. Test Base Rate {clf['base_rate_test_no_skill_line']} (+{clf['skill_above_base_rate']} skill).",
        f"ROC-AUC: {clf['model_roc_auc']} | Brier Score: {clf['brier_score']} | Top 20% Risk Alert Precision: {clf['precision_at_top_20pct_risk']*100:.1f}%.",
        f"Shipped Interval ({conf['method']}): ±{conf['q_conf_80_m']} m (width {conf['mean_interval_width_m']} m).",
        f"Gauge-Mean Test Coverage: {conf['gauge_mean_coverage_pct']}% {conf['gauge_mean_coverage_ci_95']} (vs 77.4% for event-pooled ±1.882 m).",
        f"Event-Level Test Coverage: {conf['empirical_test_coverage_pct']}% {conf['empirical_coverage_ci_95']} (Target: 80%).",
    ], width=7.0)
    if SHAP_IMG.exists():
        s4.shapes.add_picture(str(SHAP_IMG), Inches(7.7), Inches(1.5), width=Inches(5.1))

    # 5. Satellite CNN Classifier
    s5 = prs.slides.add_slide(blank)
    _style_slide(s5, "Satellite Flood Classifier (cnn_v2_best.keras)", f"T = {cnn['temperature']}, threshold = {cnn['optimal_threshold']} on calibrated val probs")
    te = cnn["metrics"]["test"]
    bo = cnn["metrics"]["bolivia_holdout"]
    te_ci = cnn["chip_bootstrap_ci_95"]["test"]
    bo_ci = cnn["chip_bootstrap_ci_95"]["bolivia"]
    sp = cnn["event_spread_summary"]
    _add_bullets(s5, [
        f"Test (88 chips with patches / 90 CSV, 814 patches): Acc {te['accuracy']*100:.2f}% {te_ci['accuracy_ci_95']}, F1 {te['f1']} {te_ci['f1_ci_95']}, PR-AUC {te['pr_auc']} {te_ci['pr_auc_ci_95']}.",
        f"Bolivia Holdout (15 chips, 132 patches): Acc {bo['accuracy']*100:.2f}% {bo_ci['accuracy_ci_95']}, F1 {bo['f1']} {bo_ci['f1_ci_95']}, PR-AUC {bo['pr_auc']} {bo_ci['pr_auc_ci_95']}.",
        f"11-Event Leave-One-Event-Out Spread: Acc [{sp['accuracy_spread']['min']}, {sp['accuracy_spread']['max']}], PR-AUC [{sp['pr_auc_spread']['min']}, {sp['pr_auc_spread']['max']}].",
        "Threshold Transfer: Oracle thresholds span 0.26–0.72; small-subset per-event calibration hurts F1 on 7 of 11 events.",
    ])

    # 6. Risk Model & Evacuation Routing
    s6 = prs.slides.add_slide(blank)
    _style_slide(s6, "Composite Risk Score & Evacuation Routing", f"Risk Badge: {risk['badge']} | Live Pune Verification")
    _add_bullets(s6, [
        f"Composite Risk Status: {risk['status']} (INDOFLOODS is event-only; no daily non-event negatives).",
        "Graceful Degradation: Timeout, empty data, and HTTP 429 rate limits return degraded-but-valid score + lower confidence_score.",
        "Evacuation Routing: OSRM alternatives + Shapely flood-zone overlap + current regional risk_score; tested on 3 Pune scenarios + NoRoute.",
        "Real Pune Verification (docs/sample_response.json): /api/predict/timeseries -> 10.794 m, 80% CI [8.278, 13.310] m (±2.516 m), P(exceed)=0.3816.",
    ])

    # 7. UI Screenshots
    s7 = prs.slides.add_slide(blank)
    _style_slide(s7, "Operational Dashboard & AI Audit UI", "React + Leaflet + Recharts reading directly from model_metrics.json")
    if DASH_IMG.exists():
        s7.shapes.add_picture(str(DASH_IMG), Inches(0.6), Inches(1.5), width=Inches(5.9))
    if MODELS_IMG.exists():
        s7.shapes.add_picture(str(MODELS_IMG), Inches(6.8), Inches(1.5), width=Inches(5.9))

    # 8. Known Limitations
    s8 = prs.slides.add_slide(blank)
    _style_slide(s8, "Known Limitations & Next Steps", "Transparent operational boundaries")
    _add_bullets(s8, mm["known_limitations"])

    prs.save(str(OUT_PPTX))
    print(f"Saved presentation -> {OUT_PPTX}")


if __name__ == "__main__":
    build()
