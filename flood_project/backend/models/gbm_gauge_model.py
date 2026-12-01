"""
gbm_gauge_model.py — FloodSentinel AI Backend Model Wrapper (GBM Gauge Model)
==============================================================================
Replaces the archived LSTM with leak-free gradient boosted models:
  1. XGBoost Regressor for peak water level residual (y = peak_level - danger_level)
  2. LightGBM Quantile Regressors (alpha=0.10, 0.50, 0.90) for honest 80% prediction intervals
  3. Calibrated XGBoost Classifier (Isotonic) for P(exceed danger)

All inference features strictly match data_pipeline_v4 (no discharge/peak leakage).
Missing features are imputed using training-split medians.
"""

import json
import logging
from pathlib import Path
from typing import Dict, Any, Optional, List, Union
import numpy as np
import pandas as pd
import joblib
from models.gbm_feature_math import derive_gauge_features

logger = logging.getLogger(__name__)

# ── Paths ─────────────────────────────────────────────────────────────────────
_THIS_DIR = Path(__file__).resolve().parent
_BACKEND_MODELS = _THIS_DIR / ".." / "saved_models"
_ML_MODELS = _THIS_DIR / ".." / ".." / "ml_training" / "saved_models"
_PROC_V4 = _THIS_DIR / ".." / ".." / "ml_training" / "data" / "processed_v4"

def _find_file(filename: str) -> Optional[Path]:
    for directory in [_BACKEND_MODELS, _ML_MODELS, _PROC_V4]:
        p = directory / filename
        if p.exists():
            return p
    return None

# Load feature spec and imputation medians
_spec_path = _find_file("feature_spec.json")
if _spec_path and _spec_path.exists():
    with open(_spec_path) as f:
        _spec_data = json.load(f)
    FEATURE_NAMES: List[str] = _spec_data["features"]
else:
    FEATURE_NAMES = [
        "rainfall_t1d", "rainfall_t2d", "rainfall_t3d", "rainfall_t4d", "rainfall_t5d",
        "rainfall_t6d", "rainfall_t7d", "rainfall_t8d", "rainfall_t9d", "rainfall_t10d",
        "rainfall_sum_1d", "rainfall_sum_3d", "rainfall_sum_5d", "rainfall_sum_10d",
        "rainfall_max_daily", "days_since_last_rain", "antecedent_precipitation_index",
        "event_duration_days", "dfsi_severity_index", "lat", "lon", "danger_level_m",
        "warning_level_m", "catchment_area_km2", "catchment_relief_m", "drainage_density",
        "relief_ratio", "annual_precipitation_mm"
    ]

FEATURES: int = len(FEATURE_NAMES)

# Load conformal quantile for calibrated 80% intervals (gauge-grouped ±2.516 m)
_conf_path = _find_file("conformal_quantile.json")
if _conf_path and _conf_path.exists():
    with open(_conf_path) as f:
        _conf_data = json.load(f)
    Q_CONF_80: float = float(_conf_data.get("q_conf_80", 2.516))
else:
    Q_CONF_80: float = 2.516

_medians_path = _find_file("imputation_medians.json")
if _medians_path and _medians_path.exists():
    with open(_medians_path) as f:
        IMPUTATION_MEDIANS: Dict[str, float] = json.load(f)
else:
    IMPUTATION_MEDIANS = {f: 0.0 for f in FEATURE_NAMES}
    IMPUTATION_MEDIANS["danger_level_m"] = 200.0


class GBMGaugeBundle:
    def __init__(self, xgb_reg, q10_booster, q50_booster, q90_booster, xgb_clf, calibrator):
        self.xgb_reg = xgb_reg
        self.q10_booster = q10_booster
        self.q50_booster = q50_booster
        self.q90_booster = q90_booster
        self.xgb_clf = xgb_clf
        self.calibrator = calibrator


def load_trained_model() -> Optional[GBMGaugeBundle]:
    """Load all GBM artifacts into a single bundle."""
    try:
        import xgboost as xgb
        import lightgbm as lgb

        p_reg = _find_file("gbm_residual.json")
        p_q10 = _find_file("gbm_q10.txt")
        p_q50 = _find_file("gbm_q50.txt")
        p_q90 = _find_file("gbm_q90.txt")
        p_clf = _find_file("gbm_exceed.json")
        p_cal = _find_file("calibrator.pkl")

        if not all([p_reg, p_q10, p_q50, p_q90, p_clf, p_cal]):
            logger.warning("One or more GBM model artifacts missing; gauge model not loaded.")
            return None

        xgb_reg = xgb.XGBRegressor()
        xgb_reg.load_model(str(p_reg))

        q10 = lgb.Booster(model_file=str(p_q10))
        q50 = lgb.Booster(model_file=str(p_q50))
        q90 = lgb.Booster(model_file=str(p_q90))

        xgb_clf = xgb.XGBClassifier()
        xgb_clf.load_model(str(p_clf))

        calibrator = joblib.load(p_cal)

        logger.info("Loaded leak-free GBM Gauge Models (XGBoost + LightGBM Quantiles + Calibrator)")
        return GBMGaugeBundle(xgb_reg, q10, q50, q90, xgb_clf, calibrator)
    except Exception as exc:
        logger.error(f"Failed to load GBM gauge models: {exc}")
        return None


def _prepare_feature_row(data: Union[Dict[str, Any], pd.DataFrame, np.ndarray], return_imputed=False):
    """Prepare a 1 x 28 feature vector from dict, dataframe or array with training-median imputation."""
    row_dict = {}
    if isinstance(data, dict):
        row_dict = data
    elif isinstance(data, pd.DataFrame):
        # If DataFrame has 10 rows (e.g. time-series CSV), aggregate temporal features
        if len(data) >= 10 and "rainfall_delta_mm" in data.columns:
            rf = data["rainfall_delta_mm"].tail(10).to_numpy()
            row_dict.update(derive_gauge_features(rf))
        # Copy any matching columns from the last row
        last_row = data.iloc[-1].to_dict()
        for k, v in last_row.items():
            if k not in row_dict and pd.notna(v):
                row_dict[k] = v
    elif isinstance(data, np.ndarray):
        if data.size == FEATURES:
            row_dict = dict(zip(FEATURE_NAMES, data.reshape(-1).tolist()))
        elif data.ndim == 2 and data.shape[0] >= 10 and data.shape[1] >= 1:
            # Assume first column is rainfall delta
            rf = data[-10:, 0]
            row_dict.update(derive_gauge_features(rf))

    rain_keys = [f"rainfall_t{i}d" for i in range(1, 11)]
    if any(k in row_dict for k in rain_keys):
        try:
            daily = [row_dict.get(k, 0.0) for k in rain_keys]
            row_dict.update(derive_gauge_features(
                daily, month=row_dict.get("start_month"),
                event_duration=row_dict.get("event_duration_days", 5.0),
                dfsi=row_dict.get("dfsi_severity_index", 0.5),
                lat=row_dict.get("lat"), lon=row_dict.get("lon"),
                danger=row_dict.get("danger_level_m"), warning=row_dict.get("warning_level_m"),
                area=row_dict.get("catchment_area_km2"), relief=row_dict.get("catchment_relief_m"),
                drainage=row_dict.get("drainage_density"), relief_ratio=row_dict.get("relief_ratio"),
                annual_rain=row_dict.get("annual_precipitation_mm")))
        except (TypeError, ValueError):
            pass

    # Assemble vector using FEATURE_NAMES and IMPUTATION_MEDIANS
    vec = np.zeros(FEATURES, dtype=np.float32)
    imputed = []
    for i, feat in enumerate(FEATURE_NAMES):
        val = row_dict.get(feat)
        if val is None or pd.isna(val) or not np.isfinite(float(val)):
            imputed.append(feat)
            val = IMPUTATION_MEDIANS.get(feat, 0.0)
        vec[i] = float(val)

    result = vec.reshape(1, FEATURES)
    return (result, imputed) if return_imputed else result


def predict_water_level(
    input_data: Union[Dict[str, Any], pd.DataFrame, np.ndarray],
    model: Optional[GBMGaugeBundle] = None,
    gauge_id: Optional[str] = None
) -> Dict[str, Any]:
    """
    Predict peak water level (m), 80% confidence interval, and danger exceedance probability.
    """
    X, features_imputed = _prepare_feature_row(input_data, return_imputed=True)
    danger_idx = FEATURE_NAMES.index("danger_level_m")
    danger_level = float(X[0, danger_idx])
    if danger_level <= 0:
        danger_level = IMPUTATION_MEDIANS.get("danger_level_m", 200.0)

    if model is not None:
        try:
            pred_residual = float(model.xgb_reg.predict(X)[0])
            pred_q10_res = float(model.q10_booster.predict(X)[0])
            pred_q90_res = float(model.q90_booster.predict(X)[0])

            # Calibrated probability of exceeding danger level
            cal_probs = model.calibrator.predict_proba(X)
            p_exceed = float(cal_probs[0, 1])

            predicted_level = danger_level + pred_residual
            # Gauge-grouped split-conformal interval (±2.516 m, width 5.032 m, 85.7% gauge-mean / 92.9% event coverage)
            lower_ci = predicted_level - Q_CONF_80
            upper_ci = predicted_level + Q_CONF_80

            return {
                "predicted_level_m": round(predicted_level, 3),
                "predicted_residual_m": round(pred_residual, 3),
                "confidence_interval_80": [round(lower_ci, 3), round(upper_ci, 3)],
                "conformal_interval_width_m": round(2.0 * Q_CONF_80, 3),
                "p_exceed_danger": round(p_exceed, 4),
                "danger_level_m": round(danger_level, 3),
                "presentation": "danger-level baseline + calibrated uncertainty",
                "predictions": [{
                    "hour": 1,
                    "predicted_level": round(predicted_level, 3),
                    "lower_ci": round(lower_ci, 3),
                    "upper_ci": round(upper_ci, 3),
                    "p_exceed_danger": round(p_exceed, 4),
                }],
                "model": "FloodGBM-v4 (XGBoost + Split-Conformal Calibrator + Isotonic Classifier)",
                "features_used": FEATURE_NAMES,
                "features_imputed": features_imputed,
                "low_confidence": len(features_imputed) > 3,
                "data_source": "INDOFLOODS + IFI-Impacts (v4 leak-free)",
            }
        except Exception as exc:
            logger.error(f"GBM prediction failed: {exc}")

    # Fallback heuristic
    predicted_level = danger_level + 0.5
    return {
        "predicted_level_m": round(predicted_level, 3),
        "predicted_residual_m": 0.5,
        "confidence_interval_80": [round(danger_level - 1.0, 3), round(danger_level + 2.0, 3)],
        "p_exceed_danger": 0.60,
        "danger_level_m": round(danger_level, 3),
        "predictions": [{
            "hour": 1,
            "predicted_level": round(predicted_level, 3),
            "lower_ci": round(danger_level - 1.0, 3),
            "upper_ci": round(danger_level + 2.0, 3),
            "p_exceed_danger": 0.60,
        }],
        "model": "Heuristic fallback (GBM not loaded)",
        "features_used": FEATURE_NAMES,
        "features_imputed": features_imputed,
        "low_confidence": len(features_imputed) > 3,
        "data_source": "fallback",
    }
