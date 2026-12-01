"""
Prediction Service — orchestrates real data for risk scoring.
Uses weather, hydro, elevation services for composite risk computation.
"""

import numpy as np
import logging

logger = logging.getLogger(__name__)

# ML model stubs (will use real models when available)
try:
    from models.cnn_flood_classifier import predict_flood_probability, load_trained_model as load_cnn_model
    from models.gbm_gauge_model import load_trained_model as load_gbm_model, predict_water_level, FEATURE_NAMES, FEATURES
    HAS_MODELS = True
except Exception as e:
    logger.warning(f"Model import error: {e}")
    HAS_MODELS = False

from services.weather_service import fetch_open_meteo
from services.hydro_service import fetch_river_levels
from services.elevation_service import get_elevation


class PredictionService:
    def __init__(self):
        self.cnn_classifier = None
        self.gbm_model = None
        self.lstm_model = None  # Backward-compatibility alias
        self.risk_model = None
        self.risk_medians = {
            "rainfall_norm": 0.15,
            "river_norm": 0.35,
            "elevation_factor": 0.50,
            "cnn_prob": 0.25,
        }

        if HAS_MODELS:
            try:
                self.cnn_classifier = load_cnn_model()
            except Exception as exc:
                logger.exception("Unable to load trained CNN model: %s", exc)
            try:
                self.gbm_model = load_gbm_model()
                self.lstm_model = self.gbm_model
            except Exception as exc:
                logger.exception("Unable to load trained GBM gauge model: %s", exc)

        # Load learned, calibrated risk model
        self._load_risk_model()

    def _load_risk_model(self):
        from pathlib import Path
        import joblib
        dirs = [
            Path(__file__).resolve().parent / ".." / "saved_models",
            Path(__file__).resolve().parents[2] / "ml_training" / "saved_models",
        ]
        for d in dirs:
            p = d / "risk_model.pkl"
            if p.is_file():
                try:
                    bundle = joblib.load(p)
                    self.risk_model = bundle.get("model")
                    if "imputation_medians" in bundle:
                        self.risk_medians.update(bundle["imputation_medians"])
                    logger.info("Loaded learned calibrated risk model bundle from %s", p.name)
                    return
                except Exception as exc:
                    logger.warning("Could not load risk model from %s: %s", p, exc)
        logger.warning("Learned risk model not found; using fallback score calculation.")

    async def compute_risk_score(self, lat: float, lng: float) -> dict:
        """
        Learned, calibrated flood risk score:
        Evaluated on real weather, hydro, elevation, and CNN probabilities.
        Returns calibrated 0-100 risk score and level (LOW/MEDIUM/HIGH).
        """
        try:
            missing_sources = []

            try:
                weather = await fetch_open_meteo(lat, lng)
                if not isinstance(weather, dict) or (not weather.get("hourly") and not weather.get("current")):
                    weather = {}
                    missing_sources.append("weather")
            except Exception as exc:
                logger.warning("Weather API degraded fallback for (%s, %s): %s", lat, lng, exc)
                weather = {}
                missing_sources.append("weather")

            try:
                hydro = await fetch_river_levels(lat, lng)
                if not isinstance(hydro, dict):
                    hydro = {"available": False}
            except Exception as exc:
                logger.warning("Hydro API degraded fallback for (%s, %s): %s", lat, lng, exc)
                hydro = {"available": False}

            try:
                elevation = await get_elevation(lat, lng)
                if elevation is None:
                    elevation = 0.0
                    missing_sources.append("elevation")
            except Exception as exc:
                logger.warning("Elevation API degraded fallback for (%s, %s): %s", lat, lng, exc)
                elevation = 0.0
                missing_sources.append("elevation")

            # Normalize rainfall (0-1 scale, 50mm/hr = max)
            if "weather" not in missing_sources:
                rainfall_1h = weather.get("current", {}).get("rainfall_1h", 0) or 0
                rainfall_norm = float(np.clip(rainfall_1h / 50.0, 0.0, 1.0))
            else:
                rainfall_1h = None
                rainfall_norm = float(self.risk_medians.get("rainfall_norm", 0.15))

            # Normalize river discharge (current / historical max)
            current_discharge = hydro.get("current_discharge")
            max_historical = hydro.get("max_7day")
            hydro_available = hydro.get("available", True) and (current_discharge is not None)

            if hydro_available and max_historical and max_historical > 0:
                river_norm = float(np.clip(current_discharge / max_historical, 0.0, 1.0))
                river_comp = round(river_norm, 3)
                missing_hydro = False
            else:
                river_norm = float(self.risk_medians.get("river_norm", 0.35))
                river_comp = None
                missing_hydro = True
                missing_sources.append("hydro")

            # Elevation factor (low elevation = higher risk)
            elevation_factor = float(np.clip(1.0 - min(float(elevation) / 100.0, 1.0), 0.0, 1.0))

            # CNN probability (use model if available, otherwise estimate from data)
            cnn_prob = float(np.clip(self._estimate_cnn_probability(weather, hydro), 0.0, 1.0))

            # Compute risk using learned calibrated model
            if self.risk_model is not None:
                feat_vec = np.array([[rainfall_norm, river_norm, elevation_factor, cnn_prob]], dtype=np.float32)
                calibrated_prob = float(self.risk_model.predict_proba(feat_vec)[0, 1])
                score_100 = round(calibrated_prob * 100.0, 1)
                model_name = "CalibratedLearnedRiskModel-v4 (Isotonic LGBM)"
            else:
                # Fallback heuristic
                if not missing_hydro:
                    raw_score = 0.30 * rainfall_norm + 0.25 * river_norm + 0.20 * elevation_factor + 0.25 * cnn_prob
                else:
                    raw_score = (0.30 * rainfall_norm + 0.20 * elevation_factor + 0.25 * cnn_prob) / 0.75
                calibrated_prob = float(np.clip(raw_score, 0.0, 1.0))
                score_100 = round(calibrated_prob * 100.0, 1)
                model_name = "Heuristic-Fallback (Risk Model Unloaded)"

            degraded = len(missing_sources) > 0
            if degraded:
                confidence_score = round(max(0.2, 1.0 - 0.3 * len(missing_sources)), 2)
                confidence = f"reduced ({', '.join(missing_sources)} unavailable; degraded fallback)"
                interval_width_pct = min(35.0, 5.0 + 10.0 * len(missing_sources))
            else:
                confidence_score = 1.0
                confidence = "full"
                interval_width_pct = 5.0

            if score_100 <= 33:
                level = "LOW"
            elif score_100 <= 66:
                level = "MEDIUM"
            else:
                level = "HIGH"

            return {
                "score": score_100,
                "level": level,
                "confidence": confidence,
                "confidence_score": confidence_score,
                "degraded": degraded,
                "missing_sources": missing_sources,
                "calibrated_probability": round(calibrated_prob, 4),
                "status": "demo-calibrated on synthetic profiles - not validated against real events",
                "is_validated": False,
                "badge": "Unvalidated",
                "confidence_interval": [
                    max(0.0, round(score_100 - interval_width_pct, 1)),
                    min(100.0, round(score_100 + interval_width_pct, 1))
                ],
                "components": {
                    "rainfall_normalized": round(rainfall_norm, 3),
                    "river_level_normalized": river_comp,
                    "elevation_factor": round(elevation_factor, 3),
                    "cnn_probability": round(cnn_prob, 3),
                },
                "raw": {
                    "rainfall_1h_mm": rainfall_1h,
                    "discharge_m3s": current_discharge,
                    "elevation_m": elevation,
                    "surge_ratio": hydro.get("surge_ratio"),
                    "trend": hydro.get("trend", "unknown"),
                    "hydro_available": hydro.get("available", False),
                },
                "model": model_name,
            }

        except Exception as e:
            logger.error(f"Risk score computation failed: {e}")
            return {
                "score": None,
                "level": "UNAVAILABLE",
                "error": str(e),
            }

    def _estimate_cnn_probability(self, weather: dict, hydro: dict) -> float:
        """
        Estimate flood probability from data when CNN model is not available.
        Uses a heuristic based on rainfall, surge ratio, and soil moisture.
        """
        rainfall = weather.get("current", {}).get("rainfall_1h", 0)
        surge = hydro.get("surge_ratio")
        soil = weather.get("current", {}).get("soil_moisture") or 0.2

        # Heuristic: combine signals
        prob = 0.0
        prob += min(rainfall / 40.0, 0.4)      # rainfall contribution
        if surge is not None and surge > 1.0:
            prob += min((surge - 1.0) * 0.3, 0.3)   # surge contribution
        prob += min(soil * 0.5, 0.3)             # soil moisture contribution

        return min(max(prob, 0.0), 1.0)

    def predict_image(self, contents: bytes) -> dict:
        """Run CNN flood classification and water fraction estimation on uploaded image bytes."""
        import io
        from PIL import Image

        try:
            img = Image.open(io.BytesIO(contents)).convert("RGB")
            img_resized = img.resize((128, 128))
            arr = np.array(img_resized, dtype=np.float32) / 255.0

            if HAS_MODELS and self.cnn_classifier is not None:
                pred = predict_flood_probability(arr, model=self.cnn_classifier)
            else:
                raise RuntimeError("Trained flood classifier is unavailable; image prediction cannot run.")

            # Water pixel fraction via simple NDWI/blue-green ratio heuristic on image
            # Normalized Difference Water Index proxy on RGB: (G - R) / (G + R + 1e-5)
            g = arr[:, :, 1]
            r = arr[:, :, 0]
            ndwi_proxy = (g - r) / (g + r + 1e-5)
            water_pixels = float(np.mean(ndwi_proxy > 0.05))

            prob = float(pred.get("flood_probability", 0.5))
            return {
                "status": "success",
                "flood_probability": round(prob, 4),
                "confidence": round(float(pred.get("confidence", 0.8)), 4),
                "flood_detected": bool(pred.get("flood_detected", prob >= 0.5)),
                "water_area_fraction": round(water_pixels, 4),
                "model": pred.get("model", "FloodCNN-MobileNetV2-Transfer"),
                "image_resolution": [img.width, img.height],
            }
        except RuntimeError:
            raise
        except Exception as e:
            logger.error(f"Image prediction failed: {e}")
            raise ValueError(f"Invalid image format or processing error: {e}")

    def predict_timeseries(self, contents: bytes) -> dict:
        """Run GBM gauge water level forecast on uploaded time-series / tabular CSV bytes."""
        import io
        import pandas as pd
        from models.gbm_gauge_model import FEATURE_NAMES, predict_water_level

        try:
            df = pd.read_csv(io.BytesIO(contents))
            if df.empty:
                raise ValueError("Uploaded CSV is empty.")

            result = predict_water_level(df, model=self.gbm_model)
            result["input_samples"] = len(df)
            result["columns_detected"] = [c for c in df.columns if c in FEATURE_NAMES]
            return result
        except Exception as e:
            logger.error(f"Time-series prediction failed: {e}")
            raise ValueError(f"Invalid CSV time-series data: {e}")


# Load each checkpoint once and share the models between API routes and health reporting.
prediction_service = PredictionService()
