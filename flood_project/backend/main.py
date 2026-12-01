"""
FloodSentinel AI — FastAPI Backend
Main application entry point with CORS, routers, real-time WebSockets,
and background tasks using real data from Open-Meteo, Overpass, and OSRM.
"""

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, Query
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
import asyncio
import json
import logging
import os
from datetime import datetime

from api.prediction_routes import router as prediction_router
from api.map_routes import router as map_router
from api.sensor_routes import router as sensor_router
from api.weather_routes import router as weather_router
from api.signals_routes import router as signals_router
from api.shelter_routes import router as shelter_router
from services.websocket_manager import manager
from services.weather_service import fetch_open_meteo
from services.hydro_service import fetch_river_levels
from services.alert_service import evaluate_alerts

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ─── Background: Real Alert Engine ──────────────────────────
async def alert_engine():
    """Refresh alerts for geographic buckets recently requested by active clients."""
    while True:
        await asyncio.sleep(60)
        from services.region_registry import get_active_regions
        for region_key, region in get_active_regions():
            try:
                lat, lng = region["lat"], region["lng"]
                weather = await fetch_open_meteo(lat, lng)
                hydro = await fetch_river_levels(lat, lng)
                region_data = {
                    "region_key": region_key, "lat": lat, "lng": lng,
                    "rainfall_1h": weather.get("current", {}).get("rainfall_1h", 0),
                    "soil_moisture": weather.get("current", {}).get("soil_moisture"),
                    "precipitation_probability": weather.get("current", {}).get("precipitation_probability"),
                    "hydro_available": hydro.get("available", False),
                    "current_discharge": hydro.get("current_discharge"),
                    "avg_7day": hydro.get("avg_7day"),
                    "surge_ratio": hydro.get("surge_ratio"),
                    "danger_threshold_discharge": hydro.get("danger_threshold_discharge"),
                    "danger_threshold": hydro.get("danger_threshold_discharge"),
                    "trend": hydro.get("trend", "unknown"),
                }
                for alert in evaluate_alerts(region_data):
                    await manager.broadcast(alert, channel=f"alerts:{region_key}")
            except Exception as e:
                logger.error("Alert engine error for %s: %s", region_key, e)


# ─── Background: Weather Refresher ──────────────────────────
async def weather_refresher():
    """Pre-warm cached weather for recently requested regions every 10 minutes."""
    while True:
        await asyncio.sleep(600)
        from services.region_registry import get_active_regions
        for region_key, region in get_active_regions():
            try:
                await fetch_open_meteo(region["lat"], region["lng"])
                logger.info("Weather cache refreshed for %s", region_key)
            except Exception as e:
                logger.error("Weather refresh error for %s: %s", region_key, e)


# ─── App Lifecycle ──────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: launch background tasks
    tasks = [
        asyncio.create_task(alert_engine()),
        asyncio.create_task(weather_refresher()),
    ]
    logger.info("Background tasks started: alert_engine, weather_refresher")
    yield
    # Shutdown
    for t in tasks:
        t.cancel()


# ─── FastAPI Application ────────────────────────────────────
app = FastAPI(
    title="FloodSentinel AI",
    description="Research-grade flood prediction & evacuation routing platform — real data from Open-Meteo, OSM, OSRM",
    version="2.0.0",
    lifespan=lifespan,
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=[origin.strip() for origin in os.getenv(
        "CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173,http://localhost:5174,http://127.0.0.1:5174,http://localhost:3000,http://127.0.0.1:3000"
    ).split(",") if origin.strip()],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─── Mount Routers ──────────────────────────────────────────
app.include_router(prediction_router, prefix="/api/predict", tags=["Prediction"])
app.include_router(map_router, prefix="/api/map", tags=["Map"])
app.include_router(sensor_router, prefix="/api/sensors", tags=["Sensors"])
app.include_router(weather_router, prefix="/api/weather", tags=["Weather"])
app.include_router(signals_router, prefix="/api/signals", tags=["Emergency Signals"])
app.include_router(shelter_router, prefix="/api/shelters", tags=["Shelters"])


# ─── WebSocket Endpoints ────────────────────────────────────
@app.websocket("/ws/{channel}")
async def websocket_endpoint(websocket: WebSocket, channel: str, lat: float = Query(...), lng: float = Query(...)):
    if channel not in ["alerts", "predictions"]:
        await websocket.close(code=1008)
        return

    from services.region_registry import region_key, touch_region
    touch_region(lat, lng)
    channel_key = f"{channel}:{region_key(lat, lng)}"
    await manager.connect(websocket, channel=channel_key)
    try:
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        manager.disconnect(websocket, channel=channel_key)


# ─── Health Check ───────────────────────────────────────────
@app.get("/health")
async def health_check():
    import hashlib
    from pathlib import Path
    
    # Feature spec from models/gbm_gauge_model
    try:
        from models.gbm_gauge_model import FEATURE_NAMES, FEATURES
        spec_str = ",".join(FEATURE_NAMES)
        spec_hash = hashlib.sha256(spec_str.encode("utf-8")).hexdigest()[:16]
    except Exception:
        FEATURE_NAMES = []
        FEATURES = 0
        spec_hash = "unknown"

    base_dir = Path(__file__).resolve().parent
    meta_file = base_dir / ".." / "ml_training" / "data" / "processed_v4" / "feature_spec.json"
    training_date = "2026-12-01"
    if meta_file.exists():
        try:
            with open(meta_file) as f:
                meta = json.load(f)
                training_date = meta.get("version", "v4_tabular")
        except Exception:
            pass

    metrics_date = "2026-12-01"
    pipeline_version = "v4_honest_ml_audited"
    metrics_json_path = base_dir / ".." / "frontend" / "src" / "data" / "model_metrics.json"
    if metrics_json_path.exists():
        try:
            with open(metrics_json_path) as f:
                mm = json.load(f)
                metrics_date = mm.get("updated_at", metrics_date)
                pipeline_version = mm.get("pipeline_version", pipeline_version)
        except Exception:
            pass

    try:
        from services.prediction_service import prediction_service
        gbm_loaded = prediction_service.gbm_model is not None
        cnn_loaded = prediction_service.cnn_classifier is not None
        risk_loaded = prediction_service.risk_model is not None
        model_status = {
            "gbm_loaded": gbm_loaded,
            "cnn_loaded": cnn_loaded,
            "risk_loaded": risk_loaded,
            "lstm_loaded": gbm_loaded,  # backwards compatibility
            "lstm_loaded_deprecated": True,
        }
    except Exception:
        gbm_loaded = False
        cnn_loaded = False
        risk_loaded = False
        model_status = {"gbm_loaded": False, "cnn_loaded": False, "risk_loaded": False, "lstm_loaded": False, "lstm_loaded_deprecated": True}

    loaded_models = [
        {
            "key": "gauge",
            "name": "FloodGBM-v4 (XGBoost L1 + Split-Conformal + Isotonic Exceedance)",
            "version": "v4",
            "loaded": gbm_loaded,
            "metric_date": metrics_date,
        },
        {
            "key": "cnn",
            "name": "FloodCNN-MobileNetV2-Transfer (cnn_v2_best.keras)",
            "version": "v2-calibrated",
            "loaded": cnn_loaded,
            "metric_date": metrics_date,
        },
        {
            "key": "risk_score",
            "name": "Composite Flood Risk Model (Demo-Calibrated LGBM, Unvalidated)",
            "version": "v4-demo-unvalidated",
            "loaded": risk_loaded,
            "metric_date": metrics_date,
        },
    ]

    return {
        "status": "healthy" if (gbm_loaded and cnn_loaded) else "degraded",
        "degraded_reason": None if (gbm_loaded and cnn_loaded) else ("CNN checkpoint missing: cnn_v2_best.keras" if not cnn_loaded else "GBM model artifacts unavailable"),
        "model_version": "v4",
        "pipeline_version": pipeline_version,
        "metric_date": metrics_date,
        "feature_spec_version": "v4_leak_free",
        "feature_count": FEATURES,
        "feature_spec_hash": spec_hash,
        "training_date": training_date,
        "features": FEATURE_NAMES,
        "loaded_models": loaded_models,
        "models": {
            "gauge": "FloodGBM-v4 (XGBoost + LightGBM Quantiles)",
            "cnn": "FloodCNN-MobileNetV2-Transfer",
            **model_status,
        },
    }


@app.get("/")
async def root():
    return {
        "name": "FloodSentinel AI",
        "version": "2.0.0",
        "model_version": "v4",
        "status": "operational",
        "data_sources": {
            "weather": "Open-Meteo (real-time)",
            "river_discharge": "Open-Meteo Flood API (GloFAS)",
            "water_bodies": "OpenStreetMap (Overpass)",
            "routing": "OSRM (real roads)",
            "infrastructure": "OpenStreetMap (Overpass)",
            "elevation": "Open-Meteo Elevation API",
        },
        "endpoints": {
            "health": "/health",
            "weather": "/api/weather/current?lat=&lng=",
            "flood_zones": "/api/map/flood-zones?lat=&lng=",
            "routing": "/api/map/evacuation-route?origin_lat=&origin_lng=&dest_lat=&dest_lng=",
            "infrastructure": "/api/map/infrastructure?lat=&lng=",
            "sensors": "/api/sensors/levels?lat=&lng=",
            "risk_score": "/api/predict/risk-score?lat=&lng=",
            "websocket": "/ws/alerts, /ws/predictions",
            "docs": "/docs",
        },
    }
