"""
test_e2e_live_gauge.py — End-to-End Live-Style Gauge Prediction Test (Item 5)
=============================================================================
1. Picks one real gauge from INDOFLOODS (events_tabular_v4.csv).
2. Mocks Open-Meteo weather and GloFAS river discharge API responses.
3. Builds live-style 36-feature vector and verifies exact match with feature_spec.json.
4. Calls POST /api/predict/timeseries and GET /api/predict/risk-score via TestClient,
   verifying response fields, 80% conformal interval, and exceedance probability.
"""

import io
import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from main import app
from services.weather_service import _parse_weather_response
from services.hydro_service import _parse_river_response

client = TestClient(app)

BASE_ML = Path(__file__).resolve().parents[1]
PROC_CSV = BASE_ML / "data" / "processed_v4" / "events_tabular_v4.csv"
FEATURE_SPEC_PATH = Path(__file__).resolve().parents[2] / "backend" / "saved_models" / "feature_spec.json"


def _compute_api(daily_rain: list[float], k: float = 0.85) -> float:
    api = 0.0
    for r in reversed(daily_rain):  # oldest to newest (t10d -> t1d)
        api = k * api + r
    return float(api)


def test_e2e_real_gauge_live_style_predict(monkeypatch):
    if not PROC_CSV.exists():
        pytest.skip(f"Gitignored real gauge dataset is missing: {PROC_CSV}")
    if not FEATURE_SPEC_PATH.exists():
        pytest.skip(f"Required feature spec is missing: {FEATURE_SPEC_PATH}")

    with open(FEATURE_SPEC_PATH) as f:
        spec = json.load(f)
    expected_features = spec["features"]
    assert len(expected_features) == 36

    df_events = pd.read_csv(PROC_CSV)
    # Pick one real unseen test gauge
    gauge_row = df_events[df_events["is_test"] == 1].iloc[0]
    lat = float(gauge_row["lat"])
    lon = float(gauge_row["lon"])

    # Mock Open-Meteo Weather JSON (10 past days of daily rain + hourly current snapshot)
    daily_rain_10d = [35.0, 22.0, 14.0, 8.0, 5.0, 2.0, 0.0, 4.0, 1.0, 0.0]  # t1d..t10d
    mock_weather_json = {
        "latitude": lat,
        "longitude": lon,
        "timezone": "Asia/Kolkata",
        "hourly": {
            "time": [f"2026-08-01T{h:02d}:00" for h in range(24)],
            "precipitation": [12.5] * 24,
            "rain": [12.5] * 24,
            "soil_moisture_0_1cm": [0.42] * 24,
            "temperature_2m": [27.5] * 24,
            "precipitation_probability": [90] * 24,
            "windspeed_10m": [14.0] * 24,
        },
        "daily": {
            "time": [f"2026-07-{22 + i:02d}" for i in range(10)],
            "precipitation_sum": list(reversed(daily_rain_10d)),  # oldest -> newest
            "rain_sum": list(reversed(daily_rain_10d)),
        },
    }

    # Mock GloFAS River Discharge JSON
    mock_glofas_json = {
        "daily": {
            "time": [f"2026-07-{22 + i:02d}" for i in range(10)],
            "river_discharge": [180.0, 195.0, 210.0, 240.0, 280.0, 320.0, 390.0, 440.0, 460.0, 485.0],
            "river_discharge_p25": [160.0] * 10,
            "river_discharge_p75": [510.0] * 10,
        }
    }

    parsed_weather = _parse_weather_response(mock_weather_json)
    parsed_hydro = _parse_river_response(mock_glofas_json, lat, lon)
    assert parsed_hydro["available"] is True

    # Build live-style 36 features from parsed Open-Meteo + static gauge metadata
    rain_t = list(reversed(parsed_weather["daily"]["precipitation_sum"]))  # t1d..t10d
    sum_1d = float(rain_t[0])
    sum_3d = float(sum(rain_t[:3]))
    sum_5d = float(sum(rain_t[:5]))
    sum_10d = float(sum(rain_t[:10]))
    max_daily = float(max(rain_t))
    days_since = 0
    for r in rain_t:
        if r > 0.1:
            break
        days_since += 1
    api_val = _compute_api(rain_t, k=0.85)
    area_km2 = float(gauge_row["catchment_area_km2"])
    relief_m = float(gauge_row["catchment_relief_m"])
    danger_m = float(gauge_row["danger_level_m"])
    warning_m = float(gauge_row["warning_level_m"])
    log_area = float(np.log1p(max(area_km2, 1.0)))

    live_row = {
        **{f"rainfall_t{i}d": rain_t[i - 1] for i in range(1, 11)},
        "rainfall_sum_1d": sum_1d,
        "rainfall_sum_3d": sum_3d,
        "rainfall_sum_5d": sum_5d,
        "rainfall_sum_10d": sum_10d,
        "rainfall_max_daily": max_daily,
        "days_since_last_rain": float(days_since),
        "antecedent_precipitation_index": api_val,
        "event_duration_days": 4.0,
        "dfsi_severity_index": float(gauge_row["dfsi_severity_index"]),
        "lat": lat,
        "lon": lon,
        "danger_level_m": danger_m,
        "warning_level_m": warning_m,
        "catchment_area_km2": area_km2,
        "catchment_relief_m": relief_m,
        "drainage_density": float(gauge_row["drainage_density"]),
        "relief_ratio": float(gauge_row["relief_ratio"]),
        "annual_precipitation_mm": float(gauge_row["annual_precipitation_mm"]),
        "start_month": 8.0,
        "is_monsoon": 1.0,
        "rainfall_intensity": max_daily / (sum_10d + 1.0),
        "antecedent_rain_ratio": sum_3d / (sum_10d + 1.0),
        "catchment_rain_norm_3d": sum_3d / log_area,
        "catchment_rain_norm_10d": sum_10d / log_area,
        "danger_warning_spread": danger_m - warning_m,
        "danger_relief_ratio": danger_m / (relief_m + 10.0),
    }

    # Verify constructed feature columns match feature_spec.json 1-to-1
    assert list(live_row.keys()) == expected_features, "Constructed live features do not match feature_spec.json"

    # Send CSV to /api/predict/timeseries
    df_live = pd.DataFrame([live_row])
    buf = io.BytesIO()
    df_live.to_csv(buf, index=False)
    buf.seek(0)

    resp = client.post(
        "/api/predict/timeseries",
        files={"file": (f"gauge_{gauge_row['GaugeID']}.csv", buf, "text/csv")},
    )
    assert resp.status_code == 200, f"/api/predict/timeseries failed: {resp.text}"
    data = resp.json()

    # Check required response fields, conformal interval, and exceedance probability
    assert "predicted_level_m" in data
    assert "danger_level_m" in data
    assert "confidence_interval_80" in data
    assert "p_exceed_danger" in data
    assert data.get("presentation") == "danger-level baseline + calibrated uncertainty"

    ci = data["confidence_interval_80"]
    assert isinstance(ci, list) and len(ci) == 2
    assert ci[0] <= data["predicted_level_m"] <= ci[1]
    assert 0.0 <= data["p_exceed_danger"] <= 1.0
    assert len(data["predictions"]) > 0
    assert "lower_ci" in data["predictions"][0]
    assert "upper_ci" in data["predictions"][0]

    # Also verify /api/predict/risk-score using mocked weather/hydro/elevation
    async def _mock_weather(la, ln):
        return parsed_weather

    async def _mock_hydro(la, ln):
        return parsed_hydro

    async def _mock_elev(la, ln):
        return 45.0

    monkeypatch.setattr("services.prediction_service.fetch_open_meteo", _mock_weather)
    monkeypatch.setattr("services.prediction_service.fetch_river_levels", _mock_hydro)
    monkeypatch.setattr("services.prediction_service.get_elevation", _mock_elev)

    r_resp = client.get(f"/api/predict/risk-score?lat={lat}&lng={lon}")
    assert r_resp.status_code == 200
    r_data = r_resp.json()
    assert 0.0 <= r_data["score"] <= 100.0
    assert r_data["confidence"] == "full"
    assert r_data["badge"] == "Unvalidated"
    assert r_data["is_validated"] is False
