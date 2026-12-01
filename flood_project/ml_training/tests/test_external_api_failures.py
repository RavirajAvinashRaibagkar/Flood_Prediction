"""
test_external_api_failures.py — External API Failure & Degradation Tests (Item 6)
=================================================================================
Verifies that timeout, empty data, and HTTP 429 rate-limit failures from external
weather / GloFAS / elevation APIs return a degraded-but-valid response with a
lower confidence field instead of crashing or returning unavailable.
"""

import httpx
from fastapi.testclient import TestClient

from main import app

client = TestClient(app)


def test_external_api_timeout_returns_degraded_valid_response(monkeypatch):
    async def _timeout_weather(lat, lng):
        raise httpx.ReadTimeout("Open-Meteo timed out")

    async def _timeout_hydro(lat, lng):
        raise httpx.ConnectTimeout("GloFAS timed out")

    async def _ok_elev(lat, lng):
        return 50.0

    monkeypatch.setattr("services.prediction_service.fetch_open_meteo", _timeout_weather)
    monkeypatch.setattr("services.prediction_service.fetch_river_levels", _timeout_hydro)
    monkeypatch.setattr("services.prediction_service.get_elevation", _ok_elev)

    resp = client.get("/api/predict/risk-score?lat=18.5204&lng=73.8567")
    assert resp.status_code == 200
    data = resp.json()
    assert isinstance(data["score"], (int, float))
    assert 0.0 <= data["score"] <= 100.0
    assert data["level"] in ["LOW", "MEDIUM", "HIGH"]
    assert data["degraded"] is True
    assert "weather" in data["missing_sources"]
    assert "hydro" in data["missing_sources"]
    assert data["confidence_score"] < 1.0
    assert "reduced" in data["confidence"].lower()


def test_external_api_empty_data_returns_degraded_valid_response(monkeypatch):
    async def _empty_weather(lat, lng):
        return {}

    async def _empty_hydro(lat, lng):
        return {"available": False, "current_discharge": None, "max_7day": None}

    async def _ok_elev(lat, lng):
        return 25.0

    monkeypatch.setattr("services.prediction_service.fetch_open_meteo", _empty_weather)
    monkeypatch.setattr("services.prediction_service.fetch_river_levels", _empty_hydro)
    monkeypatch.setattr("services.prediction_service.get_elevation", _ok_elev)

    resp = client.get("/api/predict/risk-score?lat=18.5204&lng=73.8567")
    assert resp.status_code == 200
    data = resp.json()
    assert isinstance(data["score"], (int, float))
    assert 0.0 <= data["score"] <= 100.0
    assert data["degraded"] is True
    assert data["confidence_score"] < 1.0
    assert "reduced" in data["confidence"].lower()


def test_external_api_rate_limit_429_returns_degraded_valid_response(monkeypatch):
    req = httpx.Request("GET", "https://api.open-meteo.com/v1/forecast")
    resp_429 = httpx.Response(status_code=429, request=req)

    async def _rate_limited_weather(lat, lng):
        raise httpx.HTTPStatusError("429 Too Many Requests", request=req, response=resp_429)

    async def _ok_hydro(lat, lng):
        return {"available": True, "current_discharge": 120.0, "max_7day": 200.0, "surge_ratio": 1.1, "trend": "rising"}

    async def _rate_limited_elev(lat, lng):
        raise httpx.HTTPStatusError("429 Too Many Requests", request=req, response=resp_429)

    monkeypatch.setattr("services.prediction_service.fetch_open_meteo", _rate_limited_weather)
    monkeypatch.setattr("services.prediction_service.fetch_river_levels", _ok_hydro)
    monkeypatch.setattr("services.prediction_service.get_elevation", _rate_limited_elev)

    resp = client.get("/api/predict/risk-score?lat=18.5204&lng=73.8567")
    assert resp.status_code == 200
    data = resp.json()
    assert isinstance(data["score"], (int, float))
    assert 0.0 <= data["score"] <= 100.0
    assert data["degraded"] is True
    assert "weather" in data["missing_sources"]
    assert "elevation" in data["missing_sources"]
    assert data["confidence_score"] < 1.0
    assert "reduced" in data["confidence"].lower()
