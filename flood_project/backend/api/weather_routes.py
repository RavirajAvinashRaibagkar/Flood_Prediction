"""
Weather API Routes — serves real Open-Meteo weather data.
"""

from fastapi import APIRouter, Query, HTTPException
from services.weather_service import fetch_open_meteo

router = APIRouter()


@router.get("/current")
async def get_current_weather(
    lat: float = Query(..., description="Latitude"),
    lng: float = Query(..., description="Longitude"),
):
    """Get current weather snapshot for a location."""
    try:
        data = await fetch_open_meteo(lat, lng)
        return {**data["current"], "stale": data.get("stale", False), "now_idx": data.get("now_idx")}
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Weather API unavailable: {str(e)}")


@router.get("/history")
async def get_weather_history(
    lat: float = Query(..., description="Latitude"),
    lng: float = Query(..., description="Longitude"),
    hours: int = Query(48, description="Number of past hours to return"),
):
    """Get historical hourly weather data."""
    try:
        data = await fetch_open_meteo(lat, lng)
        hourly = data.get("hourly", [])
        now_idx = data.get("now_idx", max(0, len(hourly) - 1))
        start_idx = max(0, now_idx - hours)
        return {
            "lat": data["lat"],
            "lng": data["lng"],
            "hours_requested": hours,
            "stale": data.get("stale", False),
            "data": hourly[start_idx:now_idx + 1],
        }
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Weather API unavailable: {str(e)}")


@router.get("/forecast")
async def get_weather_forecast(
    lat: float = Query(..., description="Latitude"),
    lng: float = Query(..., description="Longitude"),
):
    """Get the hourly forecast following the current local hour."""
    try:
        data = await fetch_open_meteo(lat, lng)
        hourly = data.get("hourly", [])
        now_idx = data.get("now_idx", max(0, len(hourly) - 1))
        forecast = hourly[now_idx + 1:]
        return {
            "lat": data["lat"],
            "lng": data["lng"],
            "forecast_hours": len(forecast),
            "stale": data.get("stale", False),
            "data": forecast,
        }
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Weather API unavailable: {str(e)}")
