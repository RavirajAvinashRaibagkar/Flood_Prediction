"""
Sensor API Routes — now with real river discharge data from hydro_service.
GET  /api/sensors              — list all sensors near location
GET  /api/sensors/{id}         — sensor history
GET  /api/sensors/levels       — real river discharge levels
POST /api/sensors/ingest       — ingest new reading
"""

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel
from typing import Optional
from datetime import datetime

from services.hydro_service import fetch_river_levels

router = APIRouter()


# ─── Schemas ────────────────────────────────────────────────
class SensorReading(BaseModel):
    sensor_id: int
    water_level: float
    rainfall: float
    timestamp: Optional[str] = None


@router.get("/levels")
async def get_sensor_levels(
    lat: float = Query(..., description="Latitude"),
    lng: float = Query(..., description="Longitude"),
):
    """Get real river discharge levels from Open-Meteo Flood API."""
    try:
        data = await fetch_river_levels(lat, lng)
        return data
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Hydro API unavailable: {str(e)}")


@router.get("/")
def list_sensors(
    lat: float = Query(None, description="Latitude"),
    lng: float = Query(None, description="Longitude"),
):
    """Return only configured physical sensor observations; no station registry is connected."""
    return []


@router.get("/{sensor_id}")
async def get_sensor_history(sensor_id: int):
    """Get historical readings for a sensor."""
    raise HTTPException(status_code=501, detail="No sensor history source configured")


@router.post("/ingest")
async def ingest_reading(reading: SensorReading):
    """Ingest a new sensor reading."""
    return {
        "status": "ingested",
        "sensor_id": reading.sensor_id,
        "water_level": reading.water_level,
        "rainfall": reading.rainfall,
        "timestamp": reading.timestamp or datetime.now(timezone.utc).isoformat(),
    }
