"""
Elevation Service — fetches real elevation data from Open-Meteo Elevation API.
Free, no API key needed.
"""

import httpx
import time
import logging
from math import cos, radians
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

logger = logging.getLogger(__name__)

ELEVATION_URL = "https://api.open-meteo.com/v1/elevation"
_grid_cache = {}

# ─── Cache ──────────────────────────────────────────────────
_cache = {}
CACHE_TTL = 86400 * 7  # 7 days — elevation doesn't change

def _cache_key(lat: float, lng: float) -> str:
    return f"elev_{round(lat, 3)}_{round(lng, 3)}"


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=2, max=10),
    retry=retry_if_exception_type((httpx.HTTPError, httpx.TimeoutException)),
    reraise=True,
)
async def _request_elevation(lat: float, lng: float) -> float:
    """
    Get elevation in meters for a given coordinate.
    Uses Open-Meteo Elevation API (free, global).
    """
    async with httpx.AsyncClient(timeout=10.0) as client:
        resp = await client.get(ELEVATION_URL, params={"latitude": lat, "longitude": lng})
        resp.raise_for_status()
        data = resp.json()
    elevations = data.get("elevation") or []
    if not elevations or elevations[0] is None:
        raise httpx.HTTPError("Elevation response did not contain a value")
    elevation = float(elevations[0])
    _cache[key] = {"data": elevation, "fetched_at": time.time()}
    logger.info("Elevation for (%s, %s): %sm", lat, lng, elevation)
    return elevation


async def get_elevation(lat: float, lng: float) -> float | None:
    entry = _cache.get(_cache_key(lat, lng))
    if entry and (time.time() - entry["fetched_at"]) < CACHE_TTL:
        return entry["data"]
    try:
        return await _request_elevation(lat, lng)
    except Exception as exc:
        logger.error("Elevation fetch failed for (%s, %s): %s", lat, lng, exc)
        if entry:
            return entry["data"]
        return None


async def get_elevation_grid(lat: float, lng: float, radius_km: float = 3.0) -> list[float] | None:
    """Fetch a cached 5x5 terrain sample around a point (about 3 km radius)."""
    key = (round(lat, 3), round(lng, 3), radius_km)
    entry = _grid_cache.get(key)
    if entry and time.time() - entry["fetched_at"] < CACHE_TTL:
        return entry["data"]
    step_lat = radius_km / 111.0 / 2
    step_lng = radius_km / (111.0 * max(0.1, abs(cos(radians(lat))))) / 2
    points = [(lat + dy * step_lat, lng + dx * step_lng) for dy in (-2, -1, 0, 1, 2) for dx in (-2, -1, 0, 1, 2)]
    try:
        return await _request_elevation_grid(lat, lng, points, key)
    except Exception as exc:
        logger.warning("Elevation grid failed at (%s, %s): %s", lat, lng, exc)
        return entry["data"] if entry else None


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=2, max=10),
    retry=retry_if_exception_type((httpx.HTTPError, httpx.TimeoutException)),
    reraise=True,
)
async def _request_elevation_grid(lat, lng, points, key):
    async with httpx.AsyncClient(timeout=10.0) as client:
        resp = await client.get(ELEVATION_URL, params={
            "latitude": ",".join(str(p[0]) for p in points),
            "longitude": ",".join(str(p[1]) for p in points),
        })
        resp.raise_for_status()
        values = resp.json().get("elevation") or []
    if len(values) != 25 or any(value is None for value in values):
        raise httpx.HTTPError("Elevation grid response must contain 25 values")
    result = [float(value) for value in values]
    _grid_cache[key] = {"data": result, "fetched_at": time.time()}
    return result
