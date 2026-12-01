"""Recently requested geographic regions used by the alert refresher."""
from datetime import datetime, timezone

ACTIVE_REGIONS = {}


def region_key(lat: float, lng: float) -> str:
    return f"{round(lat, 1):.1f}:{round(lng, 1):.1f}"


def touch_region(lat: float, lng: float) -> str:
    key = region_key(lat, lng)
    ACTIVE_REGIONS[key] = {"lat": float(lat), "lng": float(lng), "last_seen": datetime.now(timezone.utc)}
    return key


def get_active_regions(max_age_seconds=1800):
    now = datetime.now(timezone.utc)
    expired = [k for k, v in ACTIVE_REGIONS.items() if (now-v["last_seen"]).total_seconds() > max_age_seconds]
    for key in expired:
        del ACTIVE_REGIONS[key]
    return list(ACTIVE_REGIONS.items())
