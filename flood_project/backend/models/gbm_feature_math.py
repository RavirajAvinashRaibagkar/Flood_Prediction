"""Shared feature formulas for the v4 gauge training and inference pipelines."""
import math


def derive_gauge_features(daily_rain, *, month=None, event_duration=5.0,
                          dfsi=0.5, lat=None, lon=None, danger=None,
                          warning=None, area=None, relief=None,
                          drainage=None, relief_ratio=None, annual_rain=None):
    """Derive v4 fields from ten daily totals ordered oldest to newest."""
    rain = [max(0.0, float(value) if value is not None and math.isfinite(float(value)) else 0.0) for value in daily_rain][-10:]
    if len(rain) < 10:
        rain = [0.0] * (10 - len(rain)) + rain
    total3, total5, total10 = sum(rain[-3:]), sum(rain[-5:]), sum(rain)
    area_safe = float(area) if area is not None and math.isfinite(float(area)) and float(area) > 0 else 1000.0
    danger = float(danger) if danger is not None else None
    warning = float(warning) if warning is not None else (danger * 0.95 if danger is not None else None)
    rainy = [i for i, value in enumerate(reversed(rain)) if value >= 1.0]
    api = 0.0
    for value in rain:
        api = api * 0.85 + value
    return {
        **{f"rainfall_t{i + 1}d": value for i, value in enumerate(rain)},
        "rainfall_sum_1d": rain[-1], "rainfall_sum_3d": total3,
        "rainfall_sum_5d": total5, "rainfall_sum_10d": total10,
        "rainfall_max_daily": max(rain),
        "days_since_last_rain": float(rainy[0] if rainy else 10),
        "antecedent_precipitation_index": api,
        "event_duration_days": float(event_duration or 5.0),
        "dfsi_severity_index": float(dfsi if dfsi is not None else 0.5),
        "lat": lat, "lon": lon, "danger_level_m": danger,
        "warning_level_m": warning, "catchment_area_km2": area,
        "catchment_relief_m": relief, "drainage_density": drainage,
        "relief_ratio": relief_ratio, "annual_precipitation_mm": annual_rain,
        "start_month": float(month) if month is not None else None,
        "is_monsoon": float(month in (6, 7, 8, 9)) if month is not None else None,
        "rainfall_intensity": max(rain) / (total10 + 1e-4),
        "antecedent_rain_ratio": (total10 - total3) / (total10 + 1e-4),
        "catchment_rain_norm_3d": total3 / math.log1p(area_safe),
        "catchment_rain_norm_10d": total10 / (math.sqrt(area_safe) + 1.0),
        "danger_warning_spread": danger - warning if danger is not None and warning is not None else None,
        "danger_relief_ratio": danger / (float(relief or 100.0) + 1.0) if danger is not None else None,
    }
