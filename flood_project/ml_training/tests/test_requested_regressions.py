"""Regression checks for time alignment, cache fallbacks, feature order and routing."""
from datetime import datetime, timezone, timedelta
import numpy as np


def test_weather_now_idx_tracks_current_hour_in_240_hour_payload():
    from services.weather_service import _parse_weather_response

    offset = 19800
    local_now = (datetime.now(timezone.utc) + timedelta(seconds=offset)).replace(minute=0, second=0, microsecond=0, tzinfo=None)
    start = local_now - timedelta(hours=239)
    times = [(start + timedelta(hours=i)).isoformat(timespec="minutes") for i in range(240)]
    parsed = _parse_weather_response({
        "utc_offset_seconds": offset,
        "timezone": "Asia/Kolkata",
        "hourly": {"time": times, "precipitation": list(range(240))},
        "daily": {},
    })
    assert parsed["now_idx"] == 239
    assert parsed["current"]["time"] == times[239]


def test_gbm_daily_order_uses_oldest_t1d_and_newest_t10d():
    from models.gbm_gauge_model import FEATURE_NAMES, _prepare_feature_row

    rainfall = {f"rainfall_t{i}d": float(i) for i in range(1, 11)}
    row = _prepare_feature_row(rainfall)[0]
    values = dict(zip(FEATURE_NAMES, row))
    assert values["rainfall_t1d"] == 1.0
    assert values["rainfall_t10d"] == 10.0
    assert values["rainfall_sum_1d"] == 10.0
    assert values["rainfall_sum_3d"] == 27.0


def test_shared_pipeline_feature_row_matches_inference_within_tolerance():
    from models.gbm_feature_math import derive_gauge_features
    from models.gbm_gauge_model import FEATURE_NAMES, _prepare_feature_row

    daily = [0.2, 0.5, 2.0, 4.0, 1.0, 0.0, 3.0, 6.0, 8.0, 10.0]
    pipeline_row = derive_gauge_features(
        daily, month=8, event_duration=4, dfsi=0.4, lat=18.5, lon=73.8,
        danger=2.0, warning=1.5, area=250, relief=500, drainage=0.7,
        relief_ratio=0.2, annual_rain=900,
    )
    inference_row = _prepare_feature_row(pipeline_row)[0]
    pipeline_vector = np.asarray([pipeline_row[name] for name in FEATURE_NAMES], dtype=np.float32)
    np.testing.assert_allclose(inference_row, pipeline_vector, atol=1e-6)


def test_gbm_response_reports_imputations_and_low_confidence():
    from models.gbm_gauge_model import predict_water_level

    result = predict_water_level({"rainfall_t1d": 1.0, "rainfall_t10d": 2.0}, model=None)
    assert result["features_imputed"]
    assert len(result["features_imputed"]) > 3
    assert result["low_confidence"] is True


def test_sensor_routes_do_not_create_virtual_active_stations():
    from api.sensor_routes import list_sensors

    assert list_sensors(lat=18.52, lng=73.85) == []


def test_relative_terrain_and_river_proximity_are_nonzero_for_low_hill_point():
    from services.prediction_service import relative_terrain_risk_factor

    point = relative_terrain_risk_factor(500, [500, 520, 550, 600, 650], nearest_river_km=1.0)
    higher_point = relative_terrain_risk_factor(650, [500, 520, 550, 600, 650], nearest_river_km=1.0)
    assert point > 0
    assert point > higher_point


def test_alert_deduplication_is_per_region_rule_and_severity():
    from services import alert_service

    alert_service._active_alerts.clear()
    base = {"rainfall_1h": 25, "region_key": "18.5:73.8", "lat": 18.5, "lng": 73.8}
    assert len(alert_service.evaluate_alerts(base)) == 1
    assert alert_service.evaluate_alerts({**base, "rainfall_1h": 30}) == []
    other_region = {**base, "region_key": "18.6:73.8", "lat": 18.6}
    assert len(alert_service.evaluate_alerts(other_region)) == 1


def test_weather_uses_expired_cache_on_request_failure():
    from services import weather_service as svc

    svc._cache.clear()
    stale = {"now_idx": 3, "current": {"rainfall_1h": 4}, "hourly": [1]}
    svc._cache[svc._cache_key(1, 2)] = {"data": stale, "fetched_at": 0}

    result = svc.get_stale_weather_cache(1, 2)
    assert result["stale"] is True
    assert result["current"] == stale["current"]


def test_osm_converts_two_node_ways_and_relation_holes():
    from services.osm_service import _osm_to_geojson

    data = {"elements": [
        {"type": "way", "id": 1, "tags": {"waterway": "river"}, "geometry": [{"lon": 0, "lat": 0}, {"lon": 1, "lat": 1}]},
        {"type": "relation", "id": 2, "tags": {"natural": "water"}, "members": [
            {"type": "way", "role": "outer", "geometry": [{"lon": 0, "lat": 0}, {"lon": 4, "lat": 0}, {"lon": 4, "lat": 4}, {"lon": 0, "lat": 4}, {"lon": 0, "lat": 0}]},
            {"type": "way", "role": "inner", "geometry": [{"lon": 1, "lat": 1}, {"lon": 2, "lat": 1}, {"lon": 2, "lat": 2}, {"lon": 1, "lat": 2}, {"lon": 1, "lat": 1}]},
        ]},
    ]}
    features = _osm_to_geojson(data)["features"]
    assert features[0]["geometry"]["type"] == "LineString"
    assert len(features[1]["geometry"]["coordinates"]) == 2


def test_osm_cache_key_includes_radius():
    from services.osm_service import _cache_key

    assert _cache_key(18.5, 73.8, 3) != _cache_key(18.5, 73.8, 20)


def test_route_ranking_prefers_route_with_less_river_overlap():
    from services.route_service import rank_routes

    routes = {
        "code": "Ok", "routes": [
            {"distance": 1000, "duration": 600, "geometry": {"type": "LineString", "coordinates": [[0, 0], [1, 0]]}},
            {"distance": 1100, "duration": 650, "geometry": {"type": "LineString", "coordinates": [[0, 0], [0, 1]]}},
        ]}

    flood = {"type": "FeatureCollection", "features": [{
        "type": "Feature", "geometry": {"type": "Polygon", "coordinates": [[[0.3, -0.05], [0.6, -0.05], [0.6, 0.05], [0.3, 0.05], [0.3, -0.05]]]},
        "properties": {"natural": "water", "water": "river"},
    }]}
    ranked = rank_routes(routes, flood)
    assert ranked[0]["flood_overlap"] < ranked[1]["flood_overlap"]
