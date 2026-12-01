"""
test_pune_routing.py — Pune Evacuation Routing & Risk Integration Tests (Item 7)
=================================================================================
Tests 3 Pune flood-evacuation scenarios + 1 NoRoute case via /api/map/evacuation-route,
confirming that the route scorer consumes current risk output from prediction_service.
"""

from fastapi.testclient import TestClient
from main import app

client = TestClient(app)


def _pune_flood_geojson():
    # Mula-Mutha river corridor polygon across central Pune
    return {
        "type": "FeatureCollection",
        "degraded": False,
        "features": [
            {
                "type": "Feature",
                "properties": {"name": "Mutha River Floodplain"},
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[
                        [73.835, 18.505],
                        [73.865, 18.505],
                        [73.865, 18.525],
                        [73.835, 18.525],
                        [73.835, 18.505],
                    ]],
                },
            }
        ],
    }


def _mock_osrm_for_coords(coords_list):
    return {
        "code": "Ok",
        "routes": [
            {
                "distance": 4200.0,
                "duration": 620.0,
                "geometry": {"type": "LineString", "coordinates": coords_list[0]},
            },
            {
                "distance": 6100.0,
                "duration": 780.0,
                "geometry": {"type": "LineString", "coordinates": coords_list[1]},
            },
        ],
    }


def test_pune_3_scenarios_use_current_risk(monkeypatch):
    scenarios = [
        {
            "name": "Sinhagad Rd to Kothrud",
            "origin": (18.4920, 73.8280),
            "dest": (18.5074, 73.8077),
            "routes": [
                [[73.828, 18.492], [73.850, 18.515], [73.8077, 18.5074]],  # crosses Mutha zone
                [[73.828, 18.492], [73.815, 18.498], [73.8077, 18.5074]],  # avoids Mutha zone
            ],
        },
        {
            "name": "Kasba Peth to Deccan High Ground",
            "origin": (18.5204, 73.8567),
            "dest": (18.5167, 73.8414),
            "routes": [
                [[73.8567, 18.5204], [73.8490, 18.5180], [73.8414, 18.5167]],
                [[73.8567, 18.5204], [73.8560, 18.5320], [73.8414, 18.5167]],
            ],
        },
        {
            "name": "Hadapsar to Kharadi",
            "origin": (18.5089, 73.9259),
            "dest": (18.5515, 73.9370),
            "routes": [
                [[73.9259, 18.5089], [73.860, 18.518], [73.9370, 18.5515]],
                [[73.9259, 18.5089], [73.9310, 18.5300], [73.9370, 18.5515]],
            ],
        },
    ]

    async def _mock_water(lat, lng, radius_km=10):
        return _pune_flood_geojson()

    monkeypatch.setattr("api.map_routes.fetch_water_bodies", _mock_water)

    for sc in scenarios:
        async def _mock_osrm(url, params, _routes=sc["routes"]):
            return _mock_osrm_for_coords(_routes)

        monkeypatch.setattr("services.route_service._fetch_osrm", _mock_osrm)

        # Run once with LOW current risk (15.0) and once with HIGH current risk (88.0)
        risk_scores_by_level = {}
        for risk_val, risk_lbl in [(15.0, "LOW"), (88.0, "HIGH")]:
            async def _mock_risk(lat, lng, _v=risk_val, _l=risk_lbl):
                return {"score": _v, "level": _l}

            monkeypatch.setattr("api.map_routes.prediction_service.compute_risk_score", _mock_risk)

            resp = client.get(
                f"/api/map/evacuation-route?origin_lat={sc['origin'][0]}&origin_lng={sc['origin'][1]}"
                f"&dest_lat={sc['dest'][0]}&dest_lng={sc['dest'][1]}"
            )
            assert resp.status_code == 200, f"{sc['name']} failed: {resp.text}"
            data = resp.json()
            assert data["count"] == 2
            assert data["current_risk_score"] == risk_val
            assert data["current_risk_level"] == risk_lbl
            routes = data["routes"]
            assert routes[0]["id"] == "route_0"
            assert routes[0]["risk_score"] <= routes[1]["risk_score"]
            assert routes[0]["regional_risk_used"] == risk_val
            risk_scores_by_level[risk_lbl] = routes[0]["risk_score"]

        # Confirm high regional risk increases the safest route's composite risk_score
        assert risk_scores_by_level["HIGH"] > risk_scores_by_level["LOW"], (
            f"{sc['name']}: expected HIGH risk ({risk_scores_by_level['HIGH']}) > LOW risk ({risk_scores_by_level['LOW']})"
        )


def test_pune_no_route_case(monkeypatch):
    async def _mock_water(lat, lng, radius_km=10):
        return _pune_flood_geojson()

    async def _mock_risk(lat, lng):
        return {"score": 72.5, "level": "HIGH"}

    async def _mock_osrm_no_route(url, params):
        return {"code": "NoRoute", "routes": []}

    monkeypatch.setattr("api.map_routes.fetch_water_bodies", _mock_water)
    monkeypatch.setattr("api.map_routes.prediction_service.compute_risk_score", _mock_risk)
    monkeypatch.setattr("services.route_service._fetch_osrm", _mock_osrm_no_route)

    resp = client.get(
        "/api/map/evacuation-route?origin_lat=18.5204&origin_lng=73.8567&dest_lat=18.5074&dest_lng=73.8077"
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["count"] == 1
    assert data["current_risk_score"] == 72.5
    fallback_route = data["routes"][0]
    assert fallback_route["fallback"] is True
    assert fallback_route["id"] == "route_fallback"
    assert fallback_route["regional_risk_used"] == 72.5
