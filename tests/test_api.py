import numpy as np
import pytest
from fastapi.testclient import TestClient

import api.main as api_main

FEATURES = [
    "zone_id",
    "hour_of_day",
    "day_of_week",
    "is_peak_hour",
    "is_raining",
    "current_speed_kmh",
    "free_flow_speed_kmh",
    "delay_sec",
    "speed_ratio",
    "congestion_index",
    "prev_speed_ratio",
    "rolling_congestion_4w",
    "temp_c",
    "rain_mm",
]


class DummyLGBM:
    def predict(self, df, pred_contrib: bool = False):
        n_rows = len(df)
        if pred_contrib:
            # 14 feature SHAP values + 1 base_value column
            row = [0.02] * len(FEATURES) + [1.25]
            return np.array([row for _ in range(n_rows)])
        return np.array([1.53 for _ in range(n_rows)])


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(
        api_main.joblib,
        "load",
        lambda _: {"model": DummyLGBM(), "features": FEATURES},
    )
    with TestClient(api_main.app) as test_client:
        yield test_client


def test_clamp_surge_bounds():
    assert api_main.clamp_surge(0.4) == 1.0
    assert api_main.clamp_surge(3.9) == 2.5
    assert api_main.clamp_surge(1.678) == 1.68


def test_health_endpoint(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "healthy"
    assert body["model_loaded"] is True
    assert body["feature_count"] == len(FEATURES)


def test_predict_valid_payload(client):
    payload = {
        "zone_id": 6,
        "hour_of_day": 18,
        "day_of_week": 3,
        "is_peak_hour": 1,
        "is_raining": 1,
        "current_speed_kmh": 12.0,
        "free_flow_speed_kmh": 40.0,
        "delay_sec": 180,
        "speed_ratio": 0.30,
        "congestion_index": 0.70,
        "prev_speed_ratio": 0.35,
        "rolling_congestion_4w": 0.65,
        "temp_c": 24.5,
        "rain_mm": 4.2,
    }
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 200
    body = resp.json()
    assert 1.0 <= body["predicted_next_surge"] <= 2.5
    assert body["base_value"] == 1.25
    assert set(body["shap_contributions"].keys()) == set(FEATURES)


def test_predict_rejects_invalid_zone(client):
    payload = {
        "zone_id": 99,  # Out of valid 1-12 range
        "hour_of_day": 18,
        "day_of_week": 3,
        "is_peak_hour": 1,
        "is_raining": 0,
        "current_speed_kmh": 20.0,
        "free_flow_speed_kmh": 40.0,
        "delay_sec": 60,
        "speed_ratio": 0.5,
        "congestion_index": 0.5,
        "prev_speed_ratio": 0.5,
        "rolling_congestion_4w": 0.5,
        "temp_c": 26.0,
        "rain_mm": 0.0,
    }
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 422