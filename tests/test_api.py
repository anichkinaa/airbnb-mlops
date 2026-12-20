import pickle

import pytest
from fastapi.testclient import TestClient

import api.main as api_main

LISTING = {
    "latitude": 51.5111,
    "longitude": -0.19825,
    "accommodates": 2,
    "bathrooms": 1.0,
    "bedrooms": 1.0,
    "beds": 1.0,
    "minimum_nights": 3,
    "neighbourhood_cleansed": "Kensington and Chelsea",
    "property_type": "Entire rental unit",
    "room_type": "Entire home/apt",
}


@pytest.fixture
def client(fitted_pipeline, tmp_path, monkeypatch):
    path = tmp_path / "model.pkl"
    with open(path, "wb") as f:
        pickle.dump(fitted_pipeline, f)
    monkeypatch.setattr(api_main, "MODEL_PATH", str(path))
    with TestClient(api_main.app) as c:  # with запускает lifespan -> загрузка модели
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "model_loaded": True}


def test_predict_returns_price(client, fitted_pipeline):
    r = client.post("/predict", json=LISTING)
    assert r.status_code == 200
    price = r.json()["price"]
    assert price > 0
    import pandas as pd

    expected = float(fitted_pipeline.predict(pd.DataFrame([LISTING]))[0])
    assert price == pytest.approx(expected, abs=0.01)


def test_predict_optional_fields_missing(client):
    payload = {k: v for k, v in LISTING.items() if k not in ("bathrooms", "beds")}
    r = client.post("/predict", json=payload)
    assert r.status_code == 200


def test_predict_validation_error(client):
    r = client.post("/predict", json={**LISTING, "room_type": "Castle", "accommodates": 0})
    assert r.status_code == 422
