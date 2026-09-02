"""
test_api.py
-----------
Integration tests for the FastAPI endpoints using TestClient.
Run with: pytest tests/ -v
"""

import os
import sys

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app.main import app  # noqa: E402

client = TestClient(app)


def test_health_endpoint() -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert "status" in response.json()


def test_train_endpoint() -> None:
    response = client.post("/train")
    assert response.status_code == 200
    body = response.json()
    assert "metrics" in body
    assert body["metrics"]["accuracy"] > 0.8


def test_metadata_endpoint_after_training() -> None:
    client.post("/train")
    response = client.get("/metadata")
    assert response.status_code == 200
    body = response.json()
    assert len(body["feature_names"]) == 30


def test_predict_endpoint_valid_input() -> None:
    client.post("/train")
    meta = client.get("/metadata").json()
    sample = {name: 1.0 for name in meta["feature_names"]}

    response = client.post("/predict", json={"features": sample})
    assert response.status_code == 200
    body = response.json()
    assert "predicted_class" in body
    assert "confidence" in body


def test_predict_endpoint_missing_feature() -> None:
    client.post("/train")
    meta = client.get("/metadata").json()
    incomplete = {name: 1.0 for name in meta["feature_names"][:-1]}

    response = client.post("/predict", json={"features": incomplete})
    assert response.status_code == 422


def test_history_endpoint_returns_list() -> None:
    response = client.get("/history")
    assert response.status_code == 200
    assert isinstance(response.json(), list)
