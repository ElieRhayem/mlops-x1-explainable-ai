
import pytest

from fastapi.testclient import TestClient

from src.x1.api.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


def get_payload(model_variant):
    return {
        "model_variant": model_variant,
        "age": 35,
        "job": "management",
        "marital": "married",
        "education": "tertiary",
        "default": "no",
        "balance": 1200,
        "housing": "no",
        "loan": "no",
        "contact": "cellular",
        "day_of_week": 15,
        "month": "may",
        "duration": (
            250 if model_variant == "model_a_all_features"
            else None
        ),
        "campaign": 1,
        "pdays": -1,
        "previous": 0,
        "poutcome": "unknown",
    }


def test_health_endpoint(client):
    response = client.get("/health")

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "healthy"

    assert set(data["loaded_models"]) == {
        "model_a_all_features",
        "model_b_without_duration",
    }


@pytest.mark.parametrize(
    "variant",
    [
        "model_a_all_features",
        "model_b_without_duration",
    ],
)
def test_explain_endpoint(client, variant):
    response = client.post(
        "/explain",
        json=get_payload(variant),
    )

    assert response.status_code == 200

    data = response.json()

    assert data["model_variant"] == variant
    assert data["prediction"] in [0, 1]

    assert data["prediction_label"] in ["yes", "no"]

    assert 0 <= data["subscription_probability"] <= 1

    assert data["computation_time_ms"] >= 0

    explanation = data["explanation"]

    assert "individual_ice" in explanation

    assert "global_permutation_importance" in explanation

    ice = explanation["individual_ice"]

    assert "pdays" in ice
    assert "month" in ice

    if variant == "model_a_all_features":
        assert "duration" in ice
    else:
        assert "duration" not in ice


def test_model_a_requires_duration(client):
    payload = get_payload("model_a_all_features")

    payload["duration"] = None

    response = client.post(
        "/explain",
        json=payload,
    )

    assert response.status_code == 422


def test_unknown_model_variant(client):
    payload = get_payload("model_b_without_duration")

    payload["model_variant"] = "unknown_model"

    response = client.post(
        "/explain",
        json=payload,
    )

    assert response.status_code == 422
