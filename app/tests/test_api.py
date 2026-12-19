"""Testes da API: integração do modelo com o back-end."""
import pytest

from app import create_app

VALID = {"gender": "Male", "occupation": "Engineer", "bmi_category": "Normal", "age": 35,
         "sleep_duration": 7.5, "physical_activity": 60, "stress_level": 4,
         "systolic_bp": 125, "diastolic_bp": 82}


@pytest.fixture(scope="module")
def client():
    return create_app().test_client()


def test_health(client):
    assert client.get("/health").get_json() == {"status": "ok"}


def test_index_renders_form(client):
    assert b"<form" in client.get("/").data


def test_predict_valid_payload(client):
    resp = client.post("/predict", json=VALID)
    body = resp.get_json()
    assert resp.status_code == 200
    assert body["predicted_class"] in (0, 1)
    assert 0 <= body["probability"] <= 1


def test_predict_low_stress_long_sleep_is_good(client):
    body = client.post("/predict", json={**VALID, "stress_level": 3, "sleep_duration": 8.2}).get_json()
    assert body["predicted_class"] == 1


def test_predict_high_stress_short_sleep_is_not_good(client):
    body = client.post("/predict", json={**VALID, "stress_level": 8, "sleep_duration": 6.0}).get_json()
    assert body["predicted_class"] == 0


def test_predict_missing_field(client):
    payload = {k: v for k, v in VALID.items() if k != "age"}
    assert client.post("/predict", json=payload).status_code == 400


def test_predict_out_of_range(client):
    assert client.post("/predict", json={**VALID, "age": 500}).status_code == 400


def test_predict_invalid_category(client):
    assert client.post("/predict", json={**VALID, "gender": "X"}).status_code == 400


def test_predict_non_numeric(client):
    assert client.post("/predict", json={**VALID, "sleep_duration": "abc"}).status_code == 400
