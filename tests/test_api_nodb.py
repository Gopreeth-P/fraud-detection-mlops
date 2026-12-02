"""API tests that need no Postgres (app started without DATABASE_URL)."""
import pytest

from tests.test_api import SAMPLE_TRANSACTION


def test_root(client_nodb):
    assert client_nodb.get("/").json() == {"status": "API is running"}


def test_health_db_disabled(client_nodb):
    body = client_nodb.get("/health").json()
    assert body["status"] == "ok" and body["db"] == "disabled" and body["model_version"]


def test_missing_field_returns_422(client_nodb):
    incomplete = {k: v for k, v in SAMPLE_TRANSACTION.items() if k != "Amount"}
    assert client_nodb.post("/v1/score", json=incomplete).status_code == 422


@pytest.mark.parametrize("bad", ["NaN", "Infinity", "-Infinity"])
def test_nan_inf_rejected(client_nodb, bad):
    assert client_nodb.post("/v1/score", json={**SAMPLE_TRANSACTION, "V1": bad}).status_code == 422


def test_negative_amount_rejected(client_nodb):
    assert client_nodb.post("/v1/score", json={**SAMPLE_TRANSACTION, "Amount": -1.0}).status_code == 422


def test_extra_field_time_rejected(client_nodb):
    assert client_nodb.post("/v1/score", json={**SAMPLE_TRANSACTION, "Time": 0.0}).status_code == 422


def test_old_predict_removed(client_nodb):
    assert client_nodb.post("/predict", json=SAMPLE_TRANSACTION).status_code == 404


def test_db_endpoints_return_503(client_nodb):
    assert client_nodb.post("/v1/score", json=SAMPLE_TRANSACTION).status_code == 503
    assert client_nodb.get("/v1/stats").status_code == 503
    r = client_nodb.post("/v1/decisions/00000000-0000-4000-8000-000000000000/feedback",
                         json={"is_fraud": True})
    assert r.status_code == 503 and r.json() == {"detail": "database not configured"}


def test_ask_503_without_db(client_nodb):
    r = client_nodb.post("/v1/ask", json={"question": "how many decisions?"})
    assert r.status_code == 503 and r.json() == {"detail": "database not configured"}


@pytest.mark.parametrize("q", ["", "x" * 501])
def test_ask_validates_question_length(client_nodb, q):
    assert client_nodb.post("/v1/ask", json={"question": q}).status_code == 422
