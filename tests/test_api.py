"""API tests. Need Postgres: DATABASE_URL, or pgserver installed (else they skip)."""
import pytest

SAMPLE_TRANSACTION = {
    "V1": -1.3598, "V2": -0.0728, "V3": 2.5363, "V4": 1.3782,
    "V5": -0.3383, "V6": 0.4624, "V7": 0.2396, "V8": 0.0987,
    "V9": 0.3638, "V10": 0.0908, "V11": -0.5516, "V12": -0.6178,
    "V13": -0.9913, "V14": -0.3112, "V15": 1.4682, "V16": -0.4704,
    "V17": 0.2080, "V18": 0.0258, "V19": 0.4040, "V20": 0.2514,
    "V21": -0.0183, "V22": 0.2779, "V23": -0.1105, "V24": 0.0669,
    "V25": 0.1285, "V26": -0.1891, "V27": 0.1336, "V28": -0.0211,
    "Amount": 149.62,
}


def score(client, **overrides):
    r = client.post("/v1/score", json={**SAMPLE_TRANSACTION, **overrides})
    assert r.status_code == 200, r.text
    return r.json()


def test_health_reports_db_ok(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["db"] == "ok" and body["model_version"]


def test_score_response_shape(client):
    body = score(client)
    assert set(body) == {"decision_id", "model_version", "score", "flagged", "threshold"}
    assert 0.0 <= body["score"] <= 1.0
    assert body["flagged"] == (body["score"] >= body["threshold"])


def test_feedback_unknown_decision_404(client):
    r = client.post("/v1/decisions/00000000-0000-4000-8000-000000000000/feedback",
                    json={"is_fraud": True})
    assert r.status_code == 404


def test_score_feedback_stats_round_trip(client):
    assert client.get("/v1/stats").json() == {"hourly": [], "by_version": []}

    # An extreme input is not guaranteed to flag, so find one that does.
    flagged = None
    for amount in (0.0, 1.0, 100.0, 5000.0):
        for v14 in (-20.0, -10.0, -5.0):
            body = score(client, V14=v14, V12=v14, V10=v14, V17=v14, Amount=amount,
                         event_time="2013-09-02T10:15:00Z")
            if body["flagged"]:
                flagged = body
                break
        if flagged:
            break
    assert flagged, "could not construct a flagged transaction"
    unlabeled = score(client, event_time="2013-09-02T10:45:00Z")

    r = client.post(f"/v1/decisions/{flagged['decision_id']}/feedback", json={"is_fraud": True})
    assert r.status_code == 200
    assert r.json() == {"decision_id": flagged["decision_id"], "is_fraud": True}
    # feedback is an upsert: relabelling overwrites
    assert client.post(f"/v1/decisions/{flagged['decision_id']}/feedback",
                       json={"is_fraud": True, "source": "manual"}).status_code == 200

    stats = client.get("/v1/stats").json()
    (version_row,) = stats["by_version"]
    assert version_row["model_version"] == flagged["model_version"]
    assert version_row["decisions"] == 2
    assert version_row["labeled"] == 1 and version_row["pending_labels"] == 1
    assert version_row["tp"] == 1 and version_row["fp"] == 0 and version_row["fn"] == 0
    assert version_row["precision"] == 1.0 and version_row["recall"] == 1.0

    (hour_row,) = stats["hourly"]
    assert hour_row["volume"] == 2 and hour_row["flagged"] >= 1
    assert hour_row["hour"].startswith("2013-09-02T10:00:00")
    assert hour_row["latency_p95_ms"] is not None
    assert unlabeled["decision_id"] != flagged["decision_id"]

    # filters
    none = client.get("/v1/stats", params={"model_version": "nope"}).json()
    assert none == {"hourly": [], "by_version": []}
    later = client.get("/v1/stats", params={"since": "2013-09-02T11:00:00Z"}).json()
    assert later["hourly"] == []
