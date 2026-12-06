import json

import pytest
from fastapi.testclient import TestClient

from credit_risk.api.app import create_app


@pytest.fixture()
def client(trained, service):
    cfg, _ = trained
    return TestClient(create_app(service=service, cfg=cfg))


def test_health_and_ui(client):
    assert client.get("/health/live").json() == {"status": "ok"}
    assert client.get("/health/ready").json()["status"] == "ready"
    assert "Credit Risk Console" in client.get("/").text


def test_model_endpoints(client):
    info = client.get("/v1/model").json()
    assert info["classes"] == ["P1", "P2", "P3", "P4"]
    schema = client.get("/v1/model/schema").json()
    assert schema["fields"] and schema["examples"]
    edu = [f for f in schema["fields"] if f["name"] == "EDUCATION"]
    if edu:  # submitted as text, so the UI must render it as a category
        assert edu[0]["type"] == "category" and "GRADUATE" in edu[0]["options"]
    for ex in schema["examples"].values():
        r = client.post("/v1/score", json={"applicant": ex}).json()["result"]
        assert not any("EDUCATION" in w for w in r["data_quality_warnings"])


def test_score_round_trip_and_logging(client, trained):
    cfg, _ = trained
    ex = client.get("/v1/model/schema").json()["examples"]["P4"]
    resp = client.post("/v1/score", json={"applicant": {**ex, "applicant_id": "A-1"}, "include_narrative": True},
                       headers={"x-request-id": "req-123"})
    assert resp.status_code == 200
    assert resp.headers["x-request-id"] == "req-123"
    body = resp.json()
    r = body["result"]
    assert r["applicant_id"] == "A-1"
    assert r["decision"] in {"DECLINE", "MANUAL_REVIEW"}
    assert r["narrative"]["source"] == "template"
    last = json.loads(cfg.path(cfg.monitoring.prediction_log).read_text().splitlines()[-1])
    assert last["request_id"] == "req-123" and last["applicant_id"] == "A-1"


def test_validation_errors(client):
    assert client.post("/v1/score", json={"applicant": {"AGE": -1}}).status_code == 422
    assert client.post("/v1/score", json={"applicant": {"AGE": "abc"}}).status_code == 422
    assert client.post("/v1/score", json={}).status_code == 422
    assert client.post("/v1/score/batch", json={"applicants": []}).status_code == 422
    # The bureau's -99999 "not available" code is accepted
    assert client.post("/v1/score", json={"applicant": {"AGE": -99999}}).status_code == 200


def test_batch_and_metrics(client):
    ex = list(client.get("/v1/model/schema").json()["examples"].values())
    body = client.post("/v1/score/batch", json={"applicants": ex * 5, "include_explanations": False}).json()
    assert body["count"] == len(ex) * 5
    assert all(r["explanation"] is None for r in body["results"])
    assert "credit_risk_decisions_total" in client.get("/metrics").text


def test_drift_endpoint(client):
    ex = list(client.get("/v1/model/schema").json()["examples"].values())
    client.post("/v1/score/batch", json={"applicants": ex * 20})
    out = client.get("/v1/monitoring/drift").json()
    assert "features" in out and "predictions" in out


def test_api_key_enforced(client, monkeypatch):
    monkeypatch.setenv("API_KEYS", "secret-1,secret-2")
    assert client.get("/v1/model").status_code == 401
    assert client.get("/v1/model", headers={"X-API-Key": "wrong"}).status_code == 401
    assert client.get("/v1/model", headers={"X-API-Key": "secret-2"}).status_code == 200
    assert client.get("/health/live").status_code == 200  # probes stay open


def test_reload(client):
    r = client.post("/v1/admin/reload", json={})
    assert r.status_code == 200 and r.json()["status"] == "reloaded"
    assert client.post("/v1/admin/reload", json={"version": "nope"}).status_code == 404
