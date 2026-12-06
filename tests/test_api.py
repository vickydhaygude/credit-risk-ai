import io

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
    assert client.get("/").status_code == 200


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
    last = client.get("/v1/decisions", params={"limit": 1}).json()["items"][0]
    assert last["request_id"] == "req-123" and last["applicant_id"] == "A-1"
    assert last["channel"] == "api" and last["reasons"] and "inputs" not in last
    detail = client.get(f"/v1/decisions/{last['id']}").json()
    assert detail["inputs"] and detail["summary"]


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


def test_history_filters_and_stats(client):
    ex = client.get("/v1/model/schema").json()["examples"]
    client.post("/v1/score/batch", json={"applicants": [{**ex["P4"], "applicant_id": "risky-1"}, ex["P1"]]})
    found = client.get("/v1/decisions", params={"q": "risky-1"}).json()
    assert found["total"] >= 1 and found["items"][0]["applicant_id"] == "risky-1"
    declines = client.get("/v1/decisions", params={"decision": "DECLINE"}).json()
    assert all(i["decision"] == "DECLINE" for i in declines["items"])
    assert client.get("/v1/decisions", params={"decision": "MAYBE"}).status_code == 422
    assert client.get("/v1/decisions/999999999").status_code == 404
    st = client.get("/v1/stats").json()
    assert st["total"] >= 2 and "DECLINE" in st["by_decision"] and st["top_adverse_reasons"]


def test_model_report_and_versions(client):
    rep = client.get("/v1/model/report").json()
    assert rep["champion"] in rep["test_results"] and rep["fairness"] and rep["global_importance"]
    versions = client.get("/v1/model/versions").json()
    assert sum(v["active"] for v in versions) == 1


def test_upload_csv_and_two_file_join(client, sample_dir):
    import pandas as pd

    bureau = pd.read_csv(sample_dir / "bureau.csv").head(30)
    internal = pd.read_csv(sample_dir / "internal.csv")
    internal = internal[internal.PROSPECTID.isin(bureau.PROSPECTID)]
    merged = internal.merge(bureau, on="PROSPECTID")
    r = client.post("/v1/score/upload", files={"file": ("apps.csv", merged.to_csv(index=False), "text/csv")})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["count"] == 30 and body["missing_columns"] == []
    assert body["results"][0]["applicant_id"] == str(merged.PROSPECTID.iloc[0])
    assert body["results"][0]["top_reasons"]

    two = client.post("/v1/score/upload", files={
        "file": ("bureau.csv", bureau.to_csv(index=False), "text/csv"),
        "internal": ("internal.csv", internal.to_csv(index=False), "text/csv")})
    assert two.status_code == 200 and two.json()["count"] == 30

    buf = io.BytesIO()
    merged.to_excel(buf, index=False)
    xl = client.post("/v1/score/upload", files={"file": ("apps.xlsx", buf.getvalue(), "application/octet-stream")})
    assert xl.status_code == 200 and xl.json()["count"] == 30
    bad = client.post("/v1/score/upload", files={"file": ("apps.txt", b"x", "text/plain")})
    assert bad.status_code == 415
