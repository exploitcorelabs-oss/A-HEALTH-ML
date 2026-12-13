"""End-to-end API tests: auth, roles, validation, records, patient Q&A, audit, drift."""
import json
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ["AHEALTH_NO_AUTOAPP"] = "1"

from fastapi.testclient import TestClient  # noqa: E402

from service.config import Settings  # noqa: E402
from service.main import create_app  # noqa: E402

ADMIN = ("admin", "AdminPass123")
RECORD = json.loads((ROOT / "examples/patient_record_pud.json").read_text())


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("AHEALTH_DB_PATH", str(tmp_path / "t.db"))
    monkeypatch.setenv("AHEALTH_SECRET_KEY", "x" * 40)
    monkeypatch.setenv("AHEALTH_ADMIN_USER", ADMIN[0])
    monkeypatch.setenv("AHEALTH_ADMIN_PASSWORD", ADMIN[1])
    with TestClient(create_app(Settings())) as c:
        yield c


def login(c, user, pw):
    r = c.post("/auth/login", json={"username": user, "password": pw})
    assert r.status_code == 200, r.text
    return {"Authorization": f"Bearer {r.json()['access_token']}"}


def setup_users(c):
    admin = login(c, *ADMIN)
    for body in ({"username": "drjane", "password": "DoctorPass1", "role": "doctor"},
                 {"username": "pat1", "password": "PatientPass1", "role": "patient", "patient_id": "DEMO-0001"},
                 {"username": "pat2", "password": "PatientPass2", "role": "patient", "patient_id": "DEMO-0002"}):
        assert c.post("/admin/users", json=body, headers=admin).status_code == 201
    return admin, login(c, "drjane", "DoctorPass1"), login(c, "pat1", "PatientPass1"), login(c, "pat2", "PatientPass2")


def put_record(c, auth, pid="DEMO-0001", **extra):
    body = {k: v for k, v in RECORD.items() if k != "patient_id"} | extra
    return c.put(f"/v1/patients/{pid}", json=body, headers=auth)


def test_health_and_auth_required(client):
    assert client.get("/health").json() == {"status": "ok"}
    assert client.get("/ready").json()["status"] == "ready"
    assert client.post("/v1/predict", json={"clinical": {}}).status_code == 401
    assert client.post("/auth/login", json={"username": "admin", "password": "wrong"}).status_code == 401
    r = client.get("/health")
    assert r.headers["X-Content-Type-Options"] == "nosniff" and "X-Request-ID" in r.headers


def test_lockout_after_failed_logins(client):
    for _ in range(5):
        client.post("/auth/login", json={"username": "admin", "password": "nope"})
    assert client.post("/auth/login", json={"username": ADMIN[0], "password": ADMIN[1]}).status_code == 429


def test_roles_and_prediction(client):
    admin, doctor, pat1, _ = setup_users(client)
    payload = {"clinical": json.loads((ROOT / "examples/patient_jaundice.json").read_text()), "top_k": 3}
    r = client.post("/v1/predict", json=payload, headers=doctor)
    assert r.status_code == 200
    assert r.json()["top_predictions"][0]["diagnosis"] == "obstructive_jaundice_ca_head_pancreas"
    assert client.post("/v1/predict", json=payload, headers=pat1).status_code == 403
    assert client.post("/v1/predict", json=payload, headers=admin).status_code == 403
    weak = {"username": "weak", "password": "alllowercase1", "role": "doctor"}
    assert client.post("/admin/users", json=weak, headers=admin).status_code == 422
    assert client.post("/admin/users", json=weak, headers=doctor).status_code == 403


def test_input_validation(client):
    _, doctor, _, _ = setup_users(client)
    bad = [{"temprature_c": 37}, {"o2_sat": 140}, {"sbp": 80, "dbp": 95}, {"sex": "M", "pregnant": True},
           {"pain_site": "elbow"}]
    for clinical in bad:
        r = client.post("/v1/predict", json={"clinical": clinical}, headers=doctor)
        assert r.status_code == 422, clinical
        assert r.json()["detail"] == "invalid input"


def test_patient_record_flow_and_isolation(client):
    _, doctor, pat1, pat2 = setup_users(client)
    r = put_record(client, doctor)
    assert r.status_code == 200 and r.json()["version"] == 1
    assert put_record(client, doctor, expected_version=0).status_code == 409   # stale write rejected
    assert put_record(client, doctor, expected_version=1).json()["version"] == 2

    own = client.get("/v1/patients/DEMO-0001", headers=pat1).json()
    assert own["prescriptions"][0]["drug"] == "Omeprazole" and "clinical" not in own
    assert client.get("/v1/patients/DEMO-0001", headers=pat2).status_code == 404       # other patient
    assert client.post("/v1/patients/DEMO-0001/differentials", headers=pat1).status_code == 403

    a = client.post("/v1/patients/DEMO-0001/ask", json={"question": "How do I take omeprazole?"}, headers=pat1).json()
    assert "before breakfast" in a["answer"] and not a["emergency"]
    e = client.post("/v1/patients/DEMO-0001/ask", json={"question": "I am vomiting blood"}, headers=pat1).json()
    assert e["emergency"]
    assert client.post("/v1/patients/DEMO-0001/ask", json={"question": "hi"}, headers=pat2).status_code == 404

    d = client.post("/v1/patients/DEMO-0001/differentials", headers=doctor).json()
    assert d["confirmed_diagnosis_rank"] == 1


def test_bad_diagnosis_code_rejected(client):
    _, doctor, _, _ = setup_users(client)
    r = put_record(client, doctor, doctor={"confirmed_diagnosis_code": "not_a_condition"})
    assert r.status_code == 422


def test_audit_and_drift(client):
    admin, doctor, pat1, _ = setup_users(client)
    put_record(client, doctor)
    client.post("/v1/patients/DEMO-0001/ask", json={"question": "what medicines"}, headers=pat1)
    actions = {e["action"] for e in client.get("/admin/audit", headers=admin).json()}
    assert {"login", "user_create", "patient_upsert", "patient_question"} <= actions
    assert client.get("/admin/audit", headers=doctor).status_code == 403

    pay = {"clinical": {"age_years": 70, "sex": "M", "haematuria": True}}
    for _ in range(35):  # skewed traffic: elderly men with haematuria only
        client.post("/v1/predict", json=pay, headers=doctor)
    rep = client.get("/admin/monitoring/drift", headers=admin).json()
    assert rep["status"] == "significant" and "haematuria" in rep["significant"]


def test_tampered_model_refused(tmp_path, monkeypatch):
    model = tmp_path / "m.pkl"
    model.write_bytes((ROOT / "clinical_triage_model.pkl").read_bytes() + b"x")
    (tmp_path / "m.card.json").write_text((ROOT / "clinical_triage_model.card.json").read_text())
    monkeypatch.setenv("AHEALTH_MODEL_PATH", str(model))
    monkeypatch.setenv("AHEALTH_DB_PATH", str(tmp_path / "t.db"))
    with pytest.raises(RuntimeError, match="hash"):
        with TestClient(create_app(Settings())):
            pass


def test_production_requires_secret(monkeypatch):
    monkeypatch.setenv("AHEALTH_ENV", "production")
    monkeypatch.delenv("AHEALTH_SECRET_KEY", raising=False)
    with pytest.raises(RuntimeError):
        create_app(Settings())
