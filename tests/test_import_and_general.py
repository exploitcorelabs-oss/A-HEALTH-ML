"""Real-record import (anonymisation, mapping, grouped training) and OpenAI general questions."""
import json
import os
import subprocess
import sys
from pathlib import Path

import httpx
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "examples"))
os.environ["AHEALTH_NO_AUTOAPP"] = "1"

from general_qa import GeneralQA, scrub  # noqa: E402
from import_records import extract_keywords, import_records, map_icd10, map_text_dx  # noqa: E402
from make_sample_export import make  # noqa: E402

CFG = json.loads((ROOT / "import_config.example.json").read_text())
SALT = "unit-test-salt-0123456789"


def test_diagnosis_mapping():
    assert map_icd10("K80.5") == "choledocholithiasis"
    assert map_icd10("k800") == "acute_cholecystitis"          # no dot, lower case
    assert map_icd10("K80.2") is None                          # gallstones without cholecystitis
    assert map_icd10("B54") == "malaria"
    assert map_text_dx("Severe Pre-eclampsia", {}) == "pre_eclampsia"
    assert map_text_dx("gastric malignancy", {}) == "gastric_malignancy"
    assert map_text_dx("Obstructive jaundice ?Ca head of pancreas", {}) == "obstructive_jaundice_ca_head_pancreas"
    assert map_text_dx("something else", {}) is None
    assert extract_keywords("homa, no vomiting, cough") == {"fever", "cough"}


def test_import_anonymises_and_maps():
    raw = make(300).astype(str)
    data, report = import_records(raw, CFG, SALT)
    assert {"Patient Name", "MRN", "Phone", "Date of Birth", "Visit Date"} <= set(report["identifier_columns_removed"])
    blob = data.to_csv(index=False)
    assert "Patient 0" not in blob and "MNH-" not in blob and "0700-000" not in blob
    assert data["patient_key"].str.fullmatch(r"[0-9a-f]{16}").all()
    assert data["age_years"].max() <= 90
    assert data["temperature_c"].dropna().between(33, 43).all()   # Fahrenheit values converted
    assert report["rows_out"] > 150 and "Unspecified illness" in report["unmapped_diagnoses"]
    # same patient -> same key, across imports, with the same salt
    again, _ = import_records(raw, CFG, SALT)
    assert (again["patient_key"] == data["patient_key"]).all()
    other, _ = import_records(raw, CFG, "different-salt-0123456789")
    assert not (other["patient_key"] == data["patient_key"]).any()


def test_train_on_imported_data_grouped_with_augmentation(tmp_path):
    raw = make(400).astype(str)
    data, _ = import_records(raw, CFG, SALT)
    csv = tmp_path / "real.csv"
    data.to_csv(csv, index=False)
    r = subprocess.run([sys.executable, str(ROOT / "train_model.py"), "--data", str(csv), "--out", str(tmp_path / "m.pkl"),
                        "--reports", str(tmp_path / "r"), "--cv", "3", "--augment-with", str(ROOT / "data/clinical_cases.csv")],
                       cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    assert "grouped by patient" in r.stdout and "augmentation check" in r.stdout
    assert (tmp_path / "m.card.json").exists()


# ---------------------------------------------------------------- general questions (OpenAI)
def fake_openai(captured: list):
    def handler(request: httpx.Request):
        captured.append(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": "Malaria is an infection spread by mosquitoes."}}]})
    return httpx.MockTransport(handler)


def test_scrub_removes_identifiers():
    s = scrub("I am Amina Juma, call 0712 345 678 or amina@x.com, born 12/03/1990, file MNH-123456", ["Amina Juma"])
    assert "Amina" not in s and "Juma" not in s and "0712" not in s and "@" not in s and "1990" not in s and "MNH" not in s


def test_general_qa_disabled_without_key(monkeypatch):
    for k in ("AHEALTH_OPENAI_API_KEY", "OPENAI_API_KEY", "AHEALTH_OPENAI_MODEL"):
        monkeypatch.delenv(k, raising=False)
    assert not GeneralQA().enabled


def test_service_general_questions(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from service.config import Settings
    from service.main import create_app

    monkeypatch.setenv("AHEALTH_DB_PATH", str(tmp_path / "t.db"))
    monkeypatch.setenv("AHEALTH_SECRET_KEY", "y" * 40)
    monkeypatch.setenv("AHEALTH_ADMIN_USER", "admin")
    monkeypatch.setenv("AHEALTH_ADMIN_PASSWORD", "AdminPass123")
    captured: list = []
    gq = GeneralQA(api_key="sk-test", model="test-model", transport=fake_openai(captured))
    with TestClient(create_app(Settings(), general_qa=gq)) as c:
        tok = lambda u, p: {"Authorization": "Bearer " + c.post("/auth/login", json={"username": u, "password": p}).json()["access_token"]}  # noqa: E731
        admin = tok("admin", "AdminPass123")
        c.post("/admin/users", json={"username": "drx", "password": "DoctorPass1", "role": "doctor"}, headers=admin)
        c.post("/admin/users", json={"username": "pat1", "password": "PatientPass1", "role": "patient",
                                     "patient_id": "DEMO-0001"}, headers=admin)
        dr, p1 = tok("drx", "DoctorPass1"), tok("pat1", "PatientPass1")
        rec = json.loads((ROOT / "examples/patient_record_pud.json").read_text())
        rec.pop("patient_id")
        assert c.put("/v1/patients/DEMO-0001", json=rec, headers=dr).status_code == 200

        # record question: answered locally, nothing sent out
        r = c.post("/v1/patients/DEMO-0001/ask", json={"question": "How do I take omeprazole?"}, headers=p1).json()
        assert "before breakfast" in r["answer"] and not captured

        # general question: goes to the AI with ONLY the scrubbed question
        r = c.post("/v1/patients/DEMO-0001/ask",
                   json={"question": "I am Demo Patient, what is malaria? call 0712345678"}, headers=p1).json()
        assert r["general_ai"] and "mosquitoes" in r["answer"]
        sent = json.dumps(captured[-1])
        for secret in ("Demo", "0712345678", "Omeprazole", "DEMO-0001", "Peptic"):
            assert secret not in sent
        assert captured[-1]["store"] is False

        assert c.post("/v1/general/ask", json={"question": "How to prevent malaria?"}, headers=dr).json()["general_ai"]
        assert c.post("/v1/general/ask", json={"question": "x"}).status_code == 401
