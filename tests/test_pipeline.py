"""Smoke tests: small dataset -> train -> predict -> patient Q&A."""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import generate_dataset as gd  # noqa: E402
from patient_assistant import answer, validate_record  # noqa: E402


def test_generator_schema_and_rules():
    df = gd.generate(n_per_class=30, seed=1)
    assert set(gd.ALL_FEATURES) <= set(df.columns)
    assert df[gd.TARGET].nunique() == len(gd.CONDITIONS)
    men = df[df.sex == "M"]
    assert men[["pregnant", "vaginal_bleeding", "amenorrhoea"]].sum().sum() == 0
    kids = df[df.age_years < 13]
    assert kids[["alcohol_history", "smoking", "pregnant"]].sum().sum() == 0
    assert df.loc[df.age_years >= 15, "muac_cm"].isna().all()


def test_train_and_predict(tmp_path):
    csv = tmp_path / "cases.csv"
    gd.generate(n_per_class=40, seed=3).to_csv(csv, index=False)
    model = tmp_path / "m.pkl"
    subprocess.run([sys.executable, str(ROOT / "train_model.py"), "--data", str(csv), "--out", str(model),
                    "--reports", str(tmp_path / "r"), "--cv", "3"], check=True, cwd=ROOT,
                   capture_output=True)
    from predict import predict
    res = predict(json.loads((ROOT / "examples/patient_jaundice.json").read_text()), top_k=3, model_path=model)
    assert len(res["top_predictions"]) == 3
    assert abs(sum(p["probability"] for p in res["top_predictions"])) <= 1.0001
    assert (tmp_path / "r" / "confusion_matrix.csv").exists()


def test_patient_answers_only_from_record():
    rec = json.loads((ROOT / "examples/patient_record_pud.json").read_text())
    assert validate_record(rec) == []
    assert "30 minutes before breakfast" in answer("how do I take omeprazole", rec)
    assert "not one of the medicines" in answer("Can I take ibuprofen?", rec)
    assert "emergency" in answer("I am vomiting blood", rec).lower()
    assert "Which medicine" in answer("how do I take it?", rec)
    assert "Peptic ulcer" in answer("what is my diagnosis?", rec)
