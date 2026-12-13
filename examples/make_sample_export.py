#!/usr/bin/env python3
"""Make a FAKE, messy 'hospital export' (from synthetic cases) to try import_records.py on.

Everything here is invented: names are 'Patient 0001', phone numbers are 0700-000-xxx.
    python examples/make_sample_export.py --rows 600 --out examples/hospital_export_sample.csv
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import generate_dataset as gd  # noqa: E402

ICD = {"breast_cancer": "C50.9", "fibroadenoma": "D24", "obstructive_jaundice_ca_head_pancreas": "C25.0",
       "choledocholithiasis": "K80.5", "acute_cholecystitis": "K81.0", "biliary_atresia": "Q44.2",
       "portal_hypertension_cirrhosis": "K76.6", "gastric_malignancy": "C16.9", "peptic_ulcer_disease": "K27.9",
       "oesophageal_carcinoma": "C15.9", "colorectal_carcinoma": "C18.9", "acute_appendicitis": "K35.8",
       "intestinal_obstruction": "K56.6", "bladder_cancer": "C67.9", "benign_prostatic_hyperplasia": "N40",
       "prostate_cancer": "C61", "urethral_stricture": "N35.9", "urolithiasis": "N20.0", "toxic_goitre": "E05.0",
       "thyroid_carcinoma": "C73", "heart_failure": "I50.0", "pneumonia": "J18.9", "malaria": "B54",
       "meningitis": "G03.9", "pre_eclampsia": "O14.1", "ectopic_pregnancy": "O00.1",
       "pelvic_inflammatory_disease": "N73.9", "severe_acute_malnutrition": "E43", "acute_gastroenteritis_dehydration": "A09"}
TEXT = {k: k.replace("_", " ") for k in ICD}
TEXT.update({"peptic_ulcer_disease": "PUD", "benign_prostatic_hyperplasia": "BPH", "heart_failure": "CCF",
             "obstructive_jaundice_ca_head_pancreas": "Obstructive jaundice ?Ca head of pancreas",
             "pelvic_inflammatory_disease": "PID", "severe_acute_malnutrition": "Kwashiorkor"})
COMPLAINT = {"fever": "homa", "abdominal_pain": "abdominal pain", "jaundice": "yellowish eyes", "vomiting": "vomiting",
             "cough": "cough", "headache": "headache", "diarrhoea": "kuharisha", "dysphagia": "difficulty swallowing",
             "haematuria": "blood in urine", "breast_lump": "breast lump", "neck_swelling": "neck swelling",
             "weight_loss": "weight loss"}


def make(rows: int, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    syn = gd.generate(n_per_class=max(4, rows // len(gd.CONDITIONS)), seed=seed + 100).head(rows)
    n = len(syn)
    n_patients = int(n * 0.8)  # some patients have repeat visits
    pid = rng.integers(0, n_patients, n)
    visit = pd.Timestamp("2026-06-01") + pd.to_timedelta(rng.integers(0, 150, n), unit="D")
    dob = visit - pd.to_timedelta((syn["age_years"] * 365.25).astype(int), unit="D")
    out = pd.DataFrame({
        "Patient Name": [f"Patient {i:04d}" for i in pid],
        "MRN": [f"MNH-{100000 + i}" for i in pid],
        "Phone": [f"0700-000-{i % 1000:03d}" for i in pid],
        "Date of Birth": dob.dt.strftime("%d/%m/%Y"),
        "Visit Date": visit.strftime("%d/%m/%Y"),
        "Gender": syn["sex"].map({"F": "Female", "M": "Male"}),
        "Temp": [f"{t * 9 / 5 + 32:.1f}F" if rng.random() < 0.1 else ("" if np.isnan(t) else f"{t}") for t in syn["temperature_c"]],
        "Pulse": syn["pulse_rate"], "RR": syn["respiratory_rate"],
        "BP": [("" if np.isnan(a) or np.isnan(b) else f"{int(a)}/{int(b)}") for a, b in zip(syn["sbp"], syn["dbp"])],
        "SpO2": syn["o2_sat"], "BMI": syn["bmi"], "MUAC": syn["muac_cm"],
        "Duration (days)": (syn["symptom_duration_weeks"] * 7).round(),
        "Chief complaints": [", ".join(v for k, v in COMPLAINT.items() if r[k] == 1) for _, r in syn.iterrows()],
    })
    yn = lambda s: s.map({1.0: "Yes", 0.0: "No"}).fillna("")  # noqa: E731
    for col, feat in [("Pale stools", "pale_stools"), ("Itching", "itchy_skin"), ("Pallor", "pallor"),
                      ("Oedema", "oedema"), ("Mass palpable", "palpable_mass"), ("Murphy sign", "murphys_sign"),
                      ("Alcohol", "alcohol_history"), ("Smoker", "smoking"), ("Pregnant", "pregnant"),
                      ("Wasting", "wasting"), ("Neck stiffness", "neck_stiffness"), ("Enlarged prostate", "enlarged_prostate_dre")]:
        out[col] = yn(syn[feat])
    out["Pregnant"] = out["Pregnant"].replace({"Yes": "Ndiyo", "No": "Hapana"})
    use_icd = rng.random(n) < 0.6
    out["ICD10"] = np.where(use_icd, syn["diagnosis"].map(ICD), "")
    out["Final Diagnosis"] = np.where(use_icd, "", syn["diagnosis"].map(TEXT))
    out.loc[rng.random(n) < 0.03, "Final Diagnosis"] = "Unspecified illness"  # unmappable on purpose
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=600)
    ap.add_argument("--out", default="examples/hospital_export_sample.csv")
    a = ap.parse_args()
    make(a.rows).to_csv(a.out, index=False)
    print("wrote", a.out)
