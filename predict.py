#!/usr/bin/env python3
"""
Score one patient (JSON payload) with clinical_triage_model.pkl.

    python predict.py examples/patient_jaundice.json
    echo '{"age_years": 60, "sex": "F", "jaundice": 1, "pale_stools": 1}' | python predict.py -
    python predict.py examples/patient_jaundice.json --top-k 5

Any feature left out of the payload is treated as "not recorded": numeric values
are imputed by the pipeline, symptom/exam flags default to 0 (absent).

Returns JSON:
  {"top_predictions": [{"diagnosis", "probability", "specialty", "suggested_pathway"}...],
   "red_flags": [...], "missing_vitals": [...], "model": {...}, "disclaimer": "..."}
"""
from __future__ import annotations

import argparse
import json
import sys
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

DEFAULT_MODEL = Path(__file__).with_name("clinical_triage_model.pkl")


@lru_cache(maxsize=4)
def load_model(path: str | Path = DEFAULT_MODEL) -> dict:
    return joblib.load(path)


def payload_to_frame(payload: dict, bundle: dict) -> tuple[pd.DataFrame, list[str]]:
    feats = bundle["features"]
    known = set(feats["numeric"] + feats["categorical"] + feats["binary"])
    unknown = sorted(k for k in payload if k not in known)
    row = {}
    for f in feats["numeric"]:
        v = payload.get(f)
        row[f] = float(v) if v not in (None, "") else np.nan
    for f in feats["categorical"]:
        v = payload.get(f)
        row[f] = str(v) if v not in (None, "") else np.nan
    for f in feats["binary"]:
        v = payload.get(f, 0)
        if isinstance(v, str):
            v = v.strip().lower() in ("1", "yes", "y", "true", "present", "positive")
        row[f] = float(bool(v))
    cols = feats["numeric"] + feats["categorical"] + feats["binary"]
    return pd.DataFrame([row], columns=cols), unknown


def red_flags(p: dict) -> list[str]:
    """Simple vital-sign/symptom danger signs, independent of the model."""
    age = p.get("age_years") or 30
    out = []
    def has(k): return str(p.get(k, 0)).lower() in ("1", "true", "yes")
    if p.get("o2_sat") is not None and p["o2_sat"] < 90:
        out.append(f"SpO2 {p['o2_sat']}% (<90%): hypoxaemia - give oxygen, urgent review")
    if p.get("sbp") is not None and p["sbp"] < 90 and age >= 12:
        out.append(f"SBP {p['sbp']} mmHg (<90): possible shock")
    if p.get("sbp") is not None and p["sbp"] >= 160 or p.get("dbp") is not None and p["dbp"] >= 110:
        out.append("Severe-range blood pressure (>=160/110)")
    if p.get("temperature_c") is not None and p["temperature_c"] >= 39.5:
        out.append(f"High fever {p['temperature_c']} C")
    if p.get("pulse_rate") is not None and age >= 12 and p["pulse_rate"] > 120:
        out.append(f"Tachycardia {p['pulse_rate']} bpm")
    if has("altered_consciousness") or has("convulsions"):
        out.append("Altered consciousness / convulsions")
    if has("neck_stiffness") and has("fever"):
        out.append("Fever with neck stiffness: exclude meningitis urgently")
    if has("haematemesis") or has("melaena"):
        out.append("Upper GI bleeding (haematemesis / melaena)")
    if has("pregnant") and (has("vaginal_bleeding") or has("headache") and (p.get("sbp") or 0) >= 140):
        out.append("Pregnancy danger sign (bleeding or headache with raised BP)")
    if has("urinary_retention"):
        out.append("Acute urinary retention: catheterise")
    if p.get("muac_cm") is not None and p["muac_cm"] < 11.5 and 0.5 <= age < 5:
        out.append(f"MUAC {p['muac_cm']} cm (<11.5): severe acute malnutrition")
    if has("sunken_eyes") and has("reduced_skin_turgor"):
        out.append("Signs of dehydration (sunken eyes + slow skin pinch)")
    return out


def predict(payload: dict, top_k: int = 3, model_path: str | Path = DEFAULT_MODEL) -> dict:
    return predict_with_bundle(load_model(str(model_path)), payload, top_k)


def predict_with_bundle(bundle: dict, payload: dict, top_k: int = 3) -> dict:
    X, unknown = payload_to_frame(payload, bundle)
    proba = bundle["pipeline"].predict_proba(X)[0]
    classes = bundle["pipeline"].classes_
    order = np.argsort(proba)[::-1][:top_k]
    info = bundle.get("condition_info", {})
    preds = [{"diagnosis": str(classes[i]),
              "probability": round(float(proba[i]), 4),
              "specialty": info.get(classes[i], {}).get("specialty"),
              "suggested_pathway": info.get(classes[i], {}).get("pathway")} for i in order]
    vitals = ["temperature_c", "pulse_rate", "respiratory_rate", "sbp", "dbp", "o2_sat"]
    result = {
        "top_predictions": preds,
        "red_flags": red_flags(payload),
        "missing_vitals": [v for v in vitals if payload.get(v) in (None, "")],
        "model": {"name": bundle["model_name"], "version": bundle["model_version"]},
        "disclaimer": bundle.get("disclaimer"),
    }
    if preds and preds[0]["probability"] < 0.5:
        result["note"] = "Low confidence: the presentation fits several conditions - use as differentials only."
    if unknown:
        result["ignored_fields"] = unknown
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("payload", help="JSON file path, or '-' to read stdin")
    ap.add_argument("--top-k", type=int, default=3)
    ap.add_argument("--model", default=str(DEFAULT_MODEL))
    args = ap.parse_args()
    raw = sys.stdin.read() if args.payload == "-" else Path(args.payload).read_text()
    payload = json.loads(raw)
    payload = payload.get("clinical", payload)  # accept a full patient record too
    print(json.dumps(predict(payload, args.top_k, args.model), indent=2))


if __name__ == "__main__":
    main()
