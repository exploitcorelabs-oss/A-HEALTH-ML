#!/usr/bin/env python3
"""
Import real hospital records for retraining: read -> map -> anonymise -> validate.

    python import_records.py hospital_export.xlsx --config import_config.json \
        --out data/real_cases.csv --report reports/import_report.json

Input: a CSV, Excel (.xlsx) or JSON-lines export with one row per encounter.
A JSON config (see `import_config.example.json`) tells the tool which hospital
column means which model feature, how diagnoses are coded (ICD-10 or text), and
which columns are identifiers.

What it does
  1. Anonymise FIRST: identifier columns (name, phone, address, MRN, ...) are
     dropped; the patient key becomes a salted SHA-256 pseudonym (`patient_key`)
     so repeat visits stay linked without being re-identifiable; dates are used
     only to compute age, then discarded; ages over 89 are capped at 90; free
     text is used only for keyword extraction and never written out.
  2. Map columns and normalise values: yes/no/ndiyo/hapana/+/-, F/M/Female/Ke/Me,
     Fahrenheit -> Celsius, "120/80" blood pressure, age in months, etc.
  3. Map diagnoses to the model's condition codes (ICD-10 prefix table or a
     text synonym table). Unmapped diagnoses are excluded and listed in the report.
  4. Validate ranges (same bounds as the API), drop impossible values, and
     write an import report: rows in/out, reasons for exclusion, class counts,
     missingness, and which identifier columns were removed.

The output has exactly the training schema, so:  python train_model.py --data data/real_cases.csv
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from generate_dataset import (BINARY_FEATURES, CATEGORICAL_FEATURES, CONDITIONS, JAUNDICE_PATTERNS,
                              NUMERIC_FEATURES, PAIN_SITES, TARGET)

# ------------------------------------------------------------------ diagnosis maps
# ICD-10 prefix -> condition. Longest matching prefix wins (so K80.5 beats K80).
ICD10_MAP = {
    "C50": "breast_cancer", "D24": "fibroadenoma",
    "C25": "obstructive_jaundice_ca_head_pancreas", "C24.1": "obstructive_jaundice_ca_head_pancreas",
    "K80.3": "choledocholithiasis", "K80.4": "choledocholithiasis", "K80.5": "choledocholithiasis",
    "K83.0": "choledocholithiasis",
    "K80.0": "acute_cholecystitis", "K80.1": "acute_cholecystitis", "K81": "acute_cholecystitis",
    "Q44.2": "biliary_atresia",
    "K76.6": "portal_hypertension_cirrhosis", "K74": "portal_hypertension_cirrhosis",
    "K70.3": "portal_hypertension_cirrhosis", "B65": "portal_hypertension_cirrhosis",
    "C16": "gastric_malignancy",
    "K25": "peptic_ulcer_disease", "K26": "peptic_ulcer_disease", "K27": "peptic_ulcer_disease",
    "K28": "peptic_ulcer_disease",
    "C15": "oesophageal_carcinoma",
    "C18": "colorectal_carcinoma", "C19": "colorectal_carcinoma", "C20": "colorectal_carcinoma",
    "C21": "colorectal_carcinoma",
    "K35": "acute_appendicitis", "K36": "acute_appendicitis", "K37": "acute_appendicitis",
    "K56": "intestinal_obstruction",
    "C67": "bladder_cancer", "N40": "benign_prostatic_hyperplasia", "C61": "prostate_cancer",
    "N35": "urethral_stricture", "N20": "urolithiasis", "N21": "urolithiasis", "N23": "urolithiasis",
    "E05": "toxic_goitre", "C73": "thyroid_carcinoma",
    "I50": "heart_failure",
    "J12": "pneumonia", "J13": "pneumonia", "J14": "pneumonia", "J15": "pneumonia", "J16": "pneumonia",
    "J18": "pneumonia",
    "B50": "malaria", "B51": "malaria", "B52": "malaria", "B53": "malaria", "B54": "malaria",
    "G00": "meningitis", "G01": "meningitis", "G02": "meningitis", "G03": "meningitis", "A39.0": "meningitis",
    "O14": "pre_eclampsia", "O11": "pre_eclampsia", "O15": "pre_eclampsia",
    "O00": "ectopic_pregnancy",
    "N70": "pelvic_inflammatory_disease", "N71": "pelvic_inflammatory_disease",
    "N73": "pelvic_inflammatory_disease", "N74": "pelvic_inflammatory_disease",
    "E40": "severe_acute_malnutrition", "E41": "severe_acute_malnutrition",
    "E42": "severe_acute_malnutrition", "E43": "severe_acute_malnutrition",
    "A09": "acute_gastroenteritis_dehydration", "A08": "acute_gastroenteritis_dehydration",
}

# lower-case text / abbreviation -> condition (extend in the config's "text_diagnosis_map")
TEXT_DX_MAP = {
    "breast cancer": "breast_cancer", "ca breast": "breast_cancer", "carcinoma of the breast": "breast_cancer",
    "fibroadenoma": "fibroadenoma",
    "ca head of pancreas": "obstructive_jaundice_ca_head_pancreas", "pancreatic cancer": "obstructive_jaundice_ca_head_pancreas",
    "obstructive jaundice": "obstructive_jaundice_ca_head_pancreas",
    "choledocholithiasis": "choledocholithiasis", "cbd stone": "choledocholithiasis",
    "acute cholecystitis": "acute_cholecystitis", "cholecystitis": "acute_cholecystitis",
    "biliary atresia": "biliary_atresia",
    "portal hypertension": "portal_hypertension_cirrhosis", "liver cirrhosis": "portal_hypertension_cirrhosis",
    "cirrhosis": "portal_hypertension_cirrhosis",
    "gastric cancer": "gastric_malignancy", "ca stomach": "gastric_malignancy", "gastric tumor": "gastric_malignancy",
    "gastric tumour": "gastric_malignancy",
    "peptic ulcer disease": "peptic_ulcer_disease", "pud": "peptic_ulcer_disease", "peptic ulcer": "peptic_ulcer_disease",
    "oesophageal cancer": "oesophageal_carcinoma", "esophageal cancer": "oesophageal_carcinoma",
    "ca oesophagus": "oesophageal_carcinoma", "ca esophagus": "oesophageal_carcinoma",
    "colorectal cancer": "colorectal_carcinoma", "colon cancer": "colorectal_carcinoma",
    "rectal cancer": "colorectal_carcinoma", "ca rectum": "colorectal_carcinoma", "anal cancer": "colorectal_carcinoma",
    "appendicitis": "acute_appendicitis", "acute appendicitis": "acute_appendicitis",
    "intestinal obstruction": "intestinal_obstruction", "bowel obstruction": "intestinal_obstruction",
    "bladder cancer": "bladder_cancer", "bladder tumor": "bladder_cancer", "bladder tumour": "bladder_cancer",
    "bph": "benign_prostatic_hyperplasia", "benign prostatic hyperplasia": "benign_prostatic_hyperplasia",
    "prostate cancer": "prostate_cancer", "ca prostate": "prostate_cancer",
    "urethral stricture": "urethral_stricture", "urethra stricture": "urethral_stricture",
    "urolithiasis": "urolithiasis", "kidney stone": "urolithiasis", "renal stone": "urolithiasis",
    "ureteric stone": "urolithiasis",
    "toxic goitre": "toxic_goitre", "toxic goiter": "toxic_goitre", "graves disease": "toxic_goitre",
    "thyrotoxicosis": "toxic_goitre", "hyperthyroidism": "toxic_goitre",
    "thyroid cancer": "thyroid_carcinoma", "ca thyroid": "thyroid_carcinoma",
    "heart failure": "heart_failure", "ccf": "heart_failure", "chf": "heart_failure",
    "congestive cardiac failure": "heart_failure",
    "pneumonia": "pneumonia", "bronchopneumonia": "pneumonia", "severe pneumonia": "pneumonia",
    "malaria": "malaria", "severe malaria": "malaria", "uncomplicated malaria": "malaria",
    "meningitis": "meningitis", "bacterial meningitis": "meningitis",
    "pre-eclampsia": "pre_eclampsia", "preeclampsia": "pre_eclampsia", "severe pre-eclampsia": "pre_eclampsia",
    "ectopic pregnancy": "ectopic_pregnancy", "ruptured ectopic pregnancy": "ectopic_pregnancy",
    "pid": "pelvic_inflammatory_disease", "pelvic inflammatory disease": "pelvic_inflammatory_disease",
    "sam": "severe_acute_malnutrition", "severe acute malnutrition": "severe_acute_malnutrition",
    "kwashiorkor": "severe_acute_malnutrition", "marasmus": "severe_acute_malnutrition",
    "gastroenteritis": "acute_gastroenteritis_dehydration", "acute gastroenteritis": "acute_gastroenteritis_dehydration",
    "age with dehydration": "acute_gastroenteritis_dehydration", "diarrhoea with dehydration": "acute_gastroenteritis_dehydration",
}

# Keyword extraction from free-text complaints (English + common Swahili). Text is never written out.
SYMPTOM_KEYWORDS = {
    "fever": ["fever", "febrile", "homa"], "weight_loss": ["weight loss", "losing weight", "kupungua uzito"],
    "abdominal_pain": ["abdominal pain", "tumbo kuuma", "maumivu ya tumbo", "epigastric pain", "rlq pain", "ruq pain"],
    "jaundice": ["jaundice", "yellow eyes", "yellowish", "macho ya njano", "manjano"],
    "vomiting": ["vomiting", "kutapika"], "nausea": ["nausea", "kichefuchefu"],
    "cough": ["cough", "kikohozi"], "dyspnoea": ["difficulty in breathing", "shortness of breath", "sob", "dyspnoea",
                                                  "dyspnea", "kupumua kwa shida"],
    "headache": ["headache", "kichwa kuuma", "maumivu ya kichwa"], "diarrhoea": ["diarrhoea", "diarrhea", "kuharisha"],
    "dysphagia": ["difficulty swallowing", "dysphagia", "kumeza kwa shida"],
    "haematuria": ["blood in urine", "haematuria", "hematuria", "mkojo wa damu"],
    "breast_lump": ["breast lump", "breast mass", "breast swelling", "uvimbe wa titi"],
    "neck_swelling": ["neck swelling", "goitre", "goiter", "uvimbe shingoni"],
    "convulsions": ["convulsion", "seizure", "degedege", "fits"], "pale_stools": ["pale stool", "clay colored", "clay coloured"],
    "itchy_skin": ["itching", "pruritus", "itchy", "kuwashwa"], "palpitations": ["palpitation"],
    "vaginal_bleeding": ["vaginal bleeding", "pv bleeding", "kutokwa damu ukeni"],
    "vaginal_discharge": ["vaginal discharge", "pv discharge"], "chest_pain": ["chest pain"],
    "haematemesis": ["vomiting blood", "haematemesis", "hematemesis"], "melaena": ["melaena", "melena", "black stool"],
    "haematochezia": ["blood in stool", "bloody stool", "haematochezia", "hematochezia", "pr bleeding"],
    "constipation": ["constipation", "kufunga choo"], "abdominal_distension": ["abdominal distension", "abdominal swelling",
                                                                              "distended abdomen"],
    "weak_stream": ["poor stream", "weak stream"], "urinary_retention": ["urine retention", "urinary retention"],
    "neck_stiffness": ["neck stiffness", "stiff neck"], "oedema": ["leg swelling", "oedema", "edema"],
}

TRUE_WORDS = {"1", "1.0", "y", "yes", "true", "t", "present", "positive", "pos", "+", "ndiyo", "ndio", "x", "reactive"}
FALSE_WORDS = {"0", "0.0", "n", "no", "false", "f", "absent", "negative", "neg", "-", "hapana", "nil", "none", "non-reactive"}
SEX_MAP = {"f": "F", "female": "F", "ke": "F", "mke": "F", "mwanamke": "F", "w": "F",
           "m": "M", "male": "M", "me": "M", "mme": "M", "mwanaume": "M"}
RANGES = {"age_years": (0, 110), "temperature_c": (33, 43), "pulse_rate": (30, 220), "respiratory_rate": (5, 90),
          "sbp": (50, 250), "dbp": (25, 150), "bmi": (8, 60), "o2_sat": (50, 100),
          "symptom_duration_weeks": (0, 520), "muac_cm": (6, 35), "dysphagia_grade": (0, 6)}
DEFAULT_IDENTIFIER_HINTS = ["name", "jina", "phone", "simu", "tel", "address", "anwani", "email", "mrn", "hospital_no",
                            "file_no", "reg_no", "national_id", "nida", "insurance", "nhif", "next_of_kin", "village",
                            "street", "dob", "date_of_birth", "birth"]


# ------------------------------------------------------------------ helpers
def read_any(path: Path, sheet: str | None = None) -> pd.DataFrame:
    suf = path.suffix.lower()
    if suf in (".xlsx", ".xlsm", ".xls"):
        return pd.read_excel(path, sheet_name=sheet or 0, dtype=str)
    if suf in (".jsonl", ".ndjson"):
        return pd.read_json(path, lines=True, dtype=False).astype(str)
    if suf == ".json":
        return pd.DataFrame(json.loads(path.read_text())).astype(str)
    return pd.read_csv(path, dtype=str, keep_default_na=False, encoding_errors="replace")


def _blank(v) -> bool:
    return v is None or (isinstance(v, float) and np.isnan(v)) or str(v).strip().lower() in ("", "nan", "none", "na", "n/a", "null", "-", "?")


def to_bool(v):
    if _blank(v):
        return np.nan
    s = str(v).strip().lower()
    if s in TRUE_WORDS:
        return 1.0
    if s in FALSE_WORDS:
        return 0.0
    return np.nan


def to_float(v):
    if _blank(v):
        return np.nan
    m = re.search(r"-?\d+(?:[.,]\d+)?", str(v))
    return float(m.group().replace(",", ".")) if m else np.nan


def pseudonym(value: str, salt: str) -> str:
    return hashlib.sha256((salt + "|" + str(value).strip().lower()).encode()).hexdigest()[:16]


def map_icd10(code: str) -> str | None:
    c = re.sub(r"[^A-Z0-9.]", "", str(code).upper())
    if not c:
        return None
    if len(c) > 3 and "." not in c:
        c = c[:3] + "." + c[3:]
    best = None
    for prefix, cond in ICD10_MAP.items():
        if c.startswith(prefix) and (best is None or len(prefix) > len(best[0])):
            best = (prefix, cond)
    return best[1] if best else None


def map_text_dx(text: str, extra: dict) -> str | None:
    t = re.sub(r"\s+", " ", str(text).strip().lower())
    table = {**TEXT_DX_MAP, **{k.lower(): v for k, v in extra.items()}}
    if t in table:
        return table[t]
    code = re.sub(r"[\s\-]+", "_", t)
    if code in CONDITIONS:  # the model's own condition names, e.g. "pre eclampsia", "gastric malignancy"
        return code
    hits = [(len(k), v) for k, v in table.items() if re.search(rf"\b{re.escape(k)}\b", t)]
    return max(hits)[1] if hits else None


def extract_keywords(text: str) -> set[str]:
    t = " " + str(text).lower() + " "
    found = set()
    for flag, words in SYMPTOM_KEYWORDS.items():
        for w in words:
            pos = t.find(w)
            if pos >= 0 and not re.search(r"\b(no|denies|without|hakuna|bila)\s+(\w+\s){0,2}$", t[max(0, pos - 30):pos]):
                found.add(flag)
                break
    return found


# ------------------------------------------------------------------ core
def import_records(raw: pd.DataFrame, cfg: dict, salt: str) -> tuple[pd.DataFrame, dict]:
    report: dict = {"rows_in": int(len(raw)), "excluded": Counter(), "unmapped_diagnoses": Counter(),
                    "identifier_columns_removed": [], "columns_ignored": []}
    cols = {k: v for k, v in cfg.get("columns", {}).items() if k in raw.columns}
    missing_cfg = [k for k in cfg.get("columns", {}) if k not in raw.columns]
    if missing_cfg:
        report["config_columns_not_in_file"] = missing_cfg

    # ---- 1. anonymise: identify and remove PHI columns before anything else
    id_cols = set(cfg.get("identifier_columns", []))
    for c in raw.columns:
        if any(h in c.lower().replace(" ", "_") for h in DEFAULT_IDENTIFIER_HINTS) and c not in cols:
            id_cols.add(c)
    key_col = cfg.get("patient_key_column")
    keys = raw[key_col].map(lambda v: pseudonym(v, salt)) if key_col in raw.columns else None
    dob = raw[cfg["date_of_birth_column"]] if cfg.get("date_of_birth_column") in raw.columns else None
    visit = raw[cfg["visit_date_column"]] if cfg.get("visit_date_column") in raw.columns else None
    report["identifier_columns_removed"] = sorted(c for c in id_cols | {key_col, cfg.get("date_of_birth_column"),
                                                                        cfg.get("visit_date_column")} if c in raw.columns)

    out = pd.DataFrame(index=raw.index)
    units = cfg.get("units", {})
    value_maps = cfg.get("value_maps", {})

    # ---- 2. map + normalise
    for src, dst in cols.items():
        if src in id_cols:
            continue
        s = raw[src]
        if dst in value_maps:
            vm = {str(k).lower(): v for k, v in value_maps[dst].items()}
            s = s.map(lambda v, vm=vm: vm.get(str(v).strip().lower(), v))
        if dst == "bp":  # "120/80"
            parts = s.astype(str).str.extract(r"(\d{2,3})\s*/\s*(\d{2,3})")
            out["sbp"], out["dbp"] = pd.to_numeric(parts[0]), pd.to_numeric(parts[1])
        elif dst in NUMERIC_FEATURES:
            out[dst] = s.map(to_float)
        elif dst == "sex":
            out[dst] = s.map(lambda v: SEX_MAP.get(str(v).strip().lower(), np.nan))
        elif dst in ("pain_site", "jaundice_pattern"):
            allowed = PAIN_SITES if dst == "pain_site" else JAUNDICE_PATTERNS
            out[dst] = s.map(lambda v, a=allowed: str(v).strip().lower().replace(" ", "_") if str(v).strip().lower().replace(" ", "_") in a else np.nan)
        elif dst in BINARY_FEATURES:
            out[dst] = s.map(to_bool)
        elif dst in ("diagnosis_code", "diagnosis_text", "complaints_text"):
            out[dst] = s
        else:
            report["columns_ignored"].append(src)

    if units.get("temperature") == "F" and "temperature_c" in out:
        out["temperature_c"] = (out["temperature_c"] - 32) * 5 / 9
    elif "temperature_c" in out:  # auto-detect stray Fahrenheit values
        f = out["temperature_c"] > 50
        out.loc[f, "temperature_c"] = (out.loc[f, "temperature_c"] - 32) * 5 / 9
    if units.get("age") == "months" and "age_years" in out:
        out["age_years"] = out["age_years"] / 12
    if units.get("symptom_duration") == "days" and "symptom_duration_weeks" in out:
        out["symptom_duration_weeks"] = out["symptom_duration_weeks"] / 7
    if dob is not None and ("age_years" not in out or out["age_years"].isna().any()):
        ref = pd.to_datetime(visit, errors="coerce", dayfirst=True) if visit is not None else pd.Timestamp.now()
        age = (ref - pd.to_datetime(dob, errors="coerce", dayfirst=True)).dt.days / 365.25
        out["age_years"] = out["age_years"].fillna(age) if "age_years" in out else age

    # free-text complaints -> flags (only switches flags ON; text itself is discarded)
    if "complaints_text" in out:
        kw = out.pop("complaints_text").map(extract_keywords)
        for flag in SYMPTOM_KEYWORDS:
            hit = kw.map(lambda s, f=flag: f in s)
            out[flag] = np.where(hit, 1.0, out[flag] if flag in out else np.nan)

    # ---- 3. diagnosis -> condition code
    dx = pd.Series(np.nan, index=out.index, dtype=object)
    if "diagnosis_code" in out:
        dx = out.pop("diagnosis_code").map(lambda v: np.nan if _blank(v) else map_icd10(v) or np.nan)
    if "diagnosis_text" in out:
        txt = out.pop("diagnosis_text")
        from_text = txt.map(lambda v: np.nan if _blank(v) else map_text_dx(v, cfg.get("text_diagnosis_map", {})) or np.nan)
        dx = dx.fillna(from_text)
        for v in txt[dx.isna()]:
            if not _blank(v):
                report["unmapped_diagnoses"][str(v).strip()[:60]] += 1
    out[TARGET] = dx

    # ---- 4. schema completion + validation
    for c in NUMERIC_FEATURES:
        if c not in out:
            out[c] = np.nan
        lo, hi = RANGES[c]
        bad = out[c].notna() & ~out[c].between(lo, hi)
        report["excluded"][f"value_out_of_range:{c}"] += int(bad.sum())
        out.loc[bad, c] = np.nan
    out.loc[out["sbp"].notna() & out["dbp"].notna() & (out["dbp"] >= out["sbp"]), ["sbp", "dbp"]] = np.nan
    out["age_years"] = out["age_years"].clip(upper=90)  # >89 is identifying (HIPAA safe harbor)
    for c in CATEGORICAL_FEATURES:
        if c not in out:
            out[c] = np.nan
    default_flag = cfg.get("missing_flag_means", "absent")
    for c in BINARY_FEATURES:
        if c not in out:
            out[c] = np.nan
        if default_flag == "absent":  # a finding not documented in the clerking is treated as not present
            out[c] = out[c].fillna(0.0)
    if "muac_cm" in out:
        out.loc[(out["age_years"] >= 15), "muac_cm"] = np.nan
    men = out["sex"] == "M"
    for c in ("pregnant", "amenorrhoea", "vaginal_bleeding", "vaginal_discharge", "dyspareunia", "hormonal_contraception"):
        out.loc[men, c] = 0.0

    keep = out[TARGET].notna()
    report["excluded"]["diagnosis_missing_or_unmapped"] += int((~keep).sum())
    no_age = out["age_years"].isna()
    report["excluded"]["age_missing"] += int((keep & no_age).sum())
    keep &= ~no_age
    final = out.loc[keep, NUMERIC_FEATURES + CATEGORICAL_FEATURES + BINARY_FEATURES + [TARGET]].copy()
    final["temperature_c"] = final["temperature_c"].round(1)
    final["age_years"] = final["age_years"].round(2)
    final["symptom_duration_weeks"] = final["symptom_duration_weeks"].round(2)
    if keys is not None:
        final.insert(0, "patient_key", keys[keep].values)

    min_n = int(cfg.get("min_cases_per_condition", 10))
    counts = final[TARGET].value_counts()
    rare = counts[counts < min_n].index.tolist()
    if rare:
        report["excluded"]["condition_below_min_cases"] += int(final[TARGET].isin(rare).sum())
        report["conditions_dropped_too_few_cases"] = {k: int(counts[k]) for k in rare}
        final = final[~final[TARGET].isin(rare)]
    final = final.reset_index(drop=True)

    report.update({
        "rows_out": int(len(final)),
        "unique_patients": int(final["patient_key"].nunique()) if "patient_key" in final else None,
        "class_counts": final[TARGET].value_counts().to_dict(),
        "conditions_with_no_cases": sorted(set(CONDITIONS) - set(final[TARGET])),
        "missingness": {k: round(v, 3) for k, v in final[NUMERIC_FEATURES + CATEGORICAL_FEATURES].isna().mean().items() if v > 0},
        "excluded": {k: v for k, v in report["excluded"].items() if v},
        "unmapped_diagnoses": dict(report["unmapped_diagnoses"].most_common(30)),
    })
    return final, report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("export", help="hospital export: .csv, .xlsx, .json or .jsonl")
    ap.add_argument("--config", required=True, help="column mapping JSON (see import_config.example.json)")
    ap.add_argument("--out", default="data/real_cases.csv")
    ap.add_argument("--report", default="reports/import_report.json")
    ap.add_argument("--sheet", help="Excel sheet name")
    ap.add_argument("--salt", help="pseudonymisation secret (default: env AHEALTH_PSEUDONYM_SALT)")
    args = ap.parse_args()

    salt = args.salt or os.getenv("AHEALTH_PSEUDONYM_SALT")
    if not salt or len(salt) < 16:
        sys.exit("Set AHEALTH_PSEUDONYM_SALT (16+ random characters, kept secret and reused for every import "
                 "so the same patient always gets the same key).")
    cfg = json.loads(Path(args.config).read_text())
    raw = read_any(Path(args.export), args.sheet)
    data, report = import_records(raw, cfg, salt)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(args.out, index=False)
    report["source_file"] = Path(args.export).name
    Path(args.report).write_text(json.dumps(report, indent=2, default=int))

    print(f"Imported {report['rows_out']:,} of {report['rows_in']:,} rows -> {args.out}")
    print(f"Identifier columns removed: {', '.join(report['identifier_columns_removed']) or 'none found'}")
    print(f"Excluded: {report['excluded']}")
    if report["unmapped_diagnoses"]:
        print("Unmapped diagnoses (add them to text_diagnosis_map in the config):")
        for k, v in list(report["unmapped_diagnoses"].items())[:10]:
            print(f"   {v:>4}  {k}")
    print(f"Conditions present: {len(report['class_counts'])}/{len(CONDITIONS)}  (report: {args.report})")


if __name__ == "__main__":
    main()
