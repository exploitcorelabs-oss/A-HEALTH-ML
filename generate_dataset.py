#!/usr/bin/env python3
"""
Stage 1: Synthetic clinical dataset generator.

Builds `data/clinical_cases.csv`: one row per synthetic patient encounter, with a
structured history / ROS / vitals / examination / risk-factor feature vector and a
`diagnosis` target label (plus `specialty` and `clinical_pathway` helper columns).

Grounding
---------
* Feature schema: the history templates in the Internal Medicine, Obs & Gyn and
  Paediatric clerkship guides (Review of Systems, JACCOLYN general exam, vitals,
  anthropometry/MUAC, dehydration status, Obs/Gyn history) and the Clinical Guide
  in Surgery (risk-factor questions asked in each case).
* Surgical conditions and their symptom clusters: the case presentations and
  discussions in the Clinical Guide in Surgery (breast cancer, obstructive
  jaundice / Ca head of pancreas, choledocholithiasis (Charcot's triad), acute
  cholecystitis, biliary atresia, gastric malignancy, peptic ulcer disease,
  carcinoma oesophagus, colonic tumours, portal hypertension, appendicitis
  (Alvarado/MANTRELS), intestinal obstruction, bladder cancer, BPH (IPSS/FUNWISE),
  urethral stricture, prostate cancer, urolithiasis, toxic goitre, thyroid cancer).
* Medical / Obs-Gyn / Paediatric conditions: the clerkship guides are history
  templates rather than case books, so these classes use the presentations their
  ROS sections are written to screen for (CVS: orthopnoea/PND/oedema; meningeal
  signs; dehydration criteria; MUAC/kwashiorkor/marasmus; PID/ectopic/pregnancy
  bleeding) combined with standard textbook symptom clusters. Each condition's
  `source` field says which.

THIS IS SYNTHETIC DATA. It encodes textbook prevalence assumptions, not real
patient statistics, and any model trained on it is for prototyping only.

Usage:
    python generate_dataset.py                    # ~4,000 rows, seed 42
    python generate_dataset.py --n-per-class 60 --seed 7 --out data/small.csv
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------------------
# Feature schema
# --------------------------------------------------------------------------------------
NUMERIC_FEATURES = [
    "age_years", "temperature_c", "pulse_rate", "respiratory_rate", "sbp", "dbp",
    "bmi", "o2_sat", "symptom_duration_weeks", "muac_cm", "dysphagia_grade",
]
CATEGORICAL_FEATURES = ["sex", "pain_site", "jaundice_pattern"]

SYMPTOM_FLAGS = [
    # General / CNS
    "fever", "weight_loss", "fatigue", "anorexia", "headache", "neck_stiffness",
    "convulsions", "altered_consciousness", "visual_disturbance",
    # GIT
    "abdominal_pain", "migratory_pain", "nausea", "vomiting", "jaundice", "pale_stools",
    "dark_urine", "itchy_skin", "early_satiety", "abdominal_distension", "dysphagia",
    "regurgitation", "heartburn", "haematemesis", "melaena", "haematochezia",
    "diarrhoea", "constipation", "pain_after_fatty_meal",
    # CVS / RS
    "dyspnoea", "orthopnoea", "palpitations", "cough", "chest_pain",
    # GUS
    "haematuria", "dysuria", "frequency_nocturia", "weak_stream", "straining",
    "incomplete_emptying", "urinary_retention", "flank_pain",
    # Breast / neck / endocrine
    "breast_lump", "nipple_retraction", "breast_skin_changes", "neck_swelling",
    "hoarseness", "heat_intolerance", "bone_or_back_pain",
    # Obs / Gyn
    "pregnant", "amenorrhoea", "vaginal_bleeding", "vaginal_discharge", "dyspareunia",
]
EXAM_FLAGS = [
    "palpable_mass", "murphys_sign", "pallor", "oedema", "wasting", "hepatomegaly",
    "splenomegaly", "ascites", "guarding", "rebound_tenderness", "rlq_tenderness",
    "lymphadenopathy", "exophthalmos", "crackles", "sunken_eyes", "reduced_skin_turgor",
    "distended_abdominal_veins", "enlarged_prostate_dre",
]
RISK_FLAGS = [
    "alcohol_history", "smoking", "smoked_food_diet", "schistosomiasis_exposure",
    "multiple_sexual_partners", "hiv_positive", "family_history_cancer",
    "hormonal_contraception", "diabetes", "hypertension_history",
    "previous_catheterisation", "nulliparous",
]
BINARY_FEATURES = SYMPTOM_FLAGS + EXAM_FLAGS + RISK_FLAGS
ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES + BINARY_FEATURES
TARGET = "diagnosis"

PAIN_SITES = ["none", "epigastric", "ruq", "rlq", "lower_abdomen", "generalised",
              "flank", "suprapubic", "chest", "breast", "neck", "head", "back", "pelvic"]
JAUNDICE_PATTERNS = ["none", "progressive", "intermittent"]

COMORBIDITY_RATE = 0.25  # share of cases carrying findings from an unrelated second condition

# Background (population) prevalence of each flag when a condition does not set it.
BACKGROUND = {f: 0.03 for f in SYMPTOM_FLAGS + EXAM_FLAGS}
BACKGROUND.update({
    "fatigue": 0.10, "anorexia": 0.06, "headache": 0.06, "cough": 0.06, "nausea": 0.05,
    "heartburn": 0.06, "constipation": 0.05, "frequency_nocturia": 0.06, "pallor": 0.08,
    "neck_stiffness": 0.005, "convulsions": 0.01, "altered_consciousness": 0.01,
    "murphys_sign": 0.01, "exophthalmos": 0.005, "enlarged_prostate_dre": 0.0,
    "breast_lump": 0.01, "nipple_retraction": 0.005, "pregnant": 0.0, "migratory_pain": 0.01,
    "pain_after_fatty_meal": 0.02, "haematemesis": 0.01, "melaena": 0.01,
    "distended_abdominal_veins": 0.01, "ascites": 0.01,
})
BACKGROUND.update({
    "alcohol_history": 0.25, "smoking": 0.12, "smoked_food_diet": 0.20,
    "schistosomiasis_exposure": 0.10, "multiple_sexual_partners": 0.12,
    "hiv_positive": 0.06, "family_history_cancer": 0.07, "hormonal_contraception": 0.15,
    "diabetes": 0.07, "hypertension_history": 0.12, "previous_catheterisation": 0.02,
    "nulliparous": 0.25,
})

# --------------------------------------------------------------------------------------
# Condition catalogue
#   age:   (low, high) uniform-ish range in years, or ("normal", mean, sd, low, high)
#   female: probability the patient is female
#   flags: per-condition probability for each flag (others use BACKGROUND)
#   vitals: overrides of (mean, sd) for temperature/pulse/rr/sbp/dbp/o2/bmi
#   pain:   distribution over PAIN_SITES; jaundice: distribution over JAUNDICE_PATTERNS
#   dur:    symptom duration in weeks (low, high), log-uniform
# --------------------------------------------------------------------------------------
SG = "Clinical Guide in Surgery"
CONDITIONS: dict[str, dict] = {
    # ---------------------------------------------------------------- Surgery: breast
    "breast_cancer": dict(
        specialty="surgery", pathway="Breast clinic: FNAC/core biopsy, mammography/US, staging CXR; MRM or BCS + oncology",
        source=f"{SG}: breast cancer case (39F, 11-month hard fixed lump, nipple retraction, ulceration) + ABCDEFG/ALONE risk factors",
        age=("normal", 50, 11, 28, 85), female=0.99, dur=(8, 60),
        pain={"none": 0.6, "breast": 0.4},
        flags=dict(breast_lump=0.97, palpable_mass=0.95, nipple_retraction=0.45, breast_skin_changes=0.45,
                   weight_loss=0.45, pallor=0.30, lymphadenopathy=0.40, bone_or_back_pain=0.15,
                   cough=0.08, family_history_cancer=0.20, hormonal_contraception=0.30, nulliparous=0.35,
                   alcohol_history=0.30, fatigue=0.25),
        vitals=dict(bmi=(27, 5)),
    ),
    "fibroadenoma": dict(
        specialty="surgery", pathway="Breast clinic: triple assessment (exam, US, FNAC); reassure or excise",
        source=f"{SG}: breast cancer discussion - fibroadenoma as differential (benign, usually <30 yrs, mobile)",
        age=("normal", 24, 6, 14, 40), female=1.0, dur=(2, 40),
        pain={"none": 0.85, "breast": 0.15},
        flags=dict(breast_lump=0.98, palpable_mass=0.95, nipple_retraction=0.01, breast_skin_changes=0.02,
                   weight_loss=0.02, lymphadenopathy=0.03, family_history_cancer=0.08, nulliparous=0.6),
        vitals=dict(bmi=(23, 4)),
    ),
    # ---------------------------------------------------------------- Surgery: hepatobiliary
    "obstructive_jaundice_ca_head_pancreas": dict(
        specialty="surgery", pathway="Hepatobiliary: bilirubin (direct/total), ALP, PT/INR, abdominal US, MRCP/ERCP, CT staging",
        source=f"{SG}: obstructive jaundice case (60F, progressive jaundice, itch, clay stools, epigastric mass, alcohol) + Ca head of pancreas discussion",
        age=("normal", 62, 10, 38, 90), female=0.45, dur=(4, 24),
        pain={"epigastric": 0.45, "ruq": 0.2, "back": 0.1, "none": 0.25},
        jaundice={"progressive": 0.95, "intermittent": 0.03, "none": 0.02},
        flags=dict(jaundice=0.97, abdominal_pain=0.70, pale_stools=0.85, dark_urine=0.80, itchy_skin=0.80,
                   weight_loss=0.85, anorexia=0.70, early_satiety=0.40, abdominal_distension=0.30,
                   palpable_mass=0.45, wasting=0.70, pallor=0.40, fever=0.08, alcohol_history=0.50,
                   smoking=0.35, diabetes=0.20, smoked_food_diet=0.35, family_history_cancer=0.12,
                   distended_abdominal_veins=0.15, hepatomegaly=0.25),
        vitals=dict(bmi=(20, 3.5)),
    ),
    "choledocholithiasis": dict(
        specialty="surgery", pathway="Hepatobiliary: LFTs, US (dilated CBD), ERCP stone extraction, then cholecystectomy",
        source=f"{SG}: obstructive jaundice discussion - Charcot's triad (intermittent jaundice, RUQ colic, fever); 4F risk factors",
        age=("normal", 50, 13, 22, 85), female=0.70, dur=(0.3, 8),
        pain={"ruq": 0.75, "epigastric": 0.25},
        jaundice={"intermittent": 0.80, "progressive": 0.15, "none": 0.05},
        flags=dict(jaundice=0.92, abdominal_pain=0.97, fever=0.65, pale_stools=0.55, dark_urine=0.70,
                   itchy_skin=0.40, nausea=0.6, vomiting=0.5, murphys_sign=0.25, pain_after_fatty_meal=0.45,
                   hormonal_contraception=0.30, diabetes=0.15, weight_loss=0.10, altered_consciousness=0.06),
        vitals=dict(temperature_c=(38.0, 0.7), pulse_rate=(98, 14), bmi=(29, 5)),
    ),
    "acute_cholecystitis": dict(
        specialty="surgery", pathway="Acute surgical: analgesia, IV fluids, antibiotics, NPO; US; cholecystectomy",
        source=f"{SG}: acute cholecystitis case (38F, epigastric/RUQ pain to back & right shoulder, fatty meals, fever, bilious vomiting, Murphy's +)",
        age=("normal", 44, 12, 18, 80), female=0.72, dur=(0.1, 3),
        pain={"ruq": 0.6, "epigastric": 0.4},
        flags=dict(abdominal_pain=0.99, fever=0.75, nausea=0.85, vomiting=0.70, anorexia=0.65,
                   murphys_sign=0.85, guarding=0.55, pain_after_fatty_meal=0.75, jaundice=0.08,
                   heartburn=0.15, hormonal_contraception=0.25, diabetes=0.12, hiv_positive=0.10),
        vitals=dict(temperature_c=(38.2, 0.6), pulse_rate=(100, 14), bmi=(28, 5)),
    ),
    "biliary_atresia": dict(
        specialty="paediatric_surgery", pathway="Paediatric surgery: split bilirubin, US, HIDA scan; Kasai portoenterostomy before 8 weeks ideally",
        source=f"{SG}: biliary atresia case (4-month infant, jaundice from 3 weeks, pale stools, yellow urine, hepatomegaly)",
        age=(0.03, 0.4), female=0.55, dur=(2, 14),
        pain={"none": 1.0},
        jaundice={"progressive": 0.95, "intermittent": 0.05},
        flags=dict(jaundice=0.99, pale_stools=0.92, dark_urine=0.85, hepatomegaly=0.75, splenomegaly=0.25,
                   itchy_skin=0.25, fever=0.25, abdominal_distension=0.30, convulsions=0.03,
                   alcohol_history=0.0, smoking=0.0, smoked_food_diet=0.0, multiple_sexual_partners=0.0,
                   hormonal_contraception=0.0, diabetes=0.0, hypertension_history=0.0, nulliparous=0.0,
                   hiv_positive=0.01, family_history_cancer=0.02, schistosomiasis_exposure=0.0),
    ),
    "portal_hypertension_cirrhosis": dict(
        specialty="internal_medicine", pathway="Hepatology: LFTs, INR, US Doppler, OGD for varices; beta-blocker, diuretics, banding",
        source=f"{SG}: colonic tumour case (distension, splenomegaly, shifting dullness, distended veins) + portal hypertension discussion (schistosomiasis, alcohol)",
        age=("normal", 50, 12, 20, 85), female=0.45, dur=(4, 52),
        pain={"none": 0.6, "generalised": 0.25, "ruq": 0.15},
        jaundice={"none": 0.6, "progressive": 0.4},
        flags=dict(abdominal_distension=0.92, ascites=0.85, splenomegaly=0.80, distended_abdominal_veins=0.65,
                   haematemesis=0.30, melaena=0.30, jaundice=0.40, oedema=0.50, pallor=0.55, wasting=0.40,
                   fatigue=0.6, weight_loss=0.30, alcohol_history=0.55, schistosomiasis_exposure=0.45,
                   hepatomegaly=0.25, haematochezia=0.10, abdominal_pain=0.30),
    ),
    # ---------------------------------------------------------------- Surgery: upper GI
    "gastric_malignancy": dict(
        specialty="surgery", pathway="Upper GI: OGD + biopsy, CT staging, FBP; gastrectomy / chemotherapy",
        source=f"{SG}: gastric malignancy case (51M, progressive abdominal swelling, early satiety, weight loss, smoked meat, alcohol) + risk factors",
        age=("normal", 58, 11, 30, 88), female=0.33, dur=(4, 30),
        pain={"epigastric": 0.6, "none": 0.4},
        flags=dict(early_satiety=0.80, weight_loss=0.90, anorexia=0.80, abdominal_distension=0.50,
                   palpable_mass=0.55, wasting=0.70, pallor=0.55, fatigue=0.6, vomiting=0.35, nausea=0.3,
                   haematemesis=0.15, melaena=0.20, abdominal_pain=0.55, heartburn=0.25,
                   smoked_food_diet=0.65, alcohol_history=0.50, smoking=0.40, family_history_cancer=0.15,
                   lymphadenopathy=0.15, ascites=0.12),
        vitals=dict(bmi=(20, 3)),
    ),
    "peptic_ulcer_disease": dict(
        specialty="internal_medicine", pathway="OPD: H. pylori stool antigen/OGD; triple therapy (omeprazole, amoxicillin, metronidazole x 14 days)",
        source=f"{SG}: PUD section (hunger pain vs post-prandial pain, NSAIDs, smoking, H. pylori, bleeding/perforation; triple therapy)",
        age=("normal", 40, 14, 15, 85), female=0.45, dur=(1, 52),
        pain={"epigastric": 0.95, "ruq": 0.05},
        flags=dict(abdominal_pain=0.97, heartburn=0.65, nausea=0.45, vomiting=0.30, haematemesis=0.12,
                   melaena=0.15, anorexia=0.25, early_satiety=0.10, weight_loss=0.12, smoking=0.35,
                   alcohol_history=0.45, pallor=0.15, guarding=0.05),
    ),
    "oesophageal_carcinoma": dict(
        specialty="surgery", pathway="Upper GI: barium swallow, oesophagoscopy + biopsy, CT; stenting / oesophagectomy / chemoradiation",
        source=f"{SG}: Ca oesophagus case (44M, painless progressive dysphagia grade 5, regurgitation, weight loss, alcohol + smoking 18 yrs)",
        age=("normal", 56, 11, 30, 88), female=0.30, dur=(4, 30),
        pain={"none": 0.8, "chest": 0.2},
        flags=dict(dysphagia=0.99, regurgitation=0.75, weight_loss=0.95, wasting=0.85, pallor=0.45, anorexia=0.4,
                   hoarseness=0.15, cough=0.20, chest_pain=0.15, alcohol_history=0.70, smoking=0.65,
                   smoked_food_diet=0.50, heartburn=0.20, fatigue=0.4),
        vitals=dict(bmi=(18.5, 2.5)),
    ),
    # ---------------------------------------------------------------- Surgery: lower GI / acute abdomen
    "colorectal_carcinoma": dict(
        specialty="surgery", pathway="Lower GI: DRE, colonoscopy + biopsy, CT, CEA; resection / colostomy + chemo",
        source=f"{SG}: colonic tumour + anorectal malignancy cases (haematochezia, mucoid diarrhoea, altered bowel habit, anaemia, weight loss, red meat)",
        age=("normal", 57, 12, 25, 90), female=0.5, dur=(4, 52),
        pain={"lower_abdomen": 0.4, "generalised": 0.2, "none": 0.4},
        flags=dict(haematochezia=0.85, diarrhoea=0.50, constipation=0.40, weight_loss=0.80, pallor=0.75,
                   fatigue=0.65, abdominal_distension=0.35, palpable_mass=0.40, wasting=0.6, abdominal_pain=0.45,
                   family_history_cancer=0.18, hiv_positive=0.12, anorexia=0.4),
        vitals=dict(pulse_rate=(92, 14)),
    ),
    "acute_appendicitis": dict(
        specialty="surgery", pathway="Acute surgical: Alvarado score, FBP (leucocytosis), US; appendicectomy",
        source=f"{SG}: appendicitis section (Alvarado/MANTRELS: migratory pain, anorexia, nausea, RLQ tenderness, rebound, fever)",
        age=("normal", 22, 10, 5, 70), female=0.48, dur=(0.05, 0.5),
        pain={"rlq": 0.85, "generalised": 0.1, "epigastric": 0.05},
        flags=dict(abdominal_pain=1.0, migratory_pain=0.65, anorexia=0.80, nausea=0.80, vomiting=0.60,
                   rlq_tenderness=0.92, rebound_tenderness=0.65, guarding=0.55, fever=0.65, diarrhoea=0.08,
                   constipation=0.15),
        vitals=dict(temperature_c=(37.9, 0.6), pulse_rate=(100, 15)),
    ),
    "intestinal_obstruction": dict(
        specialty="surgery", pathway="Acute surgical: drip & suck, erect AXR (air-fluid levels), electrolytes; laparotomy if strangulated",
        source=f"{SG}: intestinal obstruction section (absolute constipation, vomiting, distension, dehydration; hernia/volvulus/malignancy)",
        age=("normal", 45, 22, 1, 90), female=0.42, dur=(0.05, 1),
        pain={"generalised": 0.75, "lower_abdomen": 0.15, "epigastric": 0.10},
        flags=dict(abdominal_pain=0.97, abdominal_distension=0.92, constipation=0.90, vomiting=0.88, nausea=0.8,
                   sunken_eyes=0.35, reduced_skin_turgor=0.40, guarding=0.30, rebound_tenderness=0.20,
                   fever=0.25, palpable_mass=0.15, anorexia=0.6),
        vitals=dict(pulse_rate=(108, 15), sbp=(112, 18)),
    ),
    # ---------------------------------------------------------------- Surgery: urology
    "bladder_cancer": dict(
        specialty="surgery", pathway="Urology: urinalysis/cytology, US, cystoscopy + biopsy (EUA), TURBT",
        source=f"{SG}: bladder cancer case (70M, painless total haematuria with tissue shreds, LUTS, schistosomiasis, stagnant water farming)",
        age=("normal", 62, 12, 30, 92), female=0.25, dur=(4, 52),
        pain={"none": 0.5, "suprapubic": 0.4, "lower_abdomen": 0.1},
        flags=dict(haematuria=0.97, frequency_nocturia=0.55, dysuria=0.45, weak_stream=0.30, straining=0.3,
                   incomplete_emptying=0.30, weight_loss=0.55, wasting=0.5, pallor=0.55, abdominal_pain=0.35,
                   schistosomiasis_exposure=0.70, smoking=0.40, urinary_retention=0.12,
                   enlarged_prostate_dre=0.15),
    ),
    "benign_prostatic_hyperplasia": dict(
        specialty="surgery", pathway="Urology: IPSS (FUNWISE), DRE, PSA, US PVR; alpha-blocker/5-ARI or TURP",
        source=f"{SG}: BPH section (age >50, obstructive + irritative LUTS, IPSS, indications for surgery)",
        age=("normal", 67, 9, 48, 95), female=0.0, dur=(8, 150),
        pain={"none": 0.75, "suprapubic": 0.25},
        flags=dict(frequency_nocturia=0.92, weak_stream=0.90, straining=0.75, incomplete_emptying=0.80,
                   urinary_retention=0.25, haematuria=0.10, dysuria=0.15, enlarged_prostate_dre=0.92,
                   diabetes=0.15, hypertension_history=0.30),
    ),
    "prostate_cancer": dict(
        specialty="surgery", pathway="Urology: PSA, DRE, TRUS biopsy, bone scan; hormonal therapy (goserelin/bicalutamide) or orchidectomy",
        source=f"{SG}: prostate cancer section (same LUTS as BPH + back pain from metastasis, age, family history, race, fatty diet)",
        age=("normal", 70, 8, 50, 95), female=0.0, dur=(8, 100),
        pain={"none": 0.4, "back": 0.45, "suprapubic": 0.15},
        flags=dict(frequency_nocturia=0.80, weak_stream=0.75, straining=0.55, incomplete_emptying=0.65,
                   urinary_retention=0.20, haematuria=0.20, enlarged_prostate_dre=0.95,
                   bone_or_back_pain=0.55, weight_loss=0.55, pallor=0.40, wasting=0.40,
                   family_history_cancer=0.25, fatigue=0.4),
    ),
    "urethral_stricture": dict(
        specialty="surgery", pathway="Urology: RUG/MCUG, uroflowmetry; dilatation / urethrotomy / urethroplasty; SPC if retention",
        source=f"{SG}: urethral stricture case (24M, LUTS after traumatic catheter removal; ask STI/urethral discharge, trauma)",
        age=("normal", 35, 13, 15, 80), female=0.02, dur=(2, 52),
        pain={"none": 0.7, "suprapubic": 0.3},
        flags=dict(weak_stream=0.92, straining=0.85, incomplete_emptying=0.75, frequency_nocturia=0.65,
                   urinary_retention=0.35, dysuria=0.30, haematuria=0.08, previous_catheterisation=0.60,
                   multiple_sexual_partners=0.35, enlarged_prostate_dre=0.02),
    ),
    "urolithiasis": dict(
        specialty="surgery", pathway="Urology: urinalysis, KUB X-ray / CT KUB; analgesia, hydration, alpha-blocker, ESWL/ureteroscopy",
        source=f"{SG}: urolithiasis section (on-and-off flank/ureteric colic; stasis, dehydration, immobilisation, catheterisation)",
        age=("normal", 42, 14, 15, 85), female=0.35, dur=(0.05, 4),
        pain={"flank": 0.85, "lower_abdomen": 0.10, "back": 0.05},
        flags=dict(flank_pain=0.95, abdominal_pain=0.60, haematuria=0.65, nausea=0.55, vomiting=0.40,
                   dysuria=0.30, frequency_nocturia=0.30, fever=0.12, previous_catheterisation=0.08),
        vitals=dict(pulse_rate=(94, 14)),
    ),
    # ---------------------------------------------------------------- Surgery: thyroid
    "toxic_goitre": dict(
        specialty="surgery", pathway="Endocrine: TFTs (high T3/T4, low TSH), thyroid US; carbimazole + propranolol, RAI or thyroidectomy",
        source=f"{SG}: toxic goitre section (palpitations, heat intolerance, weight loss with good appetite, diarrhoea, eye signs)",
        age=("normal", 38, 12, 14, 80), female=0.80, dur=(4, 52),
        pain={"none": 0.9, "neck": 0.1},
        flags=dict(neck_swelling=0.92, palpitations=0.85, heat_intolerance=0.80, weight_loss=0.75,
                   exophthalmos=0.45, diarrhoea=0.35, fatigue=0.5, amenorrhoea=0.15, dyspnoea=0.15,
                   anorexia=0.02, frequency_nocturia=0.20),
        vitals=dict(pulse_rate=(112, 14), temperature_c=(37.3, 0.4), sbp=(132, 14)),
    ),
    "thyroid_carcinoma": dict(
        specialty="surgery", pathway="Endocrine surgery: neck US, FNAC, TFTs, thyroglobulin/calcitonin, laryngoscopy; thyroidectomy + RAI",
        source=f"{SG}: thyroid case (47M, painless progressive neck swelling, dyspnoea, hoarseness, dysphagia, weight loss, euthyroid)",
        age=("normal", 48, 14, 18, 85), female=0.65, dur=(8, 60),
        pain={"none": 0.9, "neck": 0.1},
        flags=dict(neck_swelling=0.98, hoarseness=0.50, dysphagia=0.40, dyspnoea=0.40, weight_loss=0.55,
                   lymphadenopathy=0.45, wasting=0.40, palpable_mass=0.30, fatigue=0.4,
                   family_history_cancer=0.15, palpitations=0.05, heat_intolerance=0.03),
        vitals=dict(dysphagia_grade=(2, 1)),
    ),
    # ---------------------------------------------------------------- Internal medicine
    "heart_failure": dict(
        specialty="internal_medicine", pathway="Medical ward: ECG, echo, CXR, RFTs; diuretics, ACE-inhibitor, beta-blocker, salt/fluid restriction",
        source="Internal Medicine clerkship: CVS ROS (palpitations, dyspnoea, orthopnoea, PND, LL oedema) + CVS exam (JVP, crackles, hepatomegaly)",
        age=("normal", 58, 15, 18, 95), female=0.5, dur=(1, 30),
        pain={"none": 0.8, "chest": 0.2},
        flags=dict(dyspnoea=0.95, orthopnoea=0.80, oedema=0.85, palpitations=0.45, fatigue=0.75, cough=0.40,
                   crackles=0.70, hepatomegaly=0.45, ascites=0.15, hypertension_history=0.60, diabetes=0.25,
                   abdominal_distension=0.15, chest_pain=0.15),
        vitals=dict(pulse_rate=(104, 16), respiratory_rate=(26, 5), o2_sat=(91, 4), sbp=(138, 25)),
    ),
    "pneumonia": dict(
        specialty="internal_medicine", pathway="Medical/paeds ward: CXR, FBP, SpO2; antibiotics (amoxicillin / ceftriaxone), oxygen if SpO2 <90%",
        source="Medicine & Paediatric clerkships: RS ROS (cough, rapid breathing, chest pain) + RS exam (recessions, crackles, bronchial breathing); left lower lobe pneumonia as acute-abdomen mimic (Surgery guide)",
        age=("mix", [((0.2, 5), 0.35), (("normal", 45, 20, 5, 95), 0.65)]), female=0.48, dur=(0.1, 2),
        pain={"none": 0.55, "chest": 0.4, "epigastric": 0.05},
        flags=dict(cough=0.95, fever=0.90, dyspnoea=0.80, chest_pain=0.40, crackles=0.80, fatigue=0.5,
                   anorexia=0.4, vomiting=0.15, hiv_positive=0.12, smoking=0.20),
        vitals=dict(temperature_c=(38.6, 0.6), respiratory_rate=("age_rr_high", None), o2_sat=(91, 4),
                    pulse_rate=("age_pulse_high", None)),
    ),
    "malaria": dict(
        specialty="internal_medicine", pathway="OPD/ward: mRDT or blood slide, FBP; artemether-lumefantrine (uncomplicated) or IV artesunate (severe)",
        source="Medicine/ObsGyn/Paeds clerkships (ITN use, fever, SP prophylaxis in pregnancy) + Surgery guide (malaria as pre-hepatic haemolytic jaundice)",
        age=("mix", [((0.5, 5), 0.35), (("normal", 28, 15, 5, 80), 0.65)]), female=0.5, dur=(0.05, 1),
        pain={"none": 0.6, "head": 0.3, "generalised": 0.1},
        jaundice={"none": 0.85, "progressive": 0.15},
        flags=dict(fever=0.98, headache=0.70, vomiting=0.45, nausea=0.4, fatigue=0.6, anorexia=0.55,
                   pallor=0.45, jaundice=0.15, dark_urine=0.15, splenomegaly=0.35, convulsions=0.06,
                   altered_consciousness=0.06, diarrhoea=0.12),
        vitals=dict(temperature_c=(38.9, 0.7), pulse_rate=("age_pulse_high", None)),
    ),
    "meningitis": dict(
        specialty="internal_medicine", pathway="Emergency: LP (CSF analysis), blood culture; IV ceftriaxone immediately, dexamethasone",
        source="Medicine & Paediatric clerkships: CNS ROS (fever, headache, LOC, seizures) + meningeal signs (neck stiffness, Kernig's, Brudzinski's)",
        age=("mix", [((0.1, 5), 0.35), (("normal", 30, 15, 5, 85), 0.65)]), female=0.48, dur=(0.05, 1),
        pain={"head": 0.75, "none": 0.2, "back": 0.05},
        flags=dict(fever=0.95, headache=0.85, neck_stiffness=0.80, vomiting=0.60, altered_consciousness=0.55,
                   convulsions=0.35, visual_disturbance=0.25, hiv_positive=0.20, fatigue=0.4),
        vitals=dict(temperature_c=(39.0, 0.6), pulse_rate=("age_pulse_high", None)),
    ),
    # ---------------------------------------------------------------- Obs & Gyn
    "pre_eclampsia": dict(
        specialty="obstetrics", pathway="Labour ward: BP, urine protein, LFTs, platelets, FHR; antihypertensives (nifedipine/methyldopa), MgSO4, plan delivery",
        source="Obs & Gyn clerkship: index pregnancy (BP, urine protein at ANC), CNS ROS (headache, visual problems, seizures), oedema/facial puffiness, FHR",
        age=("normal", 27, 6, 15, 45), female=1.0, dur=(0.1, 4), pregnant=True,
        pain={"none": 0.55, "head": 0.30, "epigastric": 0.15},
        flags=dict(pregnant=1.0, headache=0.70, visual_disturbance=0.45, oedema=0.80, abdominal_pain=0.20,
                   convulsions=0.10, nausea=0.25, vomiting=0.2, nulliparous=0.55, hypertension_history=0.15,
                   amenorrhoea=1.0, hormonal_contraception=0.0),
        vitals=dict(sbp=(158, 14), dbp=(104, 9), bmi=(28, 5)),
    ),
    "ectopic_pregnancy": dict(
        specialty="gynaecology", pathway="Emergency gyn: urine/serum beta-hCG, TVUS; resuscitate, laparotomy/salpingectomy if ruptured",
        source="Obs & Gyn clerkship: past obstetric hx (ectopic pregnancy), LNMP/amenorrhoea, abnormal bleeding, PID risk; acute lower abdominal pain",
        age=("normal", 27, 6, 15, 45), female=1.0, dur=(0.05, 1),
        pain={"lower_abdomen": 0.55, "pelvic": 0.35, "generalised": 0.10},
        flags=dict(amenorrhoea=0.90, abdominal_pain=0.97, vaginal_bleeding=0.70, pallor=0.50, guarding=0.40,
                   rebound_tenderness=0.30, nausea=0.3, vomiting=0.2, multiple_sexual_partners=0.35,
                   pregnant=0.85, hormonal_contraception=0.10, fatigue=0.3, altered_consciousness=0.08),
        vitals=dict(pulse_rate=(108, 16), sbp=(100, 16), dbp=(62, 10)),
    ),
    "pelvic_inflammatory_disease": dict(
        specialty="gynaecology", pathway="Gyn OPD: speculum/bimanual exam, HVS, urinalysis, pregnancy test; ceftriaxone + doxycycline + metronidazole",
        source="Obs & Gyn clerkship: gyn hx (vaginal discharge - colour/smell/itch, dyspareunia due to PID), sexual hx (multiple partners), fever",
        age=("normal", 26, 7, 15, 50), female=1.0, dur=(0.1, 4),
        pain={"lower_abdomen": 0.6, "pelvic": 0.4},
        flags=dict(abdominal_pain=0.95, vaginal_discharge=0.80, dyspareunia=0.65, fever=0.60, dysuria=0.25,
                   vaginal_bleeding=0.20, nausea=0.2, multiple_sexual_partners=0.60, hiv_positive=0.12,
                   rebound_tenderness=0.10, pregnant=0.0),
        vitals=dict(temperature_c=(38.0, 0.6)),
    ),
    # ---------------------------------------------------------------- Paediatrics
    "severe_acute_malnutrition": dict(
        specialty="paediatrics", pathway="Paeds ward: MUAC/WFH z-score, RBG, FBP; F-75 then F-100/RUTF, antibiotics, vitamin A, folic acid",
        source="Paediatric clerkship: anthropometry (MUAC <11.5 cm at 6-59 mo), kwashiorkor (moon face, generalised oedema) vs marasmus ('old man' face, wasting), dietary hx",
        age=(0.5, 5), female=0.5, dur=(2, 20),
        pain={"none": 1.0},
        flags=dict(wasting=0.85, oedema=0.40, diarrhoea=0.45, anorexia=0.55, fever=0.30, pallor=0.50,
                   cough=0.20, vomiting=0.2, hepatomegaly=0.20, sunken_eyes=0.25, reduced_skin_turgor=0.30,
                   hiv_positive=0.10, fatigue=0.5),
        vitals=dict(muac_cm=(10.6, 0.8)),
    ),
    "acute_gastroenteritis_dehydration": dict(
        specialty="paediatrics", pathway="Paeds: assess dehydration (WHO plan A/B/C); ORS + zinc, IV Ringer's lactate if severe",
        source="Paediatric clerkship: dehydration status (consciousness, sunken eyes, drinking eagerly/unable, skin pinch >2 s), GIT ROS (diarrhoea, vomiting)",
        age=("mix", [((0.3, 5), 0.8), (("normal", 25, 15, 5, 80), 0.2)]), female=0.5, dur=(0.05, 1),
        pain={"none": 0.5, "generalised": 0.4, "lower_abdomen": 0.1},
        flags=dict(diarrhoea=0.98, vomiting=0.75, sunken_eyes=0.70, reduced_skin_turgor=0.65, fever=0.40,
                   abdominal_pain=0.40, anorexia=0.4, altered_consciousness=0.10, fatigue=0.4),
        vitals=dict(pulse_rate=("age_pulse_high", None), temperature_c=(37.7, 0.6)),
    ),
}

# --------------------------------------------------------------------------------------
# Sampling helpers
# --------------------------------------------------------------------------------------

def _sample_age(spec, rng) -> float:
    if spec[0] == "normal":
        _, mu, sd, lo, hi = spec
        return float(np.clip(rng.normal(mu, sd), lo, hi))
    if spec[0] == "mix":
        comps, weights = zip(*spec[1])
        comp = comps[rng.choice(len(comps), p=np.array(weights) / sum(weights))]
        return _sample_age(comp, rng)
    lo, hi = spec
    return float(rng.uniform(lo, hi))


def _normal_vitals(age: float) -> dict:
    """Age-appropriate (mean, sd) of resting vitals."""
    if age < 1:
        return dict(pulse_rate=(130, 12), respiratory_rate=(38, 6), sbp=(80, 8), dbp=(48, 6), bmi=(16, 1.5))
    if age < 5:
        return dict(pulse_rate=(112, 12), respiratory_rate=(28, 5), sbp=(92, 8), dbp=(56, 6), bmi=(15.5, 1.3))
    if age < 12:
        return dict(pulse_rate=(95, 11), respiratory_rate=(22, 4), sbp=(102, 9), dbp=(62, 7), bmi=(16.5, 2))
    if age < 18:
        return dict(pulse_rate=(82, 10), respiratory_rate=(18, 3), sbp=(112, 10), dbp=(70, 8), bmi=(20, 3))
    return dict(pulse_rate=(78, 10), respiratory_rate=(16, 2.5), sbp=(122 + 0.3 * (age - 40), 13),
                dbp=(78, 9), bmi=(24.5, 4.5))


def _sample_vitals(cond: dict, age: float, rng) -> dict:
    base = _normal_vitals(age)
    base.update(temperature_c=(36.7, 0.35), o2_sat=(97.5, 1.2))
    for k, v in cond.get("vitals", {}).items():
        if k in ("muac_cm", "dysphagia_grade"):
            continue
        if v[0] == "age_pulse_high":
            mu, sd = base["pulse_rate"]; base[k] = (mu * 1.25, sd * 1.3)
        elif v[0] == "age_rr_high":
            mu, sd = base["respiratory_rate"]; base[k] = (mu * 1.5, sd * 1.5)
        elif k in ("sbp", "dbp", "bmi") and age < 12:
            base[k] = (base[k][0] * v[0] / (122 if k == "sbp" else 78 if k == "dbp" else 24.5), base[k][1])
        else:
            base[k] = v
    out = {k: rng.normal(base[k][0], base[k][1] * 1.2) for k in
           ("temperature_c", "pulse_rate", "respiratory_rate", "sbp", "dbp", "o2_sat", "bmi")}
    out["temperature_c"] = round(float(np.clip(out["temperature_c"], 35.0, 41.5)), 1)
    out["pulse_rate"] = int(np.clip(out["pulse_rate"], 40, 200))
    out["respiratory_rate"] = int(np.clip(out["respiratory_rate"], 8, 80))
    out["sbp"] = int(np.clip(out["sbp"], 60, 230))
    out["dbp"] = int(np.clip(min(out["dbp"], out["sbp"] - 15), 30, 140))
    out["o2_sat"] = int(np.clip(out["o2_sat"], 70, 100))
    out["bmi"] = round(float(np.clip(out["bmi"], 10, 50)), 1)
    return out


def _choice(dist: dict, rng) -> str:
    keys = list(dist)
    p = np.array([dist[k] for k in keys], dtype=float)
    return keys[rng.choice(len(keys), p=p / p.sum())]


SEX_SPECIFIC = {
    "F": {"enlarged_prostate_dre": 0.0},
    "M": {"pregnant": 0.0, "amenorrhoea": 0.0, "vaginal_bleeding": 0.0, "vaginal_discharge": 0.0,
          "dyspareunia": 0.0, "hormonal_contraception": 0.0, "nipple_retraction": 0.0, "nulliparous": 0.0},
}
CHILD_ZERO = ["alcohol_history", "smoking", "multiple_sexual_partners", "hormonal_contraception",
              "pregnant", "amenorrhoea", "vaginal_bleeding", "vaginal_discharge", "dyspareunia",
              "nulliparous", "previous_catheterisation", "hypertension_history", "diabetes",
              "smoked_food_diet", "schistosomiasis_exposure", "enlarged_prostate_dre"]


def make_case(name: str, cond: dict, rng) -> dict:
    age = _sample_age(cond["age"], rng)
    sex = "F" if rng.random() < cond["female"] else "M"
    row = {"age_years": round(age, 2), "sex": sex}
    row.update(_sample_vitals(cond, age, rng))

    lo, hi = cond["dur"]
    row["symptom_duration_weeks"] = round(float(np.exp(rng.uniform(np.log(lo), np.log(hi)))), 2)

    # MUAC is only measured for children 6 months - 14 years (Paediatric clerkship)
    if 0.5 <= age < 15:
        if "muac_cm" in cond.get("vitals", {}):
            mu, sd = cond["vitals"]["muac_cm"]
        else:
            mu, sd = (14.0, 1.0) if age < 5 else (16.5, 1.4) if age < 10 else (20.0, 2.0)
        row["muac_cm"] = round(float(np.clip(rng.normal(mu, sd), 8, 30)), 1)
    else:
        row["muac_cm"] = np.nan

    # Real patients rarely present like the textbook: each case gets an "atypicality"
    # level that pulls condition-specific symptom probabilities toward background,
    # and some cases carry an unrelated comorbidity that adds its own findings.
    atypical = rng.beta(2, 4)
    comorbid = None
    if rng.random() < COMORBIDITY_RATE:
        others = [c for c in CONDITIONS if c != name]
        comorbid = CONDITIONS[others[rng.integers(len(others))]]

    flags = {}
    for f in BINARY_FEATURES:
        bg = BACKGROUND[f]
        p = cond["flags"].get(f, bg)
        if f in cond["flags"] and f not in RISK_FLAGS and f != "pregnant":
            p = p * (1 - atypical) + bg * atypical
        if comorbid is not None and f in comorbid["flags"] and f not in ("pregnant",):
            p = 1 - (1 - p) * (1 - 0.4 * comorbid["flags"][f])
        p = SEX_SPECIFIC[sex].get(f, p)
        if age < 13 and f in CHILD_ZERO:
            p = 0.0
        if f == "pregnant" and not (sex == "F" and 14 <= age <= 48):
            p = 0.0
        flags[f] = int(rng.random() < p)
    # nulliparity is a property of adult women only
    if sex == "M" or age < 13:
        flags["nulliparous"] = 0
    if flags["pregnant"]:
        flags["amenorrhoea"] = 1
    row.update(flags)

    # Dysphagia grade 0-6 (Surgery guide grading)
    if flags["dysphagia"]:
        if name == "oesophageal_carcinoma":
            row["dysphagia_grade"] = int(np.clip(round(rng.normal(4, 1.1)), 1, 6))
        else:
            mu, sd = cond.get("vitals", {}).get("dysphagia_grade", (1.5, 0.8))
            row["dysphagia_grade"] = int(np.clip(round(rng.normal(mu, sd)), 1, 6))
    else:
        row["dysphagia_grade"] = 0

    pain_dist = cond.get("pain", {"none": 1.0})
    site = _choice(pain_dist, rng)
    if flags.get("abdominal_pain") and site == "none":
        site = _choice({k: v for k, v in pain_dist.items() if k != "none"} or {"generalised": 1}, rng)
    row["pain_site"] = site

    if flags["jaundice"]:
        jd = cond.get("jaundice", {"progressive": 0.5, "intermittent": 0.5})
        jd = {k: v for k, v in jd.items() if k != "none"} or {"progressive": 1}
        row["jaundice_pattern"] = _choice(jd, rng)
    else:
        row["jaundice_pattern"] = "none"
    return row


def add_missingness(df: pd.DataFrame, rng) -> pd.DataFrame:
    """Simulate incomplete clerking: vitals/exam not always recorded."""
    rates = {"o2_sat": 0.12, "bmi": 0.10, "respiratory_rate": 0.04, "temperature_c": 0.03,
             "sbp": 0.03, "dbp": 0.03, "pulse_rate": 0.02, "symptom_duration_weeks": 0.05,
             "pain_site": 0.02}
    for col, r in rates.items():
        mask = rng.random(len(df)) < r
        df.loc[mask, col] = np.nan
    # dbp missing whenever sbp is
    df.loc[df["sbp"].isna(), "dbp"] = np.nan
    for col in EXAM_FLAGS:  # an exam finding occasionally not documented
        mask = rng.random(len(df)) < 0.01
        df.loc[mask, col] = np.nan
    return df


def generate(n_per_class: int = 140, seed: int = 42, imbalance: bool = True) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for name, cond in CONDITIONS.items():
        n = n_per_class
        if imbalance:  # mild, realistic class imbalance (0.6x - 1.4x)
            n = int(round(n_per_class * rng.uniform(0.6, 1.4)))
        for _ in range(n):
            r = make_case(name, cond, rng)
            r[TARGET] = name
            r["specialty"] = cond["specialty"]
            r["clinical_pathway"] = cond["pathway"]
            rows.append(r)
    df = pd.DataFrame(rows)
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    df = add_missingness(df, rng)
    df.insert(0, "case_id", [f"SYN-{i:05d}" for i in range(1, len(df) + 1)])
    cols = ["case_id"] + ALL_FEATURES + [TARGET, "specialty", "clinical_pathway"]
    return df[cols]


def write_catalogue(path: Path) -> None:
    cat = {name: {k: c[k] for k in ("specialty", "pathway", "source")} for name, c in CONDITIONS.items()}
    schema = {"numeric": NUMERIC_FEATURES, "categorical": CATEGORICAL_FEATURES,
              "binary": BINARY_FEATURES, "target": TARGET,
              "categorical_levels": {"sex": ["F", "M"], "pain_site": PAIN_SITES,
                                     "jaundice_pattern": JAUNDICE_PATTERNS}}
    path.write_text(json.dumps({"schema": schema, "conditions": cat}, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-per-class", type=int, default=140)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="data/clinical_cases.csv")
    ap.add_argument("--no-imbalance", action="store_true")
    args = ap.parse_args()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df = generate(args.n_per_class, args.seed, imbalance=not args.no_imbalance)
    df.to_csv(out, index=False)
    write_catalogue(out.parent / "condition_catalogue.json")

    print(f"Wrote {len(df):,} rows x {len(ALL_FEATURES)} features -> {out}")
    print(f"Classes: {df[TARGET].nunique()}  |  specialties: {df['specialty'].value_counts().to_dict()}")
    print(df[TARGET].value_counts().to_string())


if __name__ == "__main__":
    main()
