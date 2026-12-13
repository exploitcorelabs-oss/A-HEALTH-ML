# A-HEALTH ML: clinical diagnosis prediction prototype

A standalone Python pipeline that predicts **probable diagnoses and clinical pathways** from a
structured patient history (demographics, vitals, Review of Systems, examination findings and risk
factors), plus a **doctor/patient assistant** that lets a patient ask how to take the medicines their
doctor prescribed, answered only from the doctor's own record.

> **Not a medical device.** The model is trained on *synthetic* data derived from teaching material
> (clerkship guides and a surgical case book). Its metrics describe how well it recovers the rules
> used to generate the data, not real-world diagnostic accuracy. Use it for prototyping and teaching;
> validate on real, ethically approved clinical data before any clinical use.

## Quick start

```bash
pip install -r requirements-dev.txt
python generate_dataset.py          # -> data/clinical_cases.csv (+ data/condition_catalogue.json)
python train_model.py               # -> clinical_triage_model.pkl + reports/
python predict.py examples/patient_jaundice.json
python patient_assistant.py doctor  --record examples/patient_record_pud.json
python patient_assistant.py patient --record examples/patient_record_pud.json --ask "How do I take omeprazole?"
python -m pytest -q tests
```

## Files

| File | Purpose |
|---|---|
| `generate_dataset.py` | Stage 1: feature schema, condition catalogue (with source for each), synthetic case generator |
| `train_model.py` | Stage 2: validation, `ColumnTransformer` + `Pipeline`, model comparison, evaluation, export |
| `predict.py` | Score a JSON payload: top-k diagnoses with probabilities, specialty, suggested pathway, red flags |
| `patient_assistant.py` | Doctor view (model differentials) and patient view (medication Q&A from the doctor's record) |
| `data/clinical_cases.csv` | 4,081 synthetic encounters, 97 features, 29 diagnoses |
| `clinical_triage_model.pkl` | Exported pipeline + metadata (joblib) |
| `reports/` | CV comparison, held-out metrics, classification report, confusion matrix (CSV + PNG) |
| `examples/` | Sample model payload and a sample doctor-authored patient record |
| `service/` | Production web API (FastAPI): auth, roles, validation, records, audit, monitoring |
| `monitoring.py` | Training reference profile and PSI drift report |
| `import_records.py`, `import_config.example.json` | Import + anonymise real hospital exports for retraining |
| `general_qa.py` | Optional OpenAI assistant for general (non-patient-specific) health questions |
| `docs/RETRAINING.md` | Step-by-step guide to retraining on real records |
| `clinical_triage_model.card.json` | Model card: hash, version, data hash, metrics, intended use |
| `Dockerfile`, `docker-compose.yml`, `.github/workflows/ci.yml` | Container and CI |

## Stage 1: feature schema

* **Demographics & vitals (numeric):** `age_years`, `temperature_c`, `pulse_rate`, `respiratory_rate`,
  `sbp`, `dbp`, `bmi`, `o2_sat`, `symptom_duration_weeks`, `muac_cm` (children 6 months to 14 years,
  Paediatric clerkship), `dysphagia_grade` (0 to 6, Surgery guide grading).
* **Categorical:** `sex`, `pain_site` (SOCRATES "site"), `jaundice_pattern` (none / progressive /
  intermittent: the Surgery guide's painless-progressive vs fluctuating jaundice distinction).
* **Symptom / ROS flags (0/1):** fever, weight_loss, abdominal_pain, jaundice, pale_stools, dark_urine,
  itchy_skin, breast_lump, dyspnoea, orthopnoea, vomiting, dysphagia, haematuria, LUTS
  (frequency_nocturia, weak_stream, straining, incomplete_emptying, urinary_retention), neck_swelling,
  headache, neck_stiffness, pregnant, vaginal_bleeding, … (54 total).
* **Examination flags:** palpable_mass, murphys_sign, pallor, oedema, wasting, hepatomegaly,
  splenomegaly, ascites, guarding, rebound/RLQ tenderness, sunken_eyes, reduced_skin_turgor,
  enlarged_prostate_dre, … (18 total).
* **Risk factors:** alcohol_history, smoking, smoked_food_diet, schistosomiasis_exposure,
  multiple_sexual_partners, hiv_positive, family_history_cancer, hormonal_contraception, diabetes,
  hypertension_history, previous_catheterisation, nulliparous.
* **Target:** `diagnosis` (29 classes). Helper columns `specialty` and `clinical_pathway` are not features.

### Where each condition comes from

The Internal Medicine, Obs & Gyn and Paediatric clerkship documents are **history-taking templates**
(they list what to ask and examine, not disease cases), so they define the feature schema and the
screening presentations. The **Clinical Guide in Surgery** contains the worked cases, so surgical
classes follow those cases closely.

| Diagnosis | Specialty | Source |
|---|---|---|
| `breast_cancer` | surgery | Clinical Guide in Surgery: breast cancer case (39F, 11-month hard fixed lump, nipple retraction, ulceration) + ABCDEFG/ALONE risk factors |
| `fibroadenoma` | surgery | Clinical Guide in Surgery: breast cancer discussion - fibroadenoma as differential (benign, usually <30 yrs, mobile) |
| `obstructive_jaundice_ca_head_pancreas` | surgery | Clinical Guide in Surgery: obstructive jaundice case (60F, progressive jaundice, itch, clay stools, epigastric mass, alcohol) + Ca head of pancreas discussion |
| `choledocholithiasis` | surgery | Clinical Guide in Surgery: obstructive jaundice discussion - Charcot's triad (intermittent jaundice, RUQ colic, fever); 4F risk factors |
| `acute_cholecystitis` | surgery | Clinical Guide in Surgery: acute cholecystitis case (38F, epigastric/RUQ pain to back & right shoulder, fatty meals, fever, bilious vomiting, Murphy's +) |
| `biliary_atresia` | paediatric_surgery | Clinical Guide in Surgery: biliary atresia case (4-month infant, jaundice from 3 weeks, pale stools, yellow urine, hepatomegaly) |
| `portal_hypertension_cirrhosis` | internal_medicine | Clinical Guide in Surgery: colonic tumour case (distension, splenomegaly, shifting dullness, distended veins) + portal hypertension discussion (schistosomiasis, alcohol) |
| `gastric_malignancy` | surgery | Clinical Guide in Surgery: gastric malignancy case (51M, progressive abdominal swelling, early satiety, weight loss, smoked meat, alcohol) + risk factors |
| `peptic_ulcer_disease` | internal_medicine | Clinical Guide in Surgery: PUD section (hunger pain vs post-prandial pain, NSAIDs, smoking, H. pylori, bleeding/perforation; triple therapy) |
| `oesophageal_carcinoma` | surgery | Clinical Guide in Surgery: Ca oesophagus case (44M, painless progressive dysphagia grade 5, regurgitation, weight loss, alcohol + smoking 18 yrs) |
| `colorectal_carcinoma` | surgery | Clinical Guide in Surgery: colonic tumour + anorectal malignancy cases (haematochezia, mucoid diarrhoea, altered bowel habit, anaemia, weight loss, red meat) |
| `acute_appendicitis` | surgery | Clinical Guide in Surgery: appendicitis section (Alvarado/MANTRELS: migratory pain, anorexia, nausea, RLQ tenderness, rebound, fever) |
| `intestinal_obstruction` | surgery | Clinical Guide in Surgery: intestinal obstruction section (absolute constipation, vomiting, distension, dehydration; hernia/volvulus/malignancy) |
| `bladder_cancer` | surgery | Clinical Guide in Surgery: bladder cancer case (70M, painless total haematuria with tissue shreds, LUTS, schistosomiasis, stagnant water farming) |
| `benign_prostatic_hyperplasia` | surgery | Clinical Guide in Surgery: BPH section (age >50, obstructive + irritative LUTS, IPSS, indications for surgery) |
| `prostate_cancer` | surgery | Clinical Guide in Surgery: prostate cancer section (same LUTS as BPH + back pain from metastasis, age, family history, race, fatty diet) |
| `urethral_stricture` | surgery | Clinical Guide in Surgery: urethral stricture case (24M, LUTS after traumatic catheter removal; ask STI/urethral discharge, trauma) |
| `urolithiasis` | surgery | Clinical Guide in Surgery: urolithiasis section (on-and-off flank/ureteric colic; stasis, dehydration, immobilisation, catheterisation) |
| `toxic_goitre` | surgery | Clinical Guide in Surgery: toxic goitre section (palpitations, heat intolerance, weight loss with good appetite, diarrhoea, eye signs) |
| `thyroid_carcinoma` | surgery | Clinical Guide in Surgery: thyroid case (47M, painless progressive neck swelling, dyspnoea, hoarseness, dysphagia, weight loss, euthyroid) |
| `heart_failure` | internal_medicine | Internal Medicine clerkship: CVS ROS (palpitations, dyspnoea, orthopnoea, PND, LL oedema) + CVS exam (JVP, crackles, hepatomegaly) |
| `pneumonia` | internal_medicine | Medicine & Paediatric clerkships: RS ROS (cough, rapid breathing, chest pain) + RS exam (recessions, crackles, bronchial breathing); left lower lobe pneumonia as acute-abdomen mimic (Surgery guide) |
| `malaria` | internal_medicine | Medicine/ObsGyn/Paeds clerkships (ITN use, fever, SP prophylaxis in pregnancy) + Surgery guide (malaria as pre-hepatic haemolytic jaundice) |
| `meningitis` | internal_medicine | Medicine & Paediatric clerkships: CNS ROS (fever, headache, LOC, seizures) + meningeal signs (neck stiffness, Kernig's, Brudzinski's) |
| `pre_eclampsia` | obstetrics | Obs & Gyn clerkship: index pregnancy (BP, urine protein at ANC), CNS ROS (headache, visual problems, seizures), oedema/facial puffiness, FHR |
| `ectopic_pregnancy` | gynaecology | Obs & Gyn clerkship: past obstetric hx (ectopic pregnancy), LNMP/amenorrhoea, abnormal bleeding, PID risk; acute lower abdominal pain |
| `pelvic_inflammatory_disease` | gynaecology | Obs & Gyn clerkship: gyn hx (vaginal discharge - colour/smell/itch, dyspareunia due to PID), sexual hx (multiple partners), fever |
| `severe_acute_malnutrition` | paediatrics | Paediatric clerkship: anthropometry (MUAC <11.5 cm at 6-59 mo), kwashiorkor (moon face, generalised oedema) vs marasmus ('old man' face, wasting), dietary hx |
| `acute_gastroenteritis_dehydration` | paediatrics | Paediatric clerkship: dehydration status (consciousness, sunken eyes, drinking eagerly/unable, skin pinch >2 s), GIT ROS (diarrhoea, vomiting) |

### How realism is added

Each case gets an "atypicality" level that pulls its condition's symptoms toward population
background rates; 25% carry findings from an unrelated comorbidity; vitals are age-appropriate (infant,
child and adult norms), sex/age rules are enforced (no pregnancy in men, no alcohol in infants), and
vitals or exam findings are sometimes left unrecorded (2% to 12% missing) to mimic incomplete clerking.

## Stage 2: results (held-out 20% test set, seed 42)

5-fold stratified CV on the training split (model chosen on **macro recall**, since missing a
diagnosis is the costly error):

| Model | Macro recall | Macro precision | Macro F1 | Weighted F1 | Top-3 acc. |
|---|---|---|---|---|---|
| hist_gradient_boosting | 0.882 ± 0.018 | 0.888 | 0.883 | 0.888 | 0.983 |
| random_forest | 0.880 ± 0.010 | 0.886 | 0.880 | 0.886 | 0.986 |
| logistic_regression | 0.879 ± 0.016 | 0.880 | 0.878 | 0.882 | 0.981 |

Best: **hist_gradient_boosting**. On the untouched test set: accuracy 0.874, macro recall
0.867, macro precision 0.877, macro F1 0.870,
weighted F1 0.874, **top-3 accuracy 0.977**.

### Which conditions get confused, and why

| True | Predicted as | Count (share of true class) | Shared features |
|---|---|---|---|
| malaria | meningitis | 7 (37%) | fever, headache |
| prostate_cancer | benign_prostatic_hyperplasia | 7 (27%) | frequency_nocturia, enlarged_prostate_dre, weak_stream |
| benign_prostatic_hyperplasia | prostate_cancer | 6 (20%) | frequency_nocturia, enlarged_prostate_dre, weak_stream |
| choledocholithiasis | acute_cholecystitis | 6 (18%) | abdominal_pain |
| acute_cholecystitis | choledocholithiasis | 6 (18%) | abdominal_pain |
| gastric_malignancy | oesophageal_carcinoma | 4 (13%) | weight_loss, wasting |
| meningitis | malaria | 4 (11%) | fever, headache |
| peptic_ulcer_disease | gastric_malignancy | 3 (17%) | – |

These mirror the differentials the Surgery guide itself discusses:

* **BPH vs prostate cancer:** "same trend obstructive and irritative symptoms"; only back pain
  (metastasis), weight loss and DRE nodularity separate them. PSA and biopsy are needed.
* **Malaria vs meningitis:** fever + headache dominate both. Neck stiffness separates them when it is
  recorded, and an LP / mRDT settles it.
* **Choledocholithiasis vs acute cholecystitis:** both give RUQ pain, fever and vomiting after fatty
  meals; intermittent jaundice and pale stools (Charcot's triad) point to a CBD stone.
* **Gastric vs oesophageal carcinoma / Ca head of pancreas:** shared weight loss, wasting, anorexia
  and smoked-food/alcohol risk; dysphagia grade, early satiety and progressive painless jaundice separate them.
* **Fibroadenoma vs breast cancer:** both are breast lumps; age (<30), mobility and skin/nipple
  changes separate them. The guide's triple assessment is the real answer.

See `reports/confusion_matrix.png` and `reports/classification_report.txt` for every class.

### Are the probabilities trustworthy?

`train_model.py` checks this every run. On a validation split of the training data it compares the raw
model with sigmoid and isotonic calibration (`CalibratedClassifierCV` wrapped around the whole
pipeline) and keeps whichever has the lowest log loss. Force a choice with `--calibration`.

| Method | Log loss | Brier | ECE (top-1) | Mean confidence | Accuracy |
|---|---|---|---|---|---|
| none (raw) | 0.347 | 0.162 | 0.022 | 0.897 | 0.888 |
| sigmoid | 0.401 | 0.176 | 0.087 | 0.806 | 0.893 |
| isotonic | 0.386 | 0.169 | 0.027 | 0.861 | 0.888 |

The raw gradient-boosting probabilities are already well calibrated (when it says ~90% it is right
~89% of the time; test-set ECE 0.027), so **no calibration is applied** on this data. Very high
probabilities (e.g. 0.99) on textbook-typical cases are genuine, not overconfidence. Re-run on real
data: the check will switch calibration on automatically if it helps there.
Results are in `reports/calibration_comparison.csv` and `reports/metrics.json`.

### Leakage safeguards

Imputation, scaling and one-hot encoding live inside the `Pipeline`, so they are fitted only on the
training folds during CV and only on the training split before the test evaluation. The test split is
used once. The exported model is then refitted on all rows with the CV-chosen settings.

## Using the model

```python
from predict import predict
predict({"age_years": 60, "sex": "F", "jaundice": 1, "jaundice_pattern": "progressive",
         "pale_stools": 1, "itchy_skin": 1, "weight_loss": 1, "pain_site": "epigastric"}, top_k=3)
```

Omitted features are treated as "not recorded" (numeric values imputed, flags = absent). The result
also lists `red_flags` (hypoxaemia, shock, severe BP, neck stiffness with fever, GI bleeding,
pregnancy danger signs, MUAC < 11.5 cm, dehydration) which are rule-based and independent of the model.

## Doctor/patient assistant

The doctor writes one JSON record per patient (`examples/patient_record_pud.json`): the `clinical`
block (same fields as the model), a `doctor` block (confirmed diagnosis, follow-up, warning signs,
advice) and `prescriptions` (drug, strength, dose, route, frequency, timing, duration, purpose,
instructions, side effects, missed-dose advice).

* `doctor` view runs the model on the clinical block and shows differentials, red flags and where the
  doctor's confirmed diagnosis ranks.
* `patient` view answers questions such as *"How do I take omeprazole?"*, *"What is flagyl for?"*,
  *"Can I drink beer with metronidazole?"*, *"I forgot my dose"*, *"When is my next visit?"*. It
  tolerates misspellings and brand aliases, **only repeats what the doctor wrote**, refuses to advise on
  medicines that are not prescribed, never shows model guesses to the patient, and sends emergency
  phrases ("vomiting blood", "can't breathe") straight to "go to hospital now" plus the doctor's warning signs.

The example record uses the PUD triple therapy given in the Surgery guide (omeprazole 20 mg bd,
amoxicillin 1 g bd, metronidazole 400 mg bd for 14 days).

## Running the API (production service)

`service/` is a FastAPI web service around the model and the patient assistant.

```bash
pip install -r requirements-dev.txt
export AHEALTH_SECRET_KEY=$(python -c "import secrets; print(secrets.token_urlsafe(48))")
export AHEALTH_ADMIN_USER=admin AHEALTH_ADMIN_PASSWORD='ChooseAStrong1Password'
uvicorn service.main:app --port 8000          # interactive docs at http://localhost:8000/docs
# or, containerised:
docker compose up -d --build
```

| Endpoint | Who | What |
|---|---|---|
| `POST /auth/login` | everyone | username + password -> bearer token (8 h); 5 failures lock the account for 15 min |
| `POST /admin/users`, `/admin/users/{u}/deactivate` | admin | create doctor / patient accounts (a patient account is tied to one `patient_id`) |
| `POST /v1/predict` | doctor | ranked differentials, probabilities, pathways, red flags |
| `PUT /v1/patients/{id}` | doctor | create/update the record: clinical findings, confirmed diagnosis, prescriptions. Versioned; pass `expected_version` to avoid overwriting a colleague's edit |
| `GET /v1/patients/{id}` | doctor, own patient | doctors see everything; patients see only their medicines, instructions and confirmed diagnosis |
| `POST /v1/patients/{id}/differentials` | doctor | runs the model on the stored record |
| `POST /v1/patients/{id}/ask` | own patient, doctor | patient medication Q&A, answered only from the doctor's record; flags emergencies |
| `GET /v1/model` | doctor, admin | model card: version, hash, metrics, intended use |
| `POST /v1/general/ask` | doctor, patient | general health question via OpenAI (if enabled; no patient data sent) |
| `GET /admin/audit` | admin | who did what to which patient, when, from where |
| `GET /admin/monitoring/drift` | admin | PSI drift of live inputs vs training data, confidence and prediction mix |
| `GET /health`, `/ready` | ops | liveness / readiness |

What makes it production-grade:

* **Access control:** three roles, PBKDF2 password hashing, signed expiring tokens, lockout, strong
  password rule. Patients cannot see other patients (404, not 403, so ids are not revealed) or model output.
* **Input validation:** every clinical field is range-checked (e.g. SpO2 50-100, BP diastolic < systolic),
  unknown fields are rejected, and inconsistent records (pregnant male) fail with a clear error.
* **Audit trail:** logins, record reads/writes, predictions and patient questions go to `audit_log`;
  every record change is kept in `patient_history`.
* **Model governance:** `train_model.py` writes `clinical_triage_model.card.json` (SHA-256, data hash,
  metrics, intended use). The service refuses to start if the model file does not match its card, and CI
  fails if someone swaps the model without retraining. Each prediction is logged with model version + hash.
* **Monitoring:** live inputs are compared with a training reference profile (PSI per feature); a
  shift > 0.25 is flagged "significant", meaning the model needs re-checking or retraining.
* **Ops:** structured JSON logs with request IDs, security headers (HSTS, no-sniff, no-frame), request
  size limit, docs hidden in production, non-root Docker image with health check, SQLite on a volume.
* **CI:** GitHub Actions runs the test suite (pipeline, model, API, security cases), checks the model
  hash, builds the Docker image and checks that it starts.

## Retraining on real records

`import_records.py` turns a hospital export (CSV/Excel/JSON) into the training schema: it removes
identifiers, pseudonymises the patient number, maps ICD-10 codes or written diagnoses to the 29
conditions, normalises units and yes/no values (English and Swahili), and writes an import report.
`train_model.py` then keeps each patient's visits on one side of the train/test split and can add
synthetic cases to small real datasets (only if that measurably helps). Full walkthrough:
**[docs/RETRAINING.md](docs/RETRAINING.md)**. Try it on the fake sample export:

```bash
export AHEALTH_PSEUDONYM_SALT=demo-salt-change-me-0123
python import_records.py examples/hospital_export_sample.csv --config import_config.example.json \
       --out data/real_cases.csv --report reports/import_report.json
python train_model.py --data data/real_cases.csv --out models/demo.pkl --reports reports/demo \
       --augment-with data/clinical_cases.csv
```

## General health questions (OpenAI, optional)

Patients' questions about their own medicines are always answered from the doctor's record. Questions
that are not about their record ("What is malaria?", "How can I prevent diabetes?") can be passed to
the OpenAI API (`general_qa.py`):

```bash
export AHEALTH_OPENAI_API_KEY=sk-...        # or OPENAI_API_KEY
export AHEALTH_OPENAI_MODEL=<a chat model your OpenAI account can use>
```

* Only the question text is sent, scrubbed of names, phone numbers, e-mails, dates and ID numbers.
  No record, prescription, diagnosis or model output ever leaves the server; requests set `store: false`.
* The assistant is instructed to give general education only, never to change medicines or diagnose,
  and to send danger signs to hospital. Answers are labelled as AI-generated general information.
* Endpoints: automatically inside `POST /v1/patients/{id}/ask`, and `POST /v1/general/ask` for doctors and
  patients. Limited to 10 questions per user per minute. Off unless both variables are set.
* Before enabling it for patients, check that sending health questions to OpenAI is allowed under your
  data-protection rules and OpenAI's terms for your account (a data-processing agreement is recommended).

## Before real clinical use (your steps)

The software side is ready to deploy for a pilot. These are the steps that only you (with clinical
partners) can take before it is used on real patients:

1. **Real data:** collect de-identified clerking records in this schema, under ethics/IRB approval, and
   retrain (`train_model.py --data real.csv`). The synthetic-data metrics do not carry over.
2. **Clinical validation:** a prospective or retrospective study comparing the model's differentials
   with confirmed diagnoses, reviewed by clinicians, including per-age-group and per-sex performance.
3. **Regulatory:** decision-support software that suggests diagnoses is usually regulated as a medical
   device (in Tanzania via TMDA; elsewhere FDA / EU MDR / MHRA). Confirm the classification before launch.
4. **Data protection:** health data is sensitive personal data (e.g. Tanzania's Personal Data Protection
   Act 2022). Host on approved infrastructure, encrypt the disk/backups, define retention, get consent.
5. **Clinical safety review:** have a clinician approve the patient-assistant wording, warning signs
   and red-flag thresholds, and assign someone to review the drift report regularly.
6. **Hosting:** run behind HTTPS (reverse proxy or cloud load balancer), set strong secrets, back up
   the `/data` volume, and for multiple servers move from SQLite to PostgreSQL (`service/db.py` is the
   only storage module).

## Limitations and next steps

* Synthetic data: prevalences are textbook assumptions. Retrain on de-identified real clerkship
  records (same schema) as soon as they are available; `train_model.py --data your.csv` works unchanged.
* Medicine, Obs & Gyn and Paediatric classes rely on standard presentations because those documents
  contain no worked cases; adding case write-ups for those rotations would ground them better.
* The patient Q&A is rule-based and English-only; a Swahili phrasebook or an LLM constrained to the
  record would be natural extensions.
