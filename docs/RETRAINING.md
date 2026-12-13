# Retraining on real, anonymised hospital records

This is the step-by-step process for replacing the synthetic training data with real clerking
records. Steps 0 and 6 are approvals only your institution can give; the rest is commands.

## 0. Before you touch any data

- **Ethics approval** (IRB / research ethics committee) for using routine records to build the model.
- **Data-sharing agreement** with the hospital, naming who may hold the export and where.
- Work on an **approved, encrypted machine**. Never e-mail exports, never put them in GitHub or a chat.
  `data/real_*.csv`, `*.xlsx` exports and `reports/import_report.json` are covered by `.gitignore`.

## 1. Get an export

Ask the records/EMR team for one row per encounter (admission or clinic visit) with whatever of
these they have. Column names do not matter, as you map them in step 2.

| Needed | Examples |
|---|---|
| Final diagnosis | ICD-10 code (best) **or** the written discharge/final diagnosis |
| Age or date of birth (+ visit date) | used to compute age, then deleted |
| Sex | F/M, Female/Male, Ke/Me |
| Vitals | temperature (°C or °F), pulse, RR, BP as `120/80` or two columns, SpO2, BMI, MUAC |
| Symptoms / exam / risk factors | yes/no columns (Yes/No, 1/0, Ndiyo/Hapana, +/−) and/or a free-text chief complaints column |
| A patient number (MRN) | only used to build a pseudonymous key so repeat visits stay together |

CSV, Excel (`.xlsx`) or JSON-lines all work.

## 2. Write the mapping file

```bash
cp import_config.example.json my_hospital_config.json
```

Edit `"columns"`: left = your hospital's column header, right = the model feature name
(see `data/condition_catalogue.json` → `schema` for all names). Special targets:

- `"bp"`: a combined `120/80` column
- `"diagnosis_code"`: ICD-10 column; `"diagnosis_text"`: written diagnosis column (use either or both)
- `"complaints_text"`: free text; English/Swahili keywords switch symptom flags on, then the text is discarded

Also set `identifier_columns` (anything identifying that you did not map), `patient_key_column`,
`date_of_birth_column`, `visit_date_column`, and `units` (`"temperature": "F"`, `"age": "months"`,
`"symptom_duration": "days"` when needed).

## 3. Import (anonymise + map + validate)

```bash
export AHEALTH_PSEUDONYM_SALT='<32 random characters - store it in a password manager, reuse it every time>'
python import_records.py exports/hospital_2026.xlsx --config my_hospital_config.json \
       --out data/real_cases.csv --report reports/import_report.json
```

What happens: identifier columns are dropped first; the MRN becomes a salted hash (`patient_key`);
dates are only used for age; ages > 89 become 90; values are normalised and range-checked;
diagnoses are mapped to the model's 29 condition codes.

**Read `reports/import_report.json`** before training:

- `unmapped_diagnoses`: add common ones to `text_diagnosis_map` in your config and re-run.
- `conditions_dropped_too_few_cases`: fewer than 10 cases; collect more or accept that the model
  won't predict those conditions.
- `missingness`: a feature that is almost always empty cannot help the model.
- `identifier_columns_removed`: confirm every identifying column is listed.

Then open `data/real_cases.csv` and spot-check that no names, phone numbers or MRNs remain.

## 4. Train

```bash
# real data only
python train_model.py --data data/real_cases.csv --out models/real_v1.pkl --reports reports/real_v1

# small real dataset (a few hundred cases): let it try adding synthetic cases to TRAINING only
python train_model.py --data data/real_cases.csv --out models/real_v1.pkl --reports reports/real_v1 \
       --augment-with data/clinical_cases.csv --augment-ratio 0.5
```

Automatic safeguards on real data:

- **Patient-grouped splits:** all visits of one patient stay in either training or testing, so the
  test score is not inflated by the model having seen the same patient.
- **Synthetic augmentation is kept only if it improves** macro recall on a validation split of the
  real training data. Test scores are always measured on real patients only.
- Calibration is re-checked and switched on if it improves the probabilities.

## 5. Decide whether the new model is good enough

Compare `reports/real_v1/metrics.json` and `classification_report.txt` with the current model:

- macro **recall** per condition (missed diagnoses), especially for dangerous conditions
  (meningitis, ectopic pregnancy, pre-eclampsia, intestinal obstruction)
- **top-3 accuracy** (is the right answer in the differential list?)
- the **confusion pairs**: do they make clinical sense?
- probability quality (`ece` close to 0)

Have a clinician review these with you. Real-data scores will be lower than the synthetic 0.87, and
that is the honest number.

## 6. Deploy the new model

```bash
cp models/real_v1.pkl models/real_v1.card.json /srv/ahealth/models/
# point the service at it and restart
AHEALTH_MODEL_PATH=/srv/ahealth/models/real_v1.pkl docker compose up -d
```

The service checks the file against its card's SHA-256 and refuses a mismatched model. Keep the
previous `.pkl` + `.card.json` so you can roll back by switching `AHEALTH_MODEL_PATH` back.

After deployment, watch `GET /admin/monitoring/drift` weekly. A "significant" status means the
patients being seen differ from the training data, so retrain with newer records.

## 7. Repeat

Retrain every few months (or when drift is significant) with the full history of exports, the
same config and **the same salt**, so returning patients keep the same `patient_key`.
