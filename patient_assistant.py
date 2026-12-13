#!/usr/bin/env python3
"""
Doctor / patient assistant built around a doctor-authored patient record.

The doctor enters the patient's structured clinical information and the
prescriptions they have decided on (see examples/patient_record_pud.json).
Two views use that record:

  doctor  : runs the diagnosis model on the record's `clinical` block and shows
            ranked differentials, red flags and missing vitals (decision support).
  patient : answers the patient's questions about THEIR medicines - what each one
            is for, how and when to take it, for how long, what to do if a dose
            is missed - using only what the doctor wrote. It never invents a
            dose, never suggests a new medicine and never shows the model's guesses;
            the only diagnosis it reports is the one the doctor confirmed.

    python patient_assistant.py doctor  --record examples/patient_record_pud.json
    python patient_assistant.py patient --record examples/patient_record_pud.json \
        --ask "How do I take omeprazole?"
    python patient_assistant.py patient --record examples/patient_record_pud.json   # chat
    python patient_assistant.py validate --record examples/patient_record_pud.json
"""
from __future__ import annotations

import argparse
import difflib
import json
import re
import sys
from pathlib import Path

REQUIRED_RX = ["drug", "dose", "frequency", "duration"]
FALLBACK = ("I can only answer from what your doctor wrote in your record, and that "
            "isn't covered there. Please ask your doctor or pharmacist.")
EMERGENCY_TERMS = [
    "can't breathe", "cannot breathe", "difficulty breathing", "chest pain", "vomiting blood",
    "blood in vomit", "black stool", "unconscious", "fainted", "fainting", "seizure", "convuls",
    "fits", "heavy bleeding", "bleeding heavily", "swollen face", "swelling of the face",
    "swollen lips", "rash all over", "suicid", "overdose", "took too many",
]


# ------------------------------------------------------------------ record handling
def load_record(path: str | Path) -> dict:
    rec = json.loads(Path(path).read_text())
    problems = validate_record(rec)
    if problems:
        raise ValueError("Patient record is incomplete:\n  - " + "\n  - ".join(problems))
    return rec


def validate_record(rec: dict) -> list[str]:
    problems = []
    for k in ("patient_id", "clinical", "prescriptions", "doctor"):
        if k not in rec:
            problems.append(f"missing '{k}'")
    for i, rx in enumerate(rec.get("prescriptions", [])):
        for k in REQUIRED_RX:
            if not rx.get(k):
                problems.append(f"prescription #{i + 1} ({rx.get('drug', '?')}) missing '{k}'")
    return problems


# ------------------------------------------------------------------ doctor view
def doctor_view(rec: dict, top_k: int = 5, model_path: str | None = None) -> dict:
    from predict import DEFAULT_MODEL, predict  # lazy: patient view must not need the model

    clinical = dict(rec["clinical"])
    for k in ("age_years", "sex"):
        clinical.setdefault(k, rec.get(k))
    res = predict(clinical, top_k=top_k, model_path=model_path or DEFAULT_MODEL)
    confirmed = (rec.get("doctor") or {}).get("confirmed_diagnosis_code")
    if confirmed:
        ranks = [p["diagnosis"] for p in res["top_predictions"]]
        res["confirmed_diagnosis_rank"] = ranks.index(confirmed) + 1 if confirmed in ranks else None
    return res


# ------------------------------------------------------------------ patient view
def _drug_aliases(rx: dict) -> list[str]:
    names = [rx["drug"]] + rx.get("aliases", [])
    return [n.lower() for n in names]


def find_drugs(question: str, prescriptions: list[dict]) -> list[dict]:
    q = question.lower()
    hits = [rx for rx in prescriptions if any(a in q for a in _drug_aliases(rx))]
    if hits:
        return hits
    words = re.findall(r"[a-z][a-z\-]{3,}", q)
    for rx in prescriptions:  # tolerate spelling mistakes ("omeprazol", "amoxcillin")
        for alias in _drug_aliases(rx):
            if difflib.get_close_matches(alias, words, n=1, cutoff=0.75):
                hits.append(rx)
                break
    return hits


def _how_to_take(rx: dict) -> str:
    parts = [f"{rx['drug']}" + (f" {rx['strength']}" if rx.get("strength") else "") + ":",
             f"take {rx['dose']}"]
    if rx.get("route"):
        parts.append(rx["route"])
    parts.append(rx["frequency"])
    if rx.get("timing"):
        parts.append(f"({rx['timing']})")
    s = " ".join(parts) + f", for {rx['duration']}."
    if rx.get("instructions"):
        s += f" Your doctor also says: {rx['instructions']}"
    return s


INTENTS = [  # (intent, regex) checked in order: specific before generic
    ("missed", r"\b(miss|missed|forgot|forget|skipped?)\b"),
    ("side_effects", r"side ?effect|reaction|feel (sick|bad|dizzy)|makes me"),
    ("warning", r"danger|emergency|warning|when should i (worry|go)|go to (the )?hospital"),
    ("diagnosis", r"diagnos|what do i have|my (condition|illness|disease|problem)|what is wrong"),
    ("follow_up", r"follow.?up|next (visit|appointment)|come back|\breturn\b|\breview\b"),
    ("advice", r"\b(advice|avoid|smok\w*|lifestyle|diet)\b"),
    ("purpose", r"\b(what is|what's|why|for what|what for|purpose|used for|treat)\b"),
    ("duration", r"how long|how many days|until when|when (do|can|should) i stop|\bstop\b|duration|finish"),
    ("food_alcohol", r"\b(food|eat|meal|empty stomach|alcohol|beer|drink|milk)\b"),
    ("how", r"\b(how|when|dose|dosage|times?|take|use|much|many)\b"),
    ("list", r"\b(medicines?|medications?|drugs?|tablets?|pills?|prescri\w*)\b"),
]


def detect_intent(q: str) -> str:
    ql = q.lower()
    for name, pat in INTENTS:
        if re.search(pat, ql):
            return name
    return "unknown"


def answer_with_source(question: str, rec: dict) -> tuple[str, str]:
    """Return (reply, source). source: "record" (from the doctor's record), "emergency",
    or "general" (not about this patient's record: a general health question that the
    service may pass to an external general-information assistant)."""
    q = question.strip()
    ql = q.lower()
    doctor = rec.get("doctor", {})
    rxs = rec.get("prescriptions", [])

    if any(t in ql for t in EMERGENCY_TERMS):
        signs = "; ".join(doctor.get("warning_signs", []))
        return ("This may be an emergency. Go to the nearest hospital or call emergency services now. "
                + (f"Your doctor asked you to come back urgently if you have: {signs}." if signs else "")), "emergency"

    drugs = find_drugs(q, rxs)
    intent = detect_intent(q)
    named_unknown = re.search(r"\b(can i (also )?take|should i take|is it ok to take)\s+([a-z\-]+)", ql)
    if named_unknown and not drugs:
        return (f"'{named_unknown.group(3)}' is not one of the medicines your doctor prescribed. "
                "Please check with your doctor or pharmacist before taking anything new, "
                "as it may interact with your treatment."), "record"

    if intent == "diagnosis":
        dx = doctor.get("confirmed_diagnosis")
        return (f"Your doctor recorded: {dx}." if dx else
                "Your doctor has not recorded a confirmed diagnosis yet. Please ask them at your next visit."), "record"
    if intent == "advice" and not drugs:
        return doctor.get("notes_for_patient") or FALLBACK, "record"
    if intent == "follow_up":
        return doctor.get("follow_up") or FALLBACK, "record"
    if intent == "warning":
        signs = doctor.get("warning_signs")
        return ("Come back to the hospital straight away if you have: " + "; ".join(signs) + ".") if signs else FALLBACK, "record"
    if intent == "list" and not drugs or (intent in ("how", "unknown") and not drugs and re.search(r"medic|drug|tablet|pill", ql)):
        if not rxs:
            return "Your doctor has not recorded any medicines for you.", "record"
        lines = [f"Your doctor prescribed {len(rxs)} medicine(s):"]
        lines += [f"  {i}. {_how_to_take(rx)}" for i, rx in enumerate(rxs, 1)]
        return "\n".join(lines), "record"

    refers_to_meds = re.search(r"\b(medicines?|medications?|drugs?|tablets?|pills?|doses?|capsules?|injections?|"
                               r"it|them|this|these|prescri\w*)\b", ql)
    if not drugs and not refers_to_meds and intent in ("unknown", "purpose", "how", "food_alcohol", "side_effects"):
        return FALLBACK, "general"

    if not drugs:
        if len(rxs) == 1:
            drugs = rxs
        else:
            names = ", ".join(rx["drug"] for rx in rxs)
            return f"Which medicine do you mean? Your prescription has: {names}.", "record"

    out = []
    for rx in drugs:
        if intent == "purpose":
            out.append(f"{rx['drug']}: {rx['purpose']}" if rx.get("purpose") else
                       f"{rx['drug']}: your doctor did not write what it is for. {FALLBACK}")
        elif intent == "duration":
            out.append(f"{rx['drug']}: take it for {rx['duration']}. Do not stop early unless your doctor tells you to, even if you feel better.")
        elif intent == "missed":
            out.append(f"{rx['drug']}: {rx['missed_dose']}" if rx.get("missed_dose") else
                       f"{rx['drug']}: your doctor did not leave missed-dose instructions. Do not take a double dose; ask your pharmacist.")
        elif intent == "side_effects":
            out.append(f"{rx['drug']}: {rx['side_effects']}" if rx.get("side_effects") else
                       f"{rx['drug']}: your doctor did not list side effects. If you feel unwell after taking it, contact your doctor or pharmacist.")
        elif intent == "food_alcohol":
            extra = ". ".join(x.rstrip(".") for x in (rx.get("timing"), rx.get("instructions")) if x)
            extra = extra[:1].upper() + extra[1:] + "." if extra else ""
            out.append(f"{rx['drug']}: {extra}" if extra else f"{rx['drug']}: {FALLBACK}")
        else:  # how / list / unknown with a named drug
            out.append(_how_to_take(rx))
    return "\n".join(out), "record"


def answer(question: str, rec: dict) -> str:
    return answer_with_source(question, rec)[0]


def chat(rec: dict) -> None:
    name = rec.get("name", "there")
    print(f"Hello {name}. Ask me about the medicines your doctor prescribed (type 'quit' to exit).")
    while True:
        try:
            line = input("> ").strip()
        except EOFError:
            break
        if line.lower() in ("quit", "exit", "q"):
            break
        if line:
            print(answer(line, rec) + "\n")


# ------------------------------------------------------------------ CLI
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("view", choices=["doctor", "patient", "validate"])
    ap.add_argument("--record", required=True)
    ap.add_argument("--ask", help="single question (patient view); omit for interactive chat")
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--model")
    args = ap.parse_args()

    if args.view == "validate":
        problems = validate_record(json.loads(Path(args.record).read_text()))
        print("Record OK" if not problems else "Problems:\n  - " + "\n  - ".join(problems))
        sys.exit(1 if problems else 0)

    rec = load_record(args.record)
    if args.view == "doctor":
        print(json.dumps(doctor_view(rec, args.top_k, args.model), indent=2))
    elif args.ask:
        print(answer(args.ask, rec))
    else:
        chat(rec)


if __name__ == "__main__":
    main()
