"""Request/response schemas with clinical range validation.

Unknown fields are rejected (extra="forbid") so a typo such as "temprature" is an
error instead of being silently ignored.
"""
from __future__ import annotations

import re
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, create_model, field_validator, model_validator

from generate_dataset import BINARY_FEATURES, JAUNDICE_PATTERNS, PAIN_SITES

PATIENT_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_\-]{2,63}$")

_numeric = {
    "age_years": (Optional[float], Field(None, ge=0, le=110, description="Age in years (0.1 = ~5 weeks)")),
    "temperature_c": (Optional[float], Field(None, ge=33, le=43)),
    "pulse_rate": (Optional[float], Field(None, ge=30, le=220)),
    "respiratory_rate": (Optional[float], Field(None, ge=5, le=90)),
    "sbp": (Optional[float], Field(None, ge=50, le=250, description="Systolic BP mmHg")),
    "dbp": (Optional[float], Field(None, ge=25, le=150, description="Diastolic BP mmHg")),
    "bmi": (Optional[float], Field(None, ge=8, le=60)),
    "o2_sat": (Optional[float], Field(None, ge=50, le=100)),
    "symptom_duration_weeks": (Optional[float], Field(None, ge=0, le=520)),
    "muac_cm": (Optional[float], Field(None, ge=6, le=35)),
    "dysphagia_grade": (Optional[int], Field(None, ge=0, le=6)),
}
_categorical = {
    "sex": (Optional[Literal["F", "M"]], None),
    "pain_site": (Optional[Literal[tuple(PAIN_SITES)]], None),  # type: ignore[valid-type]
    "jaundice_pattern": (Optional[Literal[tuple(JAUNDICE_PATTERNS)]], None),  # type: ignore[valid-type]
}
_binary = {f: (bool, False) for f in BINARY_FEATURES}


class _ClinicalBase(BaseModel):
    model_config = ConfigDict(extra="forbid")

    @model_validator(mode="after")
    def _consistency(self):
        if self.sbp is not None and self.dbp is not None and self.dbp >= self.sbp:
            raise ValueError("dbp must be lower than sbp")
        if self.sex == "M" and (self.pregnant or self.vaginal_bleeding or self.amenorrhoea):
            raise ValueError("pregnancy / gynaecological findings recorded for a male patient")
        if self.pregnant and self.age_years is not None and not 10 <= self.age_years <= 60:
            raise ValueError("pregnant=true is outside the plausible age range")
        return self


ClinicalInput = create_model("ClinicalInput", __base__=_ClinicalBase, **_numeric, **_categorical, **_binary)


class Prescription(BaseModel):
    model_config = ConfigDict(extra="forbid")
    drug: str = Field(min_length=2, max_length=80)
    aliases: list[str] = Field(default_factory=list, max_length=10)
    strength: Optional[str] = Field(None, max_length=40)
    dose: str = Field(min_length=1, max_length=80)
    route: Optional[str] = Field(None, max_length=40)
    frequency: str = Field(min_length=2, max_length=80)
    timing: Optional[str] = Field(None, max_length=200)
    duration: str = Field(min_length=1, max_length=60)
    purpose: Optional[str] = Field(None, max_length=300)
    instructions: Optional[str] = Field(None, max_length=500)
    side_effects: Optional[str] = Field(None, max_length=500)
    missed_dose: Optional[str] = Field(None, max_length=300)


class DoctorNotes(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: Optional[str] = Field(None, max_length=100)
    confirmed_diagnosis: Optional[str] = Field(None, max_length=300)
    confirmed_diagnosis_code: Optional[str] = Field(None, max_length=80)
    follow_up: Optional[str] = Field(None, max_length=300)
    warning_signs: list[str] = Field(default_factory=list, max_length=20)
    notes_for_patient: Optional[str] = Field(None, max_length=1000)


class PatientRecordIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: Optional[str] = Field(None, max_length=100)
    age_years: Optional[float] = Field(None, ge=0, le=110)
    sex: Optional[Literal["F", "M"]] = None
    clinical: ClinicalInput = Field(default_factory=ClinicalInput)  # type: ignore[valid-type]
    doctor: DoctorNotes = Field(default_factory=DoctorNotes)
    prescriptions: list[Prescription] = Field(default_factory=list, max_length=30)
    expected_version: Optional[int] = Field(
        None, description="Version you last read; the save is rejected if someone changed the record since")


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    clinical: ClinicalInput  # type: ignore[valid-type]
    patient_id: Optional[str] = None
    top_k: int = Field(3, ge=1, le=10)

    @field_validator("patient_id")
    @classmethod
    def _pid(cls, v):
        if v is not None and not PATIENT_ID_RE.match(v):
            raise ValueError("invalid patient_id")
        return v


class AskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: str = Field(min_length=1, max_length=500)


class LoginRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    username: str = Field(min_length=3, max_length=64)
    password: str = Field(min_length=1, max_length=256)


class UserCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    username: str = Field(pattern=r"^[a-zA-Z0-9_.\-]{3,64}$")
    password: str = Field(min_length=10, max_length=256)
    role: Literal["admin", "doctor", "patient"]
    full_name: Optional[str] = Field(None, max_length=100)
    patient_id: Optional[str] = None

    @model_validator(mode="after")
    def _patient_link(self):
        if self.role == "patient":
            if not self.patient_id or not PATIENT_ID_RE.match(self.patient_id):
                raise ValueError("patient accounts need a valid patient_id")
        elif self.patient_id:
            raise ValueError("only patient accounts are linked to a patient_id")
        return self
