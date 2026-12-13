"""
A-HEALTH ML web service (FastAPI).

Roles
  admin   : manages accounts, reads the audit log and drift monitoring
  doctor  : runs the diagnosis model, creates/updates patient records and prescriptions
  patient : reads their own medicines/instructions and asks questions about them;
            never sees model output or other patients

Run:  uvicorn service.main:app --host 0.0.0.0 --port 8000
Docs: /docs (disabled in production unless AHEALTH_ENABLE_DOCS=1)
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
import sklearn
from fastapi import Depends, FastAPI, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from monitoring import drift_report
from general_qa import GeneralQA
from patient_assistant import answer_with_source
from predict import predict_with_bundle

from .config import Settings
from .db import Database
from .schemas import (PATIENT_ID_RE, AskRequest, LoginRequest, PatientRecordIn, PredictRequest,
                      UserCreate)
from .security import create_token, hash_password, password_problems, verify_password, verify_token

log = logging.getLogger("ahealth")
logging.basicConfig(level=os.getenv("AHEALTH_LOG_LEVEL", "INFO"),
                    format='{"ts":"%(asctime)s","level":"%(levelname)s","msg":%(message)s}')


def _jlog(**kw) -> None:
    log.info(json.dumps(kw, default=str))


# ------------------------------------------------------------------ model loading
class ModelService:
    def __init__(self, path: Path, verify_hash: bool):
        self.path = Path(path)
        raw = self.path.read_bytes()
        self.sha256 = hashlib.sha256(raw).hexdigest()
        card_path = self.path.with_suffix(".card.json")
        self.card = json.loads(card_path.read_text()) if card_path.exists() else {}
        if verify_hash:
            if not self.card:
                raise RuntimeError(f"model card {card_path} missing; refusing to serve an unregistered model")
            if self.card.get("model_sha256") != self.sha256:
                raise RuntimeError("model file hash does not match its model card; refusing to load")
        self.bundle = joblib.load(self.path)
        trained_with = self.bundle.get("sklearn_version")
        if trained_with and trained_with != sklearn.__version__:
            log.warning(json.dumps({"event": "sklearn_version_mismatch", "trained": trained_with,
                                    "runtime": sklearn.__version__}))
        self.version = self.bundle["model_version"]

    def info(self) -> dict:
        return {"model_version": self.version, "model_name": self.bundle["model_name"],
                "model_sha256": self.sha256, "classes": self.bundle["classes"],
                "card": self.card, "disclaimer": self.bundle.get("disclaimer")}


# ------------------------------------------------------------------ app factory
def create_app(settings: Settings | None = None, general_qa: GeneralQA | None = None) -> FastAPI:
    settings = settings or Settings()
    secret = settings.effective_secret()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.db = Database(settings.db_path)
        app.state.model = ModelService(settings.model_path, settings.verify_model_hash)
        app.state.general = general_qa or GeneralQA()
        if settings.bootstrap_admin_user and not app.state.db.admin_exists():
            problems = password_problems(settings.bootstrap_admin_password)
            if problems:
                raise RuntimeError("AHEALTH_ADMIN_PASSWORD needs " + ", ".join(problems))
            app.state.db.create_user(settings.bootstrap_admin_user,
                                     hash_password(settings.bootstrap_admin_password), "admin",
                                     full_name="Bootstrap admin")
            _jlog(event="bootstrap_admin_created", username=settings.bootstrap_admin_user)
        _jlog(event="startup", env=settings.env, model_version=app.state.model.version,
              model_sha256=app.state.model.sha256[:12], general_ai=app.state.general.enabled)
        yield

    docs = not settings.is_production or os.getenv("AHEALTH_ENABLE_DOCS") == "1"
    app = FastAPI(title="A-HEALTH ML", version="1.0.0", lifespan=lifespan,
                  docs_url="/docs" if docs else None, redoc_url=None,
                  openapi_url="/openapi.json" if docs else None)
    bearer = HTTPBearer(auto_error=False)

    # -------------------------------------------------------------- middleware
    @app.middleware("http")
    async def guard(request: Request, call_next):
        rid = request.headers.get("x-request-id") or uuid.uuid4().hex
        request.state.request_id = rid
        length = request.headers.get("content-length")
        if length and length.isdigit() and int(length) > settings.max_request_bytes:
            return JSONResponse({"detail": "request too large"}, status_code=413)
        t0 = time.perf_counter()
        response = await call_next(request)
        response.headers.update({
            "X-Request-ID": rid, "X-Content-Type-Options": "nosniff", "X-Frame-Options": "DENY",
            "Referrer-Policy": "no-referrer", "Cache-Control": "no-store",
            "Content-Security-Policy": "default-src 'none'; frame-ancestors 'none'" if not docs else
            "frame-ancestors 'none'",
        })
        if settings.is_production:
            response.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"
        _jlog(event="request", rid=rid, method=request.method, path=request.url.path,
              status=response.status_code, ms=round((time.perf_counter() - t0) * 1000, 1))
        return response

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError):
        errors = [{"field": ".".join(str(p) for p in e["loc"][1:]), "error": e["msg"]} for e in exc.errors()]
        return JSONResponse({"detail": "invalid input", "errors": errors}, status_code=422)

    @app.exception_handler(Exception)
    async def unhandled(request: Request, exc: Exception):
        log.exception(json.dumps({"event": "unhandled_error", "rid": getattr(request.state, "request_id", None)}))
        return JSONResponse({"detail": "internal error", "request_id": getattr(request.state, "request_id", None)},
                            status_code=500)

    # -------------------------------------------------------------- auth helpers
    def db(request: Request) -> Database:
        return request.app.state.db

    def current_user(request: Request, cred: HTTPAuthorizationCredentials | None = Depends(bearer)) -> dict:
        claims = verify_token(cred.credentials, secret) if cred else None
        if not claims:
            raise HTTPException(status.HTTP_401_UNAUTHORIZED, "invalid or expired token",
                                headers={"WWW-Authenticate": "Bearer"})
        user = request.app.state.db.get_user(claims["sub"])
        if not user or not user["active"]:
            raise HTTPException(status.HTTP_401_UNAUTHORIZED, "account disabled")
        return {"username": user["username"], "role": user["role"], "patient_id": user["patient_id"]}

    def require(*roles: str):
        def dep(user: dict = Depends(current_user)) -> dict:
            if user["role"] not in roles:
                raise HTTPException(status.HTTP_403_FORBIDDEN, "not allowed for this role")
            return user
        return dep

    def audit(request: Request, action: str, outcome: str, user: dict | None = None,
              patient_id: str | None = None, detail: dict | None = None):
        request.app.state.db.audit(action, outcome, username=(user or {}).get("username"),
                                   role=(user or {}).get("role"), patient_id=patient_id, detail=detail,
                                   client_ip=request.client.host if request.client else None,
                                   request_id=getattr(request.state, "request_id", None))

    def check_pid(pid: str) -> str:
        if not PATIENT_ID_RE.match(pid):
            raise HTTPException(422, "invalid patient_id")
        return pid

    def can_see_patient(user: dict, pid: str) -> None:
        if user["role"] == "patient" and user["patient_id"] != pid:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "patient not found")  # do not reveal existence

    def model_payload(clinical: dict, record: dict | None = None) -> dict:
        payload = {k: v for k, v in clinical.items() if v is not None}
        if record:
            for k in ("age_years", "sex"):
                if payload.get(k) is None and record.get(k) is not None:
                    payload[k] = record[k]
        return payload

    def run_model(request: Request, user: dict, payload: dict, top_k: int, patient_id: str | None) -> dict:
        ms: ModelService = request.app.state.model
        result = predict_with_bundle(ms.bundle, payload, top_k)
        top = result["top_predictions"][0]
        request.app.state.db.log_prediction(ms.version, ms.sha256, payload, top["diagnosis"],
                                            top["probability"], patient_id, user["username"])
        result["model"]["sha256"] = ms.sha256[:12]
        return result

    # -------------------------------------------------------------- health
    @app.get("/health", tags=["ops"])
    def health():
        return {"status": "ok"}

    @app.get("/ready", tags=["ops"])
    def ready(request: Request):
        try:
            request.app.state.db.query("SELECT 1")
            return {"status": "ready", "model_version": request.app.state.model.version}
        except Exception:
            raise HTTPException(503, "not ready")

    # -------------------------------------------------------------- auth
    @app.post("/auth/login", tags=["auth"])
    def login(body: LoginRequest, request: Request, database: Database = Depends(db)):
        user = database.get_user(body.username)
        now = datetime.now(timezone.utc).isoformat()
        if user and user["locked_until"] and user["locked_until"] > now:
            audit(request, "login", "locked", detail={"username": body.username})
            raise HTTPException(429, "account temporarily locked after repeated failed logins")
        ok = bool(user) and user["active"] and verify_password(body.password, user["password_hash"])
        if user:
            database.record_login(body.username, ok, settings.max_login_failures, settings.lockout_minutes)
        if not ok:
            audit(request, "login", "denied", detail={"username": body.username})
            raise HTTPException(401, "invalid username or password")
        token = create_token({"sub": user["username"], "role": user["role"]}, secret, settings.token_ttl_minutes)
        audit(request, "login", "ok", {"username": user["username"], "role": user["role"]})
        return {"access_token": token, "token_type": "bearer", "role": user["role"],
                "patient_id": user["patient_id"], "expires_in": settings.token_ttl_minutes * 60}

    @app.get("/auth/me", tags=["auth"])
    def me(user: dict = Depends(current_user)):
        return user

    # -------------------------------------------------------------- admin
    @app.post("/admin/users", status_code=201, tags=["admin"])
    def create_user(body: UserCreate, request: Request, user: dict = Depends(require("admin")),
                    database: Database = Depends(db)):
        problems = password_problems(body.password)
        if problems:
            raise HTTPException(422, "password needs " + ", ".join(problems))
        if database.get_user(body.username):
            raise HTTPException(409, "username already exists")
        database.create_user(body.username, hash_password(body.password), body.role, body.patient_id, body.full_name)
        audit(request, "user_create", "ok", user, body.patient_id, {"new_user": body.username, "role": body.role})
        return {"username": body.username, "role": body.role, "patient_id": body.patient_id}

    @app.post("/admin/users/{username}/deactivate", tags=["admin"])
    def deactivate(username: str, request: Request, user: dict = Depends(require("admin")),
                   database: Database = Depends(db)):
        if not database.get_user(username):
            raise HTTPException(404, "user not found")
        if username == user["username"]:
            raise HTTPException(400, "you cannot deactivate yourself")
        database.set_user_active(username, False)
        audit(request, "user_deactivate", "ok", user, detail={"target": username})
        return {"username": username, "active": False}

    @app.get("/admin/audit", tags=["admin"])
    def audit_log(limit: int = 200, patient_id: str | None = None, user: dict = Depends(require("admin")),
                  database: Database = Depends(db)):
        return [dict(r) for r in database.audit_entries(min(limit, 1000), patient_id)]

    @app.get("/admin/monitoring/drift", tags=["admin"])
    def drift(request: Request, limit: int = 1000, user: dict = Depends(require("admin")),
              database: Database = Depends(db)):
        ms: ModelService = request.app.state.model
        rows = [r for r in database.recent_predictions(min(limit, 20000)) if r["model_version"] == ms.version]
        X = pd.DataFrame([json.loads(r["features_json"]) for r in rows])
        profile = ms.bundle.get("reference_profile")
        if profile is None:
            raise HTTPException(409, "model has no reference profile; retrain with the current train_model.py")
        report = drift_report(profile, X)
        if rows:
            probs = [r["top1_probability"] for r in rows]
            report["mean_top1_probability"] = round(sum(probs) / len(probs), 4)
            report["low_confidence_rate"] = round(sum(p < 0.5 for p in probs) / len(probs), 4)
            report["prediction_mix"] = pd.Series([r["top1"] for r in rows]).value_counts(normalize=True).round(4).to_dict()
        report["model_version"] = ms.version
        return report

    # -------------------------------------------------------------- model
    @app.get("/v1/model", tags=["model"])
    def model_info(request: Request, user: dict = Depends(require("doctor", "admin"))):
        return request.app.state.model.info()

    @app.post("/v1/predict", tags=["model"])
    def predict_endpoint(body: PredictRequest, request: Request, user: dict = Depends(require("doctor"))):
        result = run_model(request, user, model_payload(body.clinical.model_dump()), body.top_k, body.patient_id)
        audit(request, "predict", "ok", user, body.patient_id,
              {"top1": result["top_predictions"][0]["diagnosis"], "red_flags": len(result["red_flags"])})
        return result

    # -------------------------------------------------------------- patients
    @app.get("/v1/patients", tags=["patients"])
    def list_patients(limit: int = 100, offset: int = 0, user: dict = Depends(require("doctor")),
                      database: Database = Depends(db)):
        return [dict(r) for r in database.list_patients(min(limit, 500), max(offset, 0))]

    @app.put("/v1/patients/{patient_id}", tags=["patients"])
    def upsert_patient(patient_id: str, body: PatientRecordIn, request: Request,
                       user: dict = Depends(require("doctor")), database: Database = Depends(db)):
        check_pid(patient_id)
        record = body.model_dump(exclude={"expected_version"})
        record["patient_id"] = patient_id
        record["clinical"] = {k: v for k, v in record["clinical"].items() if v is not None and v is not False}
        if record["doctor"].get("confirmed_diagnosis_code") and \
                record["doctor"]["confirmed_diagnosis_code"] not in request.app.state.model.bundle["classes"]:
            raise HTTPException(422, "confirmed_diagnosis_code is not a known condition code")
        try:
            version = database.upsert_patient(patient_id, record, user["username"], body.expected_version)
        except ValueError as e:
            audit(request, "patient_upsert", "conflict", user, patient_id)
            raise HTTPException(409, str(e))
        audit(request, "patient_upsert", "ok", user, patient_id,
              {"version": version, "n_prescriptions": len(record["prescriptions"])})
        return {"patient_id": patient_id, "version": version}

    @app.get("/v1/patients/{patient_id}", tags=["patients"])
    def get_patient(patient_id: str, request: Request, user: dict = Depends(require("doctor", "patient")),
                    database: Database = Depends(db)):
        check_pid(patient_id)
        can_see_patient(user, patient_id)
        row = database.get_patient(patient_id)
        if not row:
            raise HTTPException(404, "patient not found")
        audit(request, "patient_read", "ok", user, patient_id)
        rec = row["record"]
        if user["role"] == "patient":  # patient view: own medicines and instructions only
            doc = rec.get("doctor", {})
            return {"patient_id": patient_id, "name": rec.get("name"),
                    "diagnosis": doc.get("confirmed_diagnosis"), "follow_up": doc.get("follow_up"),
                    "warning_signs": doc.get("warning_signs", []), "advice": doc.get("notes_for_patient"),
                    "prescriptions": rec.get("prescriptions", []), "updated_at": row["updated_at"]}
        return {**row, "patient_id": patient_id}

    @app.post("/v1/patients/{patient_id}/differentials", tags=["patients"])
    def differentials(patient_id: str, request: Request, top_k: int = 5, user: dict = Depends(require("doctor")),
                      database: Database = Depends(db)):
        check_pid(patient_id)
        row = database.get_patient(patient_id)
        if not row:
            raise HTTPException(404, "patient not found")
        rec = row["record"]
        result = run_model(request, user, model_payload(rec.get("clinical", {}), rec), min(max(top_k, 1), 10), patient_id)
        code = rec.get("doctor", {}).get("confirmed_diagnosis_code")
        if code:
            ranks = [p["diagnosis"] for p in result["top_predictions"]]
            result["confirmed_diagnosis_rank"] = ranks.index(code) + 1 if code in ranks else None
        audit(request, "differentials", "ok", user, patient_id, {"top1": result["top_predictions"][0]["diagnosis"]})
        return result

    @app.post("/v1/patients/{patient_id}/ask", tags=["patients"])
    def ask(patient_id: str, body: AskRequest, request: Request, user: dict = Depends(require("doctor", "patient")),
            database: Database = Depends(db)):
        check_pid(patient_id)
        can_see_patient(user, patient_id)
        row = database.get_patient(patient_id)
        if not row:
            raise HTTPException(404, "patient not found")
        rec = row["record"]
        reply, source = answer_with_source(body.question, rec)
        resp = {"answer": reply, "emergency": source == "emergency", "record_version": row["version"],
                "source": "Answered only from the instructions your doctor recorded."}
        if source == "general":
            resp.update(general_answer(request, user, body.question, names=[rec.get("name")]))
        # question text is logged (it is part of the care record); a record answer is reproducible from the version
        audit(request, "patient_question", "emergency" if source == "emergency" else "ok", user, patient_id,
              {"question": body.question, "record_version": row["version"], "answered_from": resp["source"]})
        return resp

    def general_answer(request: Request, user: dict, question: str, names=None) -> dict:
        gq: GeneralQA = request.app.state.general
        if not gq.enabled:
            return {"source": "Not covered by your doctor's instructions."}
        try:
            r = gq.ask(question, user=user["username"], names=names)
        except RuntimeError as e:
            return {"answer": f"{e}. For questions about your own care, please ask your doctor or pharmacist.",
                    "source": "general_ai_unavailable"}
        return {"answer": r["answer"], "source": r["disclaimer"], "general_ai": True}

    @app.post("/v1/general/ask", tags=["general"])
    def general_ask(body: AskRequest, request: Request, user: dict = Depends(require("doctor", "patient"))):
        """General health questions (not about a specific patient). Only the question text, scrubbed of
        numbers, e-mails, dates and ids, is sent to the external AI service."""
        if not request.app.state.general.enabled:
            raise HTTPException(503, "general questions are not enabled on this server")
        resp = general_answer(request, user, body.question)
        audit(request, "general_question", "ok" if resp.get("general_ai") else "unavailable", user,
              detail={"question_chars": len(body.question)})
        return resp

    return app


app = create_app() if os.getenv("AHEALTH_NO_AUTOAPP") != "1" else None
