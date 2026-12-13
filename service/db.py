"""SQLite persistence: users, patient records (versioned), audit log and prediction log.

SQLite keeps the deployment to one container. For multi-instance deployments swap
this module for PostgreSQL; the functions below are the only storage interface.
"""
from __future__ import annotations

import datetime as dt
import json
import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    username TEXT PRIMARY KEY,
    password_hash TEXT NOT NULL,
    role TEXT NOT NULL CHECK (role IN ('admin', 'doctor', 'patient')),
    patient_id TEXT,
    full_name TEXT,
    active INTEGER NOT NULL DEFAULT 1,
    failed_logins INTEGER NOT NULL DEFAULT 0,
    locked_until TEXT,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS patients (
    patient_id TEXT PRIMARY KEY,
    record_json TEXT NOT NULL,
    version INTEGER NOT NULL,
    updated_by TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS patient_history (
    patient_id TEXT NOT NULL,
    version INTEGER NOT NULL,
    record_json TEXT NOT NULL,
    updated_by TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY (patient_id, version)
);
CREATE TABLE IF NOT EXISTS audit_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    username TEXT,
    role TEXT,
    action TEXT NOT NULL,
    patient_id TEXT,
    outcome TEXT NOT NULL,
    detail TEXT,
    client_ip TEXT,
    request_id TEXT
);
CREATE TABLE IF NOT EXISTS prediction_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL,
    model_version TEXT NOT NULL,
    model_sha256 TEXT,
    features_json TEXT NOT NULL,
    top1 TEXT NOT NULL,
    top1_probability REAL NOT NULL,
    patient_id TEXT,
    username TEXT
);
CREATE INDEX IF NOT EXISTS ix_audit_ts ON audit_log (ts);
CREATE INDEX IF NOT EXISTS ix_pred_ts ON prediction_log (ts);
"""


def now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


class Database:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self.path, check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA foreign_keys=ON")
        self._conn.executescript(SCHEMA)

    @contextmanager
    def tx(self):
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                yield self._conn
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def query(self, sql: str, args: tuple = ()) -> list[sqlite3.Row]:
        with self._lock:
            return self._conn.execute(sql, args).fetchall()

    # ------------------------------------------------------------ users
    def get_user(self, username: str):
        rows = self.query("SELECT * FROM users WHERE username = ?", (username,))
        return rows[0] if rows else None

    def create_user(self, username, password_hash, role, patient_id=None, full_name=None):
        with self.tx() as c:
            c.execute("INSERT INTO users (username, password_hash, role, patient_id, full_name, created_at) "
                      "VALUES (?, ?, ?, ?, ?, ?)", (username, password_hash, role, patient_id, full_name, now()))

    def set_user_active(self, username: str, active: bool):
        with self.tx() as c:
            c.execute("UPDATE users SET active = ? WHERE username = ?", (int(active), username))

    def record_login(self, username: str, success: bool, max_failures: int, lockout_minutes: int):
        with self.tx() as c:
            if success:
                c.execute("UPDATE users SET failed_logins = 0, locked_until = NULL WHERE username = ?", (username,))
                return
            c.execute("UPDATE users SET failed_logins = failed_logins + 1 WHERE username = ?", (username,))
            row = c.execute("SELECT failed_logins FROM users WHERE username = ?", (username,)).fetchone()
            if row and row["failed_logins"] >= max_failures:
                until = (dt.datetime.now(dt.timezone.utc) + dt.timedelta(minutes=lockout_minutes)).isoformat()
                c.execute("UPDATE users SET locked_until = ?, failed_logins = 0 WHERE username = ?", (until, username))

    def admin_exists(self) -> bool:
        return bool(self.query("SELECT 1 FROM users WHERE role = 'admin' AND active = 1 LIMIT 1"))

    # ------------------------------------------------------------ patients
    def get_patient(self, patient_id: str):
        rows = self.query("SELECT * FROM patients WHERE patient_id = ?", (patient_id,))
        if not rows:
            return None
        r = rows[0]
        return {"record": json.loads(r["record_json"]), "version": r["version"],
                "updated_by": r["updated_by"], "updated_at": r["updated_at"]}

    def upsert_patient(self, patient_id: str, record: dict, username: str, expected_version: int | None) -> int:
        """Optimistic concurrency: pass the version you read; a stale write raises ValueError."""
        blob = json.dumps(record, sort_keys=True)
        with self.tx() as c:
            row = c.execute("SELECT version FROM patients WHERE patient_id = ?", (patient_id,)).fetchone()
            current = row["version"] if row else 0
            if expected_version is not None and expected_version != current:
                raise ValueError(f"version conflict: record is at version {current}")
            version = current + 1
            ts = now()
            c.execute("INSERT INTO patients (patient_id, record_json, version, updated_by, updated_at) "
                      "VALUES (?, ?, ?, ?, ?) ON CONFLICT(patient_id) DO UPDATE SET record_json = excluded.record_json, "
                      "version = excluded.version, updated_by = excluded.updated_by, updated_at = excluded.updated_at",
                      (patient_id, blob, version, username, ts))
            c.execute("INSERT INTO patient_history VALUES (?, ?, ?, ?, ?)", (patient_id, version, blob, username, ts))
        return version

    def list_patients(self, limit: int = 100, offset: int = 0):
        return self.query("SELECT patient_id, version, updated_by, updated_at FROM patients "
                          "ORDER BY updated_at DESC LIMIT ? OFFSET ?", (limit, offset))

    # ------------------------------------------------------------ logs
    def audit(self, action: str, outcome: str, username=None, role=None, patient_id=None,
              detail: dict | None = None, client_ip=None, request_id=None):
        with self.tx() as c:
            c.execute("INSERT INTO audit_log (ts, username, role, action, patient_id, outcome, detail, client_ip, request_id) "
                      "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                      (now(), username, role, action, patient_id, outcome,
                       json.dumps(detail) if detail else None, client_ip, request_id))

    def log_prediction(self, model_version, model_sha, features: dict, top1: str, p: float, patient_id, username):
        with self.tx() as c:
            c.execute("INSERT INTO prediction_log (ts, model_version, model_sha256, features_json, top1, top1_probability, "
                      "patient_id, username) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                      (now(), model_version, model_sha, json.dumps(features), top1, p, patient_id, username))

    def recent_predictions(self, limit: int = 1000):
        return self.query("SELECT * FROM prediction_log ORDER BY id DESC LIMIT ?", (limit,))

    def audit_entries(self, limit: int = 200, patient_id: str | None = None):
        if patient_id:
            return self.query("SELECT * FROM audit_log WHERE patient_id = ? ORDER BY id DESC LIMIT ?", (patient_id, limit))
        return self.query("SELECT * FROM audit_log ORDER BY id DESC LIMIT ?", (limit,))
