"""Runtime settings, read from environment variables (12-factor style)."""
from __future__ import annotations

import os
import secrets
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _bool(name: str, default: bool) -> bool:
    return os.getenv(name, str(default)).strip().lower() in ("1", "true", "yes", "on")


@dataclass(frozen=True)
class Settings:
    env: str = field(default_factory=lambda: os.getenv("AHEALTH_ENV", "development"))
    db_path: Path = field(default_factory=lambda: Path(os.getenv("AHEALTH_DB_PATH", ROOT / "var" / "ahealth.db")))
    model_path: Path = field(default_factory=lambda: Path(os.getenv("AHEALTH_MODEL_PATH", ROOT / "clinical_triage_model.pkl")))
    # Secret used to sign access tokens. MUST be set in production (the service refuses to start otherwise).
    secret_key: str = field(default_factory=lambda: os.getenv("AHEALTH_SECRET_KEY", ""))
    token_ttl_minutes: int = field(default_factory=lambda: int(os.getenv("AHEALTH_TOKEN_TTL_MINUTES", "480")))
    # First admin account, created on start-up only if no admin exists yet.
    bootstrap_admin_user: str = field(default_factory=lambda: os.getenv("AHEALTH_ADMIN_USER", ""))
    bootstrap_admin_password: str = field(default_factory=lambda: os.getenv("AHEALTH_ADMIN_PASSWORD", ""))
    verify_model_hash: bool = field(default_factory=lambda: _bool("AHEALTH_VERIFY_MODEL_HASH", True))
    max_login_failures: int = 5
    lockout_minutes: int = 15
    max_request_bytes: int = 256 * 1024

    @property
    def is_production(self) -> bool:
        return self.env == "production"

    def effective_secret(self) -> str:
        if self.secret_key:
            if self.is_production and len(self.secret_key) < 32:
                raise RuntimeError("AHEALTH_SECRET_KEY must be at least 32 characters in production")
            return self.secret_key
        if self.is_production:
            raise RuntimeError("AHEALTH_SECRET_KEY is required in production")
        return _DEV_SECRET


_DEV_SECRET = secrets.token_urlsafe(48)  # dev only: tokens are invalidated on every restart
