"""Verified external identities and opaque, stable internal user identifiers."""

from dataclasses import dataclass, field
import os
import sqlite3
import threading
import uuid
from typing import FrozenSet, Protocol


@dataclass(frozen=True)
class VerifiedExternalIdentity:
    """Minimal claims accepted only after an identity verifier validates them."""

    issuer: str
    subject: str
    permissions: FrozenSet[str] = frozenset()


@dataclass(frozen=True)
class AuthenticatedUser:
    """Application identity; user_id is generated and owned by this backend."""

    user_id: str
    permissions: FrozenSet[str] = frozenset()
    auth_method: str = "oidc"
    issuer: str = field(default="", repr=False)
    subject: str = field(default="", repr=False)


class IdentityRegistry(Protocol):
    def get_or_create(self, identity: VerifiedExternalIdentity) -> str: ...


class SQLiteIdentityRegistry:
    """Map an OIDC (issuer, subject) pair to one opaque backend UUID.

    This creates a new identity-mapping database only when first used. It does
    not inspect or migrate legacy profile, memory, checkpoint, or approval data.
    """

    def __init__(self, db_path: str | None = None):
        default_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "identities.sqlite3")
        self.db_path = os.path.abspath(db_path or os.getenv("AGENTFORGE_IDENTITY_DB_PATH") or default_path)
        self._lock = threading.RLock()

    def get_or_create(self, identity: VerifiedExternalIdentity) -> str:
        issuer = str(identity.issuer or "").strip()
        subject = str(identity.subject or "").strip()
        if not issuer or not subject:
            raise ValueError("Verified identity requires issuer and subject claims.")
        parent = os.path.dirname(self.db_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with self._lock:
            conn = sqlite3.connect(self.db_path, timeout=10.0)
            try:
                conn.execute(
                    """CREATE TABLE IF NOT EXISTS oidc_identity_map (
                        issuer TEXT NOT NULL,
                        subject TEXT NOT NULL,
                        user_id TEXT NOT NULL UNIQUE,
                        created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                        PRIMARY KEY (issuer, subject)
                    )"""
                )
                conn.execute("BEGIN IMMEDIATE")
                row = conn.execute(
                    "SELECT user_id FROM oidc_identity_map WHERE issuer=? AND subject=?",
                    (issuer, subject),
                ).fetchone()
                if row:
                    user_id = str(row[0])
                else:
                    user_id = str(uuid.uuid4())
                    conn.execute(
                        "INSERT INTO oidc_identity_map (issuer, subject, user_id) VALUES (?, ?, ?)",
                        (issuer, subject, user_id),
                    )
                conn.commit()
                return user_id
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()
