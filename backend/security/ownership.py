"""Persistent ownership records for sessions, threads and user documents.

This store is separate from legacy user data and uses immutable owner bindings.
Unknown or conflicting bindings fail closed. Tests inject an isolated database.
"""

import hmac
import os
import sqlite3
import threading
import uuid
from contextlib import contextmanager
from pathlib import Path

from fastapi import HTTPException, status


def validate_owner_id(value: str) -> str:
    try:
        return str(uuid.UUID(str(value)))
    except (ValueError, TypeError, AttributeError) as exc:
        raise ValueError("Verified internal user ID is required.") from exc


def get_ownership_db_path() -> str:
    configured = os.getenv("AGENTFORGE_OWNERSHIP_DB_PATH")
    default = Path(__file__).resolve().parents[1] / "data" / "ownership.sqlite3"
    return os.path.abspath(configured or default)


class RequestOwnershipRegistry:
    """SQLite-backed, cross-process owner registry; owner bindings are immutable."""

    def __init__(self, db_path: str | os.PathLike[str] | None = None):
        self.db_path = os.path.abspath(os.fspath(db_path or get_ownership_db_path()))
        self._lock = threading.RLock()

    def _connect(self):
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        conn = sqlite3.connect(self.db_path, timeout=15.0, isolation_level=None)
        conn.execute("PRAGMA busy_timeout=10000")
        conn.execute("PRAGMA journal_mode=WAL")
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS session_owners (
                session_id TEXT PRIMARY KEY,
                owner_user_id TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );
            CREATE TABLE IF NOT EXISTS thread_owners (
                thread_id TEXT PRIMARY KEY,
                owner_user_id TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );
            CREATE TABLE IF NOT EXISTS document_owners (
                document_id TEXT PRIMARY KEY,
                owner_user_id TEXT NOT NULL,
                storage_name TEXT NOT NULL UNIQUE,
                original_name TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );
            """
        )
        return conn

    @contextmanager
    def _connection(self):
        conn = self._connect()
        try:
            yield conn
            if conn.in_transaction:
                conn.commit()
        except Exception:
            if conn.in_transaction:
                conn.rollback()
            raise
        finally:
            conn.close()

    @staticmethod
    def _assert_binding(conn, table: str, key_name: str, key: str, owner: str) -> None:
        row = conn.execute(
            f"SELECT owner_user_id FROM {table} WHERE {key_name}=?", (key,)
        ).fetchone()
        if row is None or not hmac.compare_digest(str(row[0]), owner):
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Resource not found.")

    def establish_session(self, user_id: str, requested_session_id: str | None = None) -> str:
        owner = validate_owner_id(user_id)
        with self._lock, self._connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            if requested_session_id is None or not str(requested_session_id).strip():
                session_id = str(uuid.uuid4())
                conn.execute(
                    "INSERT INTO session_owners(session_id, owner_user_id) VALUES (?, ?)",
                    (session_id, owner),
                )
                return session_id
            session_id = str(requested_session_id).strip()
            if len(session_id) > 128 or any(ord(char) < 33 for char in session_id):
                raise HTTPException(status_code=400, detail="Invalid session identifier.")
            self._assert_binding(conn, "session_owners", "session_id", session_id, owner)
            return session_id

    def register_thread(self, thread_id: str, user_id: str) -> None:
        owner = validate_owner_id(user_id)
        thread = str(thread_id or "").strip()
        if not thread or len(thread) > 128:
            raise ValueError("Valid server-generated thread ID is required.")
        with self._lock, self._connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute("SELECT owner_user_id FROM thread_owners WHERE thread_id=?", (thread,)).fetchone()
            if row is None:
                conn.execute("INSERT INTO thread_owners(thread_id, owner_user_id) VALUES (?, ?)", (thread, owner))
            elif not hmac.compare_digest(str(row[0]), owner):
                raise ValueError("Thread is already bound to a different owner.")

    def assert_thread_owner(self, thread_id: str, user_id: str) -> None:
        owner = validate_owner_id(user_id)
        with self._lock, self._connection() as conn:
            self._assert_binding(conn, "thread_owners", "thread_id", str(thread_id or ""), owner)

    def owned_thread_ids(self, user_id: str) -> set[str]:
        owner = validate_owner_id(user_id)
        with self._lock, self._connection() as conn:
            rows = conn.execute("SELECT thread_id FROM thread_owners WHERE owner_user_id=?", (owner,)).fetchall()
            return {str(row[0]) for row in rows}

    def register_document(self, document_id: str, user_id: str, storage_name: str, original_name: str) -> None:
        owner = validate_owner_id(user_id)
        with self._lock, self._connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute(
                "INSERT INTO document_owners(document_id, owner_user_id, storage_name, original_name) VALUES (?, ?, ?, ?)",
                (document_id, owner, storage_name, original_name[:255]),
            )

    def resolve_document(self, document_id: str, user_id: str) -> str:
        owner = validate_owner_id(user_id)
        with self._lock, self._connection() as conn:
            row = conn.execute(
                "SELECT storage_name FROM document_owners WHERE document_id=? AND owner_user_id=?",
                (str(document_id), owner),
            ).fetchone()
        if row is None:
            raise HTTPException(status_code=404, detail="Document not found.")
        return str(row[0])

    def delete_document_record(self, document_id: str, user_id: str) -> str:
        owner = validate_owner_id(user_id)
        with self._lock, self._connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT storage_name FROM document_owners WHERE document_id=? AND owner_user_id=?",
                (str(document_id), owner),
            ).fetchone()
            if row is None:
                raise HTTPException(status_code=404, detail="Document not found.")
            conn.execute("DELETE FROM document_owners WHERE document_id=? AND owner_user_id=?", (str(document_id), owner))
            return str(row[0])

    def list_document_ids(self, user_id: str) -> list[str]:
        owner = validate_owner_id(user_id)
        with self._lock, self._connection() as conn:
            rows = conn.execute(
                "SELECT document_id FROM document_owners WHERE owner_user_id=?", (owner,)
            ).fetchall()
            return [str(row[0]) for row in rows]


def get_ownership_registry(app) -> RequestOwnershipRegistry:
    registry = getattr(app.state, "request_ownership", None)
    if registry is None:
        registry = RequestOwnershipRegistry()
        app.state.request_ownership = registry
    return registry
