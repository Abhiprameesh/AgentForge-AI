"""
AgentForge AI - Persistent LangGraph SQLite Checkpointing Manager (Phase 6)
Provides durable WAL-enabled SQLite checkpointing using the official
`langgraph-checkpoint-sqlite` SqliteSaver without falling back to MemorySaver.
"""

import os
import hmac
import secrets
import sqlite3
import threading
from typing import Optional

from langgraph.checkpoint.sqlite import SqliteSaver

from logging_config import get_logger
from security.audit_logger import redact_sensitive_text


logger = get_logger("checkpointing")


class ThreadOwnershipError(PermissionError):
    """A LangGraph thread is unowned or belongs to a different user."""

_DEFAULT_DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
_DEFAULT_CHECKPOINT_DB = os.path.join(_DEFAULT_DATA_DIR, "checkpoints.db")


def get_checkpoint_db_path() -> str:
    """Resolve configurable SQLite checkpoint database path cleanly."""
    override = (os.getenv("LANGGRAPH_CHECKPOINT_DB_PATH") or "").strip()
    if override:
        return os.path.abspath(override)
    return os.path.abspath(_DEFAULT_CHECKPOINT_DB)


def generate_thread_id() -> str:
    """
    Generate a cryptographically random server-side workflow thread identifier.
    Never derives identity or trust from client-supplied session_id values.
    """
    return f"thr_{secrets.token_hex(12)}"


class CheckpointManager:
    """Thread-safe lifecycle manager for persistent SQLite LangGraph checkpoints."""

    def __init__(self, db_path: Optional[str] = None):
        self._lock = threading.RLock()
        self._explicit_db_path = os.path.abspath(db_path) if db_path else None
        self._active_db_path: Optional[str] = None
        self._conn: Optional[sqlite3.Connection] = None
        self._saver: Optional[SqliteSaver] = None

    @property
    def db_path(self) -> str:
        return self._explicit_db_path or get_checkpoint_db_path()

    def _open_connection(self, path: str) -> sqlite3.Connection:
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        conn = sqlite3.connect(path, check_same_thread=False, timeout=30.0)
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA busy_timeout=5000;")
        conn.execute("PRAGMA foreign_keys=ON;")
        conn.commit()
        return conn

    def initialize(self, *, db_path: Optional[str] = None, force: bool = False) -> SqliteSaver:
        """Open or reuse persistent SQLite connection with WAL mode and run setup."""
        with self._lock:
            if db_path is not None:
                self._explicit_db_path = os.path.abspath(db_path)
            target_path = self.db_path

            if self._saver is not None and not force and self._active_db_path == target_path:
                return self._saver

            self.close()
            try:
                conn = self._open_connection(target_path)
                saver = SqliteSaver(conn)
                saver.setup()
                # Additive ownership table in the checkpoint DB. Existing checkpoint
                # rows remain untouched and ownerless legacy threads fail closed.
                conn.execute(
                    """CREATE TABLE IF NOT EXISTS agentforge_thread_owners (
                        thread_id TEXT PRIMARY KEY,
                        owner_user_id TEXT NOT NULL,
                        created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                    )"""
                )
                conn.commit()
                self._conn = conn
                self._saver = saver
                self._active_db_path = target_path
                logger.info(
                    "Initialized persistent LangGraph SqliteSaver checkpoint store.",
                    extra={"operation": "checkpoint_init", "status": "ok"},
                )
                return saver
            except Exception as exc:
                logger.error(
                    f"Failed initializing persistent SqliteSaver: {redact_sensitive_text(exc)}",
                    extra={"failure_category": "checkpoint_init_error"},
                )
                raise

    def get_checkpointer(self) -> SqliteSaver:
        """Return active SqliteSaver instance, initializing lazily if needed."""
        with self._lock:
            target_path = self.db_path
            if self._saver is None or self._active_db_path != target_path:
                return self.initialize(db_path=target_path)
            return self._saver

    def get_wal_mode(self) -> str:
        """Inspect active SQLite journal mode for verification."""
        with self._lock:
            self.get_checkpointer()
            if self._conn is None:
                return "unknown"
            row = self._conn.execute("PRAGMA journal_mode;").fetchone()
            return str(row[0]) if row else "unknown"

    def register_thread_owner(self, thread_id: str, user_id: str) -> None:
        """Atomically bind a new thread to its verified owner; never reassign."""
        if not thread_id or not user_id:
            raise ThreadOwnershipError("Thread ownership requires a thread and verified user ID.")
        with self._lock:
            conn = self._conn
            if conn is None:
                self.get_checkpointer()
                conn = self._conn
            if conn is None:
                raise RuntimeError("Checkpoint database is unavailable.")
            conn.execute("BEGIN IMMEDIATE")
            try:
                row = conn.execute(
                    "SELECT owner_user_id FROM agentforge_thread_owners WHERE thread_id=?",
                    (str(thread_id),),
                ).fetchone()
                if row is None:
                    conn.execute(
                        "INSERT INTO agentforge_thread_owners(thread_id, owner_user_id) VALUES (?, ?)",
                        (str(thread_id), str(user_id)),
                    )
                elif not hmac.compare_digest(str(row[0]), str(user_id)):
                    raise ThreadOwnershipError("Thread is already owned by another user.")
                conn.commit()
            except Exception:
                conn.rollback()
                raise

    def assert_thread_owner(self, thread_id: str, user_id: str) -> None:
        """Fail closed for unowned or cross-user checkpoint identifiers."""
        with self._lock:
            conn = self._conn
            if conn is None:
                self.get_checkpointer()
                conn = self._conn
            if conn is None:
                raise RuntimeError("Checkpoint database is unavailable.")
            row = conn.execute(
                "SELECT owner_user_id FROM agentforge_thread_owners WHERE thread_id=?",
                (str(thread_id or ""),),
            ).fetchone()
            if row is None or not hmac.compare_digest(str(row[0]), str(user_id or "")):
                raise ThreadOwnershipError("Thread is unowned or belongs to another user.")

    def close(self) -> None:
        """Safely flush and close the SQLite checkpoint connection."""
        with self._lock:
            if self._conn is not None:
                try:
                    self._conn.commit()
                    self._conn.close()
                except Exception as exc:
                    logger.warning(
                        f"Error closing checkpoint SQLite connection: {redact_sensitive_text(exc)}",
                        extra={"failure_category": "checkpoint_close_error"},
                    )
                finally:
                    self._conn = None
                    self._saver = None
                    self._active_db_path = None


checkpoint_manager = CheckpointManager()
