"""
AgentForge AI - Transactional SQLite Store for HITL Approvals (Phase 6)
Provides WAL-mode durable persistence, atomic compare-and-swap transitions,
immutable argument snapshots, and strict concurrency safety across restarts.
"""

from datetime import datetime, timezone
import json
import os
import sqlite3
import threading
from typing import Any, Dict, List, Optional

from approval.exceptions import (
    ApprovalExpiredError,
    ApprovalNotFoundError,
    ApprovalStateTransitionError,
)
from approval.schemas import ApprovalRequestRecord, ApprovalStatus, RiskLevel
from logging_config import get_logger
from security.audit_logger import redact_sensitive_text


logger = get_logger("approval.store")

_DEFAULT_DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
_DEFAULT_APPROVAL_DB = os.path.join(_DEFAULT_DATA_DIR, "approvals.db")

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS approval_requests (
    approval_id TEXT PRIMARY KEY,
    request_id TEXT NOT NULL,
    thread_id TEXT NOT NULL,
    action_name TEXT NOT NULL,
    action_description TEXT NOT NULL,
    action_arguments_json TEXT NOT NULL,
    owner_user_id TEXT,
    requester_id TEXT,
    created_at TEXT NOT NULL,
    expires_at TEXT NOT NULL,
    status TEXT NOT NULL,
    risk_level TEXT NOT NULL,
    argument_hash TEXT NOT NULL,
    execution_id TEXT,
    why_required TEXT NOT NULL,
    sanitized_preview_json TEXT NOT NULL,
    decision_by TEXT,
    decision_at TEXT,
    decision_reason TEXT,
    execution_result_summary TEXT,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_approval_status ON approval_requests(status);
CREATE INDEX IF NOT EXISTS idx_approval_thread_action ON approval_requests(thread_id, action_name, argument_hash);
"""


def get_approval_db_path() -> str:
    override = (os.getenv("HITL_APPROVAL_DB_PATH") or "").strip()
    if override:
        return os.path.abspath(override)
    return os.path.abspath(_DEFAULT_APPROVAL_DB)


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _parse_dt(raw: Optional[str]) -> Optional[datetime]:
    if not raw:
        return None
    dt = datetime.fromisoformat(raw)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt


class SQLiteApprovalStore:
    """Thread-safe transactional persistence store for approval lifecycle records."""

    def __init__(self, db_path: Optional[str] = None):
        self._lock = threading.RLock()
        self._explicit_db_path = os.path.abspath(db_path) if db_path else None
        self._active_db_path: Optional[str] = None
        self._conn: Optional[sqlite3.Connection] = None

    @property
    def db_path(self) -> str:
        return self._explicit_db_path or get_approval_db_path()

    def _get_conn(self) -> sqlite3.Connection:
        with self._lock:
            target = self.db_path
            if self._conn is not None and self._active_db_path == target:
                return self._conn

            self.close()
            parent = os.path.dirname(target)
            if parent:
                os.makedirs(parent, exist_ok=True)
            conn = sqlite3.connect(target, check_same_thread=False, timeout=30.0, isolation_level=None)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            conn.execute("PRAGMA busy_timeout=5000;")
            conn.executescript(_SCHEMA_SQL)
            columns = {str(row[1]) for row in conn.execute("PRAGMA table_info(approval_requests)").fetchall()}
            if "owner_user_id" not in columns:
                # Additive only: legacy rows remain NULL/unassigned and fail closed.
                conn.execute("ALTER TABLE approval_requests ADD COLUMN owner_user_id TEXT")
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_approval_owner_status ON approval_requests(owner_user_id, status)"
            )
            self._conn = conn
            self._active_db_path = target
            return conn

    def initialize(self, *, db_path: Optional[str] = None, force: bool = False) -> None:
        with self._lock:
            if db_path is not None:
                self._explicit_db_path = os.path.abspath(db_path)
            if force:
                self.close()
            _ = self._get_conn()

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                try:
                    self._conn.close()
                except Exception as exc:
                    logger.warning(f"Error closing approval SQLite store: {redact_sensitive_text(exc)}")
                finally:
                    self._conn = None
                    self._active_db_path = None

    @staticmethod
    def _row_to_record(row: sqlite3.Row) -> ApprovalRequestRecord:
        return ApprovalRequestRecord(
            approval_id=row["approval_id"],
            request_id=row["request_id"],
            thread_id=row["thread_id"],
            action_name=row["action_name"],
            action_description=row["action_description"],
            action_arguments=json.loads(row["action_arguments_json"]),
            owner_user_id=row["owner_user_id"],
            requester_id=row["requester_id"],
            created_at=_parse_dt(row["created_at"]),  # type: ignore[arg-type]
            expires_at=_parse_dt(row["expires_at"]),  # type: ignore[arg-type]
            status=ApprovalStatus(row["status"]),
            risk_level=RiskLevel(row["risk_level"]),
            argument_hash=row["argument_hash"],
            execution_id=row["execution_id"],
            why_required=row["why_required"],
            sanitized_preview=json.loads(row["sanitized_preview_json"]),
            decision_by=row["decision_by"],
            decision_at=_parse_dt(row["decision_at"]),
            decision_reason=row["decision_reason"],
            execution_result_summary=row["execution_result_summary"],
            updated_at=_parse_dt(row["updated_at"]),  # type: ignore[arg-type]
        )

    def create(self, record: ApprovalRequestRecord) -> ApprovalRequestRecord:
        with self._lock:
            conn = self._get_conn()
            conn.execute("BEGIN IMMEDIATE;")
            try:
                conn.execute(
                    """
                    INSERT INTO approval_requests (
                        approval_id, request_id, thread_id, action_name, action_description,
                        action_arguments_json, owner_user_id, requester_id, created_at, expires_at, status,
                        risk_level, argument_hash, execution_id, why_required, sanitized_preview_json,
                        decision_by, decision_at, decision_reason, execution_result_summary, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                    """,
                    (
                        record.approval_id,
                        record.request_id,
                        record.thread_id,
                        record.action_name,
                        record.action_description,
                        json.dumps(record.action_arguments, sort_keys=True, ensure_ascii=True, default=str),
                        record.owner_user_id,
                        record.requester_id,
                        record.created_at.isoformat(),
                        record.expires_at.isoformat(),
                        record.status.value,
                        record.risk_level.value,
                        record.argument_hash,
                        record.execution_id,
                        record.why_required,
                        json.dumps(record.sanitized_preview, ensure_ascii=True, default=str),
                        record.decision_by,
                        record.decision_at.isoformat() if record.decision_at else None,
                        record.decision_reason,
                        record.execution_result_summary,
                        record.updated_at.isoformat(),
                    ),
                )
                conn.execute("COMMIT;")
            except Exception:
                conn.execute("ROLLBACK;")
                raise
            return record

    def get(self, approval_id: str) -> Optional[ApprovalRequestRecord]:
        with self._lock:
            conn = self._get_conn()
            row = conn.execute(
                "SELECT * FROM approval_requests WHERE approval_id = ?;",
                (approval_id,),
            ).fetchone()
            return self._row_to_record(row) if row is not None else None

    def get_latest_for_thread_action(
        self,
        *,
        thread_id: str,
        action_name: str,
        argument_hash: str,
        owner_user_id: Optional[str] = None,
    ) -> Optional[ApprovalRequestRecord]:
        """Lookup existing approval record for idempotent LangGraph interrupt() replay."""
        with self._lock:
            conn = self._get_conn()
            row = conn.execute(
                """
                SELECT * FROM approval_requests
                WHERE thread_id = ? AND action_name = ? AND argument_hash = ?
                    AND owner_user_id IS ?
                ORDER BY created_at DESC LIMIT 1;
                """,
                (thread_id, action_name, argument_hash, owner_user_id),
            ).fetchone()
            return self._row_to_record(row) if row is not None else None

    def sweep_expired(
        self, *, now: Optional[datetime] = None, owner_user_id: Optional[str] = None
    ) -> List[ApprovalRequestRecord]:
        """Mark all overdue PENDING approvals EXPIRED inside an atomic transaction."""
        ref_now = now or _utc_now()
        expired_records: List[ApprovalRequestRecord] = []
        with self._lock:
            conn = self._get_conn()
            conn.execute("BEGIN IMMEDIATE;")
            try:
                if owner_user_id is None:
                    rows = conn.execute(
                        "SELECT * FROM approval_requests WHERE status = ?;",
                        (ApprovalStatus.PENDING.value,),
                    ).fetchall()
                else:
                    rows = conn.execute(
                        "SELECT * FROM approval_requests WHERE status=? AND owner_user_id=?;",
                        (ApprovalStatus.PENDING.value, owner_user_id),
                    ).fetchall()
                for row in rows:
                    rec = self._row_to_record(row)
                    if ref_now >= rec.expires_at:
                        conn.execute(
                            "UPDATE approval_requests SET status = ?, updated_at = ? WHERE approval_id = ? AND status = ?;",
                            (
                                ApprovalStatus.EXPIRED.value,
                                ref_now.isoformat(),
                                rec.approval_id,
                                ApprovalStatus.PENDING.value,
                            ),
                        )
                        expired_records.append(rec.model_copy(update={"status": ApprovalStatus.EXPIRED, "updated_at": ref_now}))
                conn.execute("COMMIT;")
            except Exception:
                conn.execute("ROLLBACK;")
                raise
        return expired_records

    def list_pending(
        self, *, thread_id: Optional[str] = None, owner_user_id: Optional[str] = None
    ) -> List[ApprovalRequestRecord]:
        self.sweep_expired(owner_user_id=owner_user_id)
        with self._lock:
            conn = self._get_conn()
            if thread_id and owner_user_id:
                rows = conn.execute(
                    "SELECT * FROM approval_requests WHERE status=? AND thread_id=? AND owner_user_id=? ORDER BY created_at DESC;",
                    (ApprovalStatus.PENDING.value, thread_id, owner_user_id),
                ).fetchall()
            elif thread_id:
                rows = conn.execute(
                    "SELECT * FROM approval_requests WHERE status = ? AND thread_id = ? ORDER BY created_at DESC;",
                    (ApprovalStatus.PENDING.value, thread_id),
                ).fetchall()
            elif owner_user_id:
                rows = conn.execute(
                    "SELECT * FROM approval_requests WHERE status=? AND owner_user_id=? ORDER BY created_at DESC;",
                    (ApprovalStatus.PENDING.value, owner_user_id),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM approval_requests WHERE status = ? ORDER BY created_at DESC;",
                    (ApprovalStatus.PENDING.value,),
                ).fetchall()
            return [self._row_to_record(r) for r in rows]

    def mark_expired_if_due(self, approval_id: str, *, now: Optional[datetime] = None) -> bool:
        ref_now = now or _utc_now()
        with self._lock:
            conn = self._get_conn()
            conn.execute("BEGIN IMMEDIATE;")
            try:
                row = conn.execute(
                    "SELECT status, expires_at FROM approval_requests WHERE approval_id = ?;",
                    (approval_id,),
                ).fetchone()
                if row is None:
                    conn.execute("COMMIT;")
                    return False
                exp_dt = _parse_dt(row["expires_at"])
                if row["status"] == ApprovalStatus.PENDING.value and exp_dt is not None and ref_now >= exp_dt:
                    conn.execute(
                        "UPDATE approval_requests SET status = ?, updated_at = ? WHERE approval_id = ? AND status = ?;",
                        (
                            ApprovalStatus.EXPIRED.value,
                            ref_now.isoformat(),
                            approval_id,
                            ApprovalStatus.PENDING.value,
                        ),
                    )
                    conn.execute("COMMIT;")
                    return True
                conn.execute("COMMIT;")
                return row["status"] == ApprovalStatus.EXPIRED.value
            except Exception:
                conn.execute("ROLLBACK;")
                raise

    def transition_pending_decision(
        self,
        *,
        approval_id: str,
        target_status: ApprovalStatus,
        decision_by: Optional[str],
        decision_reason: Optional[str],
        expected_owner_user_id: Optional[str] = None,
        now: Optional[datetime] = None,
    ) -> ApprovalRequestRecord:
        """
        Atomically transition PENDING -> APPROVED or PENDING -> REJECTED.
        Rejects expired, missing, or already-transitioned approvals atomically.
        """
        if target_status not in (ApprovalStatus.APPROVED, ApprovalStatus.REJECTED):
            raise ValueError("target_status must be APPROVED or REJECTED.")

        ref_now = now or _utc_now()
        with self._lock:
            conn = self._get_conn()
            conn.execute("BEGIN IMMEDIATE;")
            try:
                row = conn.execute(
                    "SELECT * FROM approval_requests WHERE approval_id = ?;",
                    (approval_id,),
                ).fetchone()
                if row is None:
                    conn.execute("COMMIT;")
                    raise ApprovalNotFoundError(approval_id)

                if expected_owner_user_id is not None and row["owner_user_id"] != expected_owner_user_id:
                    conn.execute("COMMIT;")
                    raise ApprovalNotFoundError(approval_id)

                rec = self._row_to_record(row)
                if rec.status == ApprovalStatus.EXPIRED:
                    conn.execute("COMMIT;")
                    raise ApprovalExpiredError(approval_id)

                if rec.status == ApprovalStatus.PENDING and ref_now >= rec.expires_at:
                    conn.execute(
                        "UPDATE approval_requests SET status = ?, updated_at = ? WHERE approval_id = ? AND status = ?;",
                        (
                            ApprovalStatus.EXPIRED.value,
                            ref_now.isoformat(),
                            approval_id,
                            ApprovalStatus.PENDING.value,
                        ),
                    )
                    conn.execute("COMMIT;")
                    raise ApprovalExpiredError(approval_id)

                if rec.status != ApprovalStatus.PENDING:
                    conn.execute("COMMIT;")
                    raise ApprovalStateTransitionError(
                        f"Approval '{approval_id}' cannot transition to {target_status.value} because current status is {rec.status.value}."
                    )

                cur = conn.execute(
                    """
                    UPDATE approval_requests
                    SET status = ?, decision_by = ?, decision_at = ?, decision_reason = ?, updated_at = ?
                    WHERE approval_id = ? AND status = ?
                      AND (? IS NULL OR owner_user_id = ?);
                    """,
                    (
                        target_status.value,
                        decision_by,
                        ref_now.isoformat(),
                        decision_reason,
                        ref_now.isoformat(),
                        approval_id,
                        ApprovalStatus.PENDING.value,
                        expected_owner_user_id,
                        expected_owner_user_id,
                    ),
                )
                if cur.rowcount != 1:
                    conn.execute("ROLLBACK;")
                    raise ApprovalStateTransitionError(
                        f"Concurrent modification detected on approval '{approval_id}'."
                    )
                updated_row = conn.execute(
                    "SELECT * FROM approval_requests WHERE approval_id = ?;",
                    (approval_id,),
                ).fetchone()
                conn.execute("COMMIT;")
                return self._row_to_record(updated_row)
            except Exception:
                try:
                    conn.execute("ROLLBACK;")
                except sqlite3.Error:
                    pass
                raise

    def claim_execution(
        self,
        *,
        approval_id: str,
        thread_id: str,
        expected_hash: str,
        execution_id: str,
        expected_owner_user_id: Optional[str] = None,
        now: Optional[datetime] = None,
    ) -> ApprovalRequestRecord:
        """
        Atomically claim execution right before running side effect:
        APPROVED -> EXECUTING, bound strictly to thread_id and argument_hash.
        """
        ref_now = now or _utc_now()
        with self._lock:
            conn = self._get_conn()
            conn.execute("BEGIN IMMEDIATE;")
            try:
                row = conn.execute(
                    "SELECT * FROM approval_requests WHERE approval_id = ?;",
                    (approval_id,),
                ).fetchone()
                if row is None:
                    conn.execute("COMMIT;")
                    raise ApprovalNotFoundError(approval_id)

                rec = self._row_to_record(row)
                if expected_owner_user_id is not None and rec.owner_user_id != expected_owner_user_id:
                    conn.execute("COMMIT;")
                    raise ApprovalNotFoundError(approval_id)
                if rec.status == ApprovalStatus.EXPIRED or (
                    rec.status in (ApprovalStatus.PENDING, ApprovalStatus.APPROVED) and ref_now >= rec.expires_at
                ):
                    conn.execute(
                        "UPDATE approval_requests SET status = ?, updated_at = ? WHERE approval_id = ?;",
                        (ApprovalStatus.EXPIRED.value, ref_now.isoformat(), approval_id),
                    )
                    conn.execute("COMMIT;")
                    raise ApprovalExpiredError(approval_id)

                if rec.status != ApprovalStatus.APPROVED:
                    conn.execute("COMMIT;")
                    raise ApprovalStateTransitionError(
                        f"Approval '{approval_id}' is in status {rec.status.value} and cannot execute."
                    )

                cur = conn.execute(
                    """
                    UPDATE approval_requests
                    SET status = ?, execution_id = ?, updated_at = ?
                    WHERE approval_id = ? AND status = ? AND thread_id = ? AND argument_hash = ?
                      AND (? IS NULL OR owner_user_id = ?);
                    """,
                    (
                        ApprovalStatus.EXECUTING.value,
                        execution_id,
                        ref_now.isoformat(),
                        approval_id,
                        ApprovalStatus.APPROVED.value,
                        thread_id,
                        expected_hash,
                        expected_owner_user_id,
                        expected_owner_user_id,
                    ),
                )
                if cur.rowcount != 1:
                    conn.execute("ROLLBACK;")
                    raise ApprovalStateTransitionError(
                        f"Failed to claim single-use execution lock for approval '{approval_id}'."
                    )
                updated = conn.execute(
                    "SELECT * FROM approval_requests WHERE approval_id = ?;",
                    (approval_id,),
                ).fetchone()
                conn.execute("COMMIT;")
                return self._row_to_record(updated)
            except Exception:
                try:
                    conn.execute("ROLLBACK;")
                except sqlite3.Error:
                    pass
                raise

    def complete_execution(
        self,
        *,
        approval_id: str,
        execution_id: str,
        final_status: ApprovalStatus,
        result_summary: str,
        now: Optional[datetime] = None,
    ) -> ApprovalRequestRecord:
        if final_status not in (ApprovalStatus.EXECUTED, ApprovalStatus.EXECUTION_FAILED):
            raise ValueError("final_status must be EXECUTED or EXECUTION_FAILED.")

        ref_now = now or _utc_now()
        with self._lock:
            conn = self._get_conn()
            conn.execute("BEGIN IMMEDIATE;")
            try:
                cur = conn.execute(
                    """
                    UPDATE approval_requests
                    SET status = ?, execution_result_summary = ?, updated_at = ?
                    WHERE approval_id = ? AND status = ? AND execution_id = ?;
                    """,
                    (
                        final_status.value,
                        redact_sensitive_text(result_summary)[:500],
                        ref_now.isoformat(),
                        approval_id,
                        ApprovalStatus.EXECUTING.value,
                        execution_id,
                    ),
                )
                if cur.rowcount != 1:
                    conn.execute("ROLLBACK;")
                    raise ApprovalStateTransitionError(
                        f"Cannot finalize execution for approval '{approval_id}' (invalid execution lock)."
                    )
                updated = conn.execute(
                    "SELECT * FROM approval_requests WHERE approval_id = ?;",
                    (approval_id,),
                ).fetchone()
                conn.execute("COMMIT;")
                return self._row_to_record(updated)
            except Exception:
                try:
                    conn.execute("ROLLBACK;")
                except sqlite3.Error:
                    pass
                raise


approval_store = SQLiteApprovalStore()
