"""
AgentForge AI - HITL Approval Audit Logger & Telemetry Bridge (Phase 6)
Emits structured sanitized approval audit logs and optional Langfuse spans
without exposing sensitive action arguments, resume content, secrets, or CoT.
"""

from collections import deque
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import os
import threading
from typing import Any, Deque, Dict, List, Optional

from logging_config import get_logger
from observability.tracing import get_current_trace_context
from security.audit_logger import redact_sensitive_text


logger = get_logger("approval.audit")

APPROVAL_EVENT_TYPES = {
    "approval_requested",
    "approval_pending",
    "approval_approved",
    "approval_rejected",
    "approval_expired",
    "approval_execution_started",
    "approval_execution_completed",
    "approval_execution_failed",
    "approval_tampering_detected",
    "approval_duplicate_attempt",
}


def _audit_enabled() -> bool:
    raw = os.getenv("HITL_AUDIT_LOG_ENABLED", "true").strip().lower()
    return raw in ("1", "true", "yes", "on")


@dataclass
class ApprovalAuditEvent:
    """Structured metadata-only approval lifecycle event."""

    timestamp: str
    event_type: str
    request_id: str
    approval_id: str
    thread_id: str
    action_name: str
    risk_level: str
    decision: Optional[str] = None
    execution_status: Optional[str] = None
    execution_id: Optional[str] = None
    duration_ms: Optional[float] = None
    details: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class ApprovalAuditLogger:
    """Thread-safe ring buffer + structured JSON logger + Langfuse fail-open bridge."""

    def __init__(self, max_events: int = 500):
        self._lock = threading.RLock()
        self._events: Deque[ApprovalAuditEvent] = deque(maxlen=max_events)

    def record_event(
        self,
        *,
        event_type: str,
        request_id: str,
        approval_id: str,
        thread_id: str,
        action_name: str,
        risk_level: str,
        decision: Optional[str] = None,
        execution_status: Optional[str] = None,
        execution_id: Optional[str] = None,
        duration_ms: Optional[float] = None,
        details: Optional[str] = None,
    ) -> Optional[ApprovalAuditEvent]:
        if not _audit_enabled():
            return None

        safe_details = redact_sensitive_text(details)[:250] if details else None
        ev = ApprovalAuditEvent(
            timestamp=datetime.now(timezone.utc).isoformat(),
            event_type=str(event_type or "approval_event")[:64],
            request_id=redact_sensitive_text(request_id or "unknown")[:64],
            approval_id=redact_sensitive_text(approval_id or "unknown")[:64],
            thread_id=redact_sensitive_text(thread_id or "unknown")[:128],
            action_name=redact_sensitive_text(action_name or "unknown")[:64],
            risk_level=str(risk_level or "HIGH")[:16],
            decision=str(decision)[:32] if decision else None,
            execution_status=str(execution_status)[:32] if execution_status else None,
            execution_id=str(execution_id)[:64] if execution_id else None,
            duration_ms=round(float(duration_ms), 2) if duration_ms is not None else None,
            details=safe_details,
        )

        with self._lock:
            self._events.append(ev)

        log_level = (
            logger.warning
            if ev.event_type
            in (
                "approval_rejected",
                "approval_expired",
                "approval_execution_failed",
                "approval_tampering_detected",
                "approval_duplicate_attempt",
            )
            else logger.info
        )
        log_level(
            json.dumps(ev.to_dict(), ensure_ascii=True),
            extra={
                "request_id": ev.request_id,
                "operation": ev.event_type,
                "status": ev.execution_status or ev.decision,
                "duration_ms": ev.duration_ms,
            },
        )

        # Fail-open Langfuse telemetry hook
        trace_ctx = get_current_trace_context()
        if trace_ctx is not None and hasattr(trace_ctx, "record_approval_event"):
            try:
                trace_ctx.record_approval_event(ev.to_dict())
            except Exception:
                pass

        return ev

    def get_events(self, *, approval_id: Optional[str] = None, limit: int = 100) -> List[Dict[str, Any]]:
        with self._lock:
            items = [e.to_dict() for e in self._events]
        if approval_id:
            items = [e for e in items if e.get("approval_id") == approval_id]
        return items[-max(1, limit):]

    def clear(self) -> None:
        with self._lock:
            self._events.clear()


approval_audit_logger = ApprovalAuditLogger()
