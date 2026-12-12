"""
AgentForge AI - Security Audit Logger
Records structured security and tool-execution audit events without leaking
API keys, tokens, resume contents, or sensitive PII.
"""

from collections import deque
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
import json
import logging
import os
import re
import sys
import threading
from typing import Any, Deque, Dict, List, Optional


_SECRET_ENV_KEYS = (
    "GROQ_API_KEY",
    "TAVILY_API_KEY",
    "GOOGLE_API_KEY",
    "OPENAI_API_KEY",
    "LANGFUSE_SECRET_KEY",
    "MCP_AUTH_TOKEN",
)

_SECRET_PATTERNS = (
    re.compile(r"gsk_[A-Za-z0-9]{10,}"),
    re.compile(r"tvly-(?:dev-|prod-)?[A-Za-z0-9_-]{10,}"),
    re.compile(r"AIza[A-Za-z0-9_-]{15,}"),
    re.compile(r"sk-[A-Za-z0-9_-]{15,}"),
    re.compile(r"(?i)bearer\s+[A-Za-z0-9._-]{10,}"),
    re.compile(r"(?i)(api[_-]?key|secret|token|password)\s*[:=]\s*['\"]?[A-Za-z0-9._-]{8,}['\"]?"),
)


def redact_sensitive_text(text: Any) -> str:
    """Redact known environment secrets and credential-like patterns from text."""
    if text is None:
        return ""
    sanitized = str(text)

    # Redact literal configured secret values first
    for env_key in _SECRET_ENV_KEYS:
        val = os.getenv(env_key, "")
        if val and len(val) >= 8 and val in sanitized:
            sanitized = sanitized.replace(val, "[REDACTED_SECRET]")

    # Redact common token/API key patterns
    for pattern in _SECRET_PATTERNS:
        sanitized = pattern.sub("[REDACTED_SECRET]", sanitized)

    return sanitized


@dataclass
class SecurityAuditEvent:
    """Structured security audit event record."""
    timestamp: str
    request_id: str
    session_id: str
    agent_name: str
    tool_name: str
    authorization_result: str
    execution_status: str
    failure_category: Optional[str] = None
    duration_ms: Optional[float] = None
    details: Optional[str] = None
    user_id: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class SecurityAuditLogger:
    """
    Centralized structured security audit logger using Python's logging
    infrastructure with a bounded in-memory event ring buffer.
    """

    def __init__(self, max_buffer: int = 500):
        self._lock = threading.Lock()
        self._events: Deque[SecurityAuditEvent] = deque(maxlen=max_buffer)
        self._logger = logging.getLogger("agentforge.security.audit")
        self._logger.propagate = False
        if not self._logger.handlers:
            handler = logging.StreamHandler(sys.stderr)
            handler.setFormatter(logging.Formatter("[SECURITY-AUDIT] %(message)s"))
            self._logger.addHandler(handler)
        self._logger.setLevel(logging.INFO)

    def log_event(
        self,
        *,
        agent_name: str,
        tool_name: str,
        authorization_result: str,
        execution_status: str,
        request_id: Optional[str] = None,
        session_id: Optional[str] = None,
        failure_category: Optional[str] = None,
        duration_ms: Optional[float] = None,
        details: Optional[str] = None,
        user_id: Optional[str] = None,
    ) -> SecurityAuditEvent:
        """Record a sanitized audit event and emit structured JSON log."""
        safe_details = redact_sensitive_text(details)[:300] if details else None

        event = SecurityAuditEvent(
            timestamp=datetime.now(timezone.utc).isoformat(),
            request_id=redact_sensitive_text(request_id or "unknown")[:64],
            session_id=redact_sensitive_text(session_id or "default")[:64],
            agent_name=redact_sensitive_text(agent_name or "unknown")[:64],
            tool_name=redact_sensitive_text(tool_name or "unknown")[:64],
            authorization_result=authorization_result,
            execution_status=execution_status,
            failure_category=failure_category,
            duration_ms=round(duration_ms, 2) if duration_ms is not None else None,
            details=safe_details,
            user_id=redact_sensitive_text(user_id or "")[:64] or None,
        )

        with self._lock:
            self._events.append(event)

        payload_json = json.dumps(event.to_dict(), ensure_ascii=True)
        if authorization_result == "DENY" or execution_status not in ("SUCCESS",):
            self._logger.warning(payload_json)
        else:
            self._logger.info(payload_json)

        return event

    def get_recent_events(self, limit: int = 100) -> List[Dict[str, Any]]:
        """Return recent audit events for diagnostics and testing."""
        with self._lock:
            events_list = list(self._events)[-max(1, limit):]
        return [e.to_dict() for e in events_list]

    def clear_events(self) -> None:
        """Clear in-memory event buffer (useful for isolated tests)."""
        with self._lock:
            self._events.clear()


# Global singleton audit logger
audit_logger = SecurityAuditLogger()
