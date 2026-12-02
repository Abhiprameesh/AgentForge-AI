"""
AgentForge AI - Centralized Structured JSON Logging
Replaces unstructured stdout/stderr print calls with standard Python JSON logging
enriched with active Langfuse/request correlation fields and strict secret/PII redaction.
"""

from datetime import datetime, timezone
import json
import logging
import os
import sys
from typing import Any, Dict, Optional

from security.audit_logger import redact_sensitive_text


_SENSITIVE_EXTRA_KEYS = {
    "resume_text",
    "raw_pdf",
    "audio_data",
    "audio_response",
    "audio_response_b64",
    "profile_data",
    "user_profile",
    "api_key",
    "secret",
    "secret_key",
    "password",
    "token",
    "authorization",
}

_CORRELATION_FIELDS = (
    "request_id",
    "session_id",
    "agent_name",
    "tool_name",
    "retry_attempt",
    "failure_category",
    "duration_ms",
    "provider",
    "breaker_state",
)


class StructuredJsonFormatter(logging.Formatter):
    """Formats log records as single-line sanitized JSON objects."""

    def format(self, record: logging.LogRecord) -> str:
        # Resolve active request correlation safely without creating circular dependencies
        ctx_request_id = None
        ctx_session_id = None
        ctx_agent_name = None
        try:
            from observability.tracing import get_current_trace_context

            ctx = get_current_trace_context()
            if ctx is not None:
                ctx_request_id = ctx.request_id
                ctx_session_id = ctx.session_id
                if ctx.selected_agent and ctx.selected_agent != "Unknown":
                    ctx_agent_name = ctx.selected_agent
        except Exception:
            pass

        payload: Dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": redact_sensitive_text(record.getMessage())[:1000],
            "request_id": getattr(record, "request_id", None) or ctx_request_id,
            "session_id": getattr(record, "session_id", None) or ctx_session_id,
            "agent_name": getattr(record, "agent_name", None) or ctx_agent_name,
            "tool_name": getattr(record, "tool_name", None),
            "retry_attempt": getattr(record, "retry_attempt", None),
            "failure_category": getattr(record, "failure_category", None),
            "duration_ms": getattr(record, "duration_ms", None),
        }

        # Include optional extra resilience fields if provided and non-sensitive
        for opt_key in ("provider", "breaker_state", "from_state", "to_state", "fallback_provider", "timeout_seconds"):
            val = getattr(record, opt_key, None)
            if val is not None:
                payload[opt_key] = redact_sensitive_text(val) if isinstance(val, str) else val

        # Remove None keys for clean log lines while preserving core correlation fields
        cleaned: Dict[str, Any] = {}
        for k, v in payload.items():
            if k.lower() in _SENSITIVE_EXTRA_KEYS:
                continue
            if v is not None or k in ("timestamp", "level", "logger", "message"):
                cleaned[k] = redact_sensitive_text(v)[:300] if isinstance(v, str) and k != "message" else v

        return json.dumps(cleaned, ensure_ascii=True)


def configure_logging(level: Optional[str] = None) -> logging.Logger:
    """Configure centralized stderr JSON logging for AgentForge AI."""
    log_level_name = (level or os.getenv("LOG_LEVEL", "INFO")).strip().upper()
    log_level = getattr(logging, log_level_name, logging.INFO)

    root_pkg_logger = logging.getLogger("agentforge")
    root_pkg_logger.setLevel(log_level)
    root_pkg_logger.propagate = False

    if not root_pkg_logger.handlers:
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(StructuredJsonFormatter())
        root_pkg_logger.addHandler(handler)
    else:
        for h in root_pkg_logger.handlers:
            h.setFormatter(StructuredJsonFormatter())

    return root_pkg_logger


def get_logger(name: str) -> logging.Logger:
    """Return a child logger under the centralized 'agentforge' hierarchy."""
    configure_logging()
    full_name = name if name.startswith("agentforge") else f"agentforge.{name}"
    child = logging.getLogger(full_name)
    # Child loggers propagate once to 'agentforge' handler (prevents duplicate log lines)
    child.handlers.clear()
    child.propagate = True
    return child
