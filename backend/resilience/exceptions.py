"""
AgentForge AI - Resilience Exception Hierarchy & Error Classification
Distinguishes retryable transient faults (429, 5xx, network/timeout) from
non-retryable errors (validation, security denials, invalid credentials, 4xx).
"""

import asyncio
import re
from typing import Optional

from pydantic import ValidationError

from security.validators import FilesystemSecurityError


RETRYABLE_HTTP_STATUS_CODES = {408, 429, 500, 502, 503, 504}
NON_RETRYABLE_HTTP_STATUS_CODES = {400, 401, 403, 404, 422}

_STATUS_IN_MSG_RE = re.compile(r"\b(?:status(?:_code)?|error|http)\s*[:=(]?\s*(\d{3})\b", re.IGNORECASE)
_TRY_AGAIN_RE = re.compile(r"try\s+again\s+in\s+(\d+(?:\.\d+)?)\s*(ms|s|sec|seconds?)?\b", re.IGNORECASE)


class ResilienceError(Exception):
    """Base exception for resilience-layer controls."""

    def __init__(
        self,
        message: str,
        *,
        failure_category: str = "resilience_error",
        retryable: bool = False,
        provider: Optional[str] = None,
        status_code: Optional[int] = None,
        retry_after: Optional[float] = None,
    ):
        super().__init__(message)
        self.failure_category = failure_category
        self.retryable = retryable
        self.provider = provider
        self.status_code = status_code
        self.retry_after = retry_after


class RetryableError(ResilienceError):
    """Transient failure eligible for bounded Tenacity retry."""

    def __init__(self, message: str, **kwargs):
        kwargs.setdefault("retryable", True)
        kwargs.setdefault("failure_category", "transient_upstream_error")
        super().__init__(message, **kwargs)


class NonRetryableError(ResilienceError):
    """Permanent or policy-denied error that must fail fast without retrying."""

    def __init__(self, message: str, **kwargs):
        kwargs["retryable"] = False
        kwargs.setdefault("failure_category", "non_retryable_error")
        super().__init__(message, **kwargs)


class OperationTimeoutError(ResilienceError):
    """Raised when an operation exceeds its configured deadline."""

    def __init__(self, message: str, *, operation: str = "operation", timeout_seconds: float = 0.0, **kwargs):
        kwargs.setdefault("failure_category", "operation_timeout")
        kwargs.setdefault("retryable", True)
        super().__init__(message, **kwargs)
        self.operation = operation
        self.timeout_seconds = timeout_seconds


class CircuitBreakerOpenError(ResilienceError):
    """Raised immediately when a service's circuit breaker is OPEN."""

    def __init__(self, service_name: str, retry_after_seconds: float = 0.0):
        super().__init__(
            f"Circuit breaker for '{service_name}' is OPEN. Retry after {retry_after_seconds:.1f}s.",
            failure_category="circuit_breaker_open",
            retryable=False,
            provider=service_name,
            retry_after=retry_after_seconds,
        )
        self.service_name = service_name
        self.retry_after_seconds = retry_after_seconds


class ProviderFallbackExhaustedError(ResilienceError):
    """Raised when primary and configured fallback providers both fail."""

    def __init__(self, message: str, *, provider: Optional[str] = None):
        super().__init__(
            message,
            failure_category="all_providers_failed",
            retryable=False,
            provider=provider,
        )


class RAGRetrievalError(ResilienceError):
    """Raised on ChromaDB/embedding failures to distinguish outages from empty matches."""

    def __init__(self, message: str, *, retryable: bool = True):
        super().__init__(
            message,
            failure_category="rag_retrieval_error",
            retryable=retryable,
            provider="chromadb",
        )


def extract_status_code(exc: BaseException) -> Optional[int]:
    """Extract HTTP status code from SDK exceptions or response objects."""
    direct = getattr(exc, "status_code", None)
    if isinstance(direct, int):
        return direct
    resp = getattr(exc, "response", None)
    if resp is not None:
        resp_code = getattr(resp, "status_code", None)
        if isinstance(resp_code, int):
            return resp_code
    match = _STATUS_IN_MSG_RE.search(str(exc))
    if match:
        try:
            return int(match.group(1))
        except ValueError:
            pass
    return None


def extract_retry_after_seconds(exc: BaseException, *, max_cap: float = 30.0) -> Optional[float]:
    """Extract numeric HTTP Retry-After header when provided by upstream APIs (e.g. HTTP 429)."""
    explicit = getattr(exc, "retry_after", None)
    if isinstance(explicit, (int, float)) and not isinstance(explicit, bool):
        return min(max(0.0, float(explicit)), max_cap)

    headers = getattr(exc, "headers", None)
    if headers is None:
        resp = getattr(exc, "response", None)
        headers = getattr(resp, "headers", None) if resp is not None else None

    if headers and hasattr(headers, "get"):
        raw = headers.get("Retry-After") or headers.get("retry-after")
        if raw is not None:
            try:
                return min(max(0.0, float(str(raw).strip())), max_cap)
            except ValueError:
                pass
        # Optional provider rate-limit reset header fallback (e.g., Groq x-ratelimit-reset-tokens: '4.2s' or '350ms')
        reset_raw = headers.get("x-ratelimit-reset-tokens") or headers.get("x-ratelimit-reset-requests")
        if reset_raw is not None:
            m = re.match(r"^\s*(\d+(?:\.\d+)?)\s*(ms|s)?\s*$", str(reset_raw), re.IGNORECASE)
            if m:
                val = float(m.group(1))
                if (m.group(2) or "s").lower() == "ms":
                    val /= 1000.0
                return min(max(0.0, val), max_cap)

    msg_match = _TRY_AGAIN_RE.search(str(exc))
    if msg_match:
        try:
            val = float(msg_match.group(1))
            unit = (msg_match.group(2) or "s").lower()
            if unit == "ms":
                val /= 1000.0
            return min(max(0.0, val), max_cap)
        except ValueError:
            pass
    return None


def is_retryable_exception(exc: BaseException) -> bool:
    """
    Determine whether an exception represents a transient fault safe to retry.
    Security denials, validation errors, and 4xx client/auth errors NEVER retry.
    """
    if isinstance(exc, CircuitBreakerOpenError):
        return False
    if isinstance(exc, NonRetryableError):
        return False
    if isinstance(exc, ResilienceError):
        return bool(exc.retryable)

    # Strictly non-retryable local/security/validation errors
    if isinstance(
        exc,
        (
            ValidationError,
            FilesystemSecurityError,
            PermissionError,
            ValueError,
            TypeError,
            KeyError,
            NotImplementedError,
        ),
    ):
        return False

    status = extract_status_code(exc)
    if status is not None:
        if status in RETRYABLE_HTTP_STATUS_CODES:
            return True
        if status in NON_RETRYABLE_HTTP_STATUS_CODES or (400 <= status < 500):
            return False

    # Standard network & timeout exceptions
    if isinstance(exc, (TimeoutError, asyncio.TimeoutError, ConnectionError, OSError)):
        return True

    # SDK-specific class name checks without forcing hard imports
    cls_name = type(exc).__name__.lower()
    if any(k in cls_name for k in ("authenticationerror", "permissiondenied", "badrequesterror", "notfounderror")):
        return False
    if any(k in cls_name for k in ("ratelimit", "timeout", "connection", "internalserver", "serviceunavailable")):
        return True

    msg_lower = str(exc).lower()
    if any(k in msg_lower for k in ("invalid api key", "unauthorized", "forbidden", "validation failed", "access denied")):
        return False
    if any(k in msg_lower for k in ("429", "502", "503", "504", "timed out", "connection reset", "temporarily unavailable")):
        return True

    return False


def classify_failure_category(exc: BaseException) -> str:
    """Map an exception into a standardized observability failure category."""
    if isinstance(exc, ResilienceError):
        return exc.failure_category
    if isinstance(exc, FilesystemSecurityError):
        return "filesystem_security_violation"
    if isinstance(exc, ValidationError):
        return "input_validation_error"
    if isinstance(exc, (TimeoutError, asyncio.TimeoutError)):
        return "operation_timeout"

    status = extract_status_code(exc)
    if status == 429:
        return "rate_limit_http_429"
    if status in (401, 403):
        return "authentication_error"
    if status and 500 <= status < 600:
        return f"upstream_http_{status}"
    if isinstance(exc, ConnectionError):
        return "network_connection_error"

    cls_name = type(exc).__name__.lower()
    if "ratelimit" in cls_name:
        return "rate_limit_http_429"
    if "timeout" in cls_name:
        return "operation_timeout"
    if "connection" in cls_name:
        return "network_connection_error"
    return "unexpected_error"
