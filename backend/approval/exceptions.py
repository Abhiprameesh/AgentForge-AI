"""
AgentForge AI - Human-in-the-Loop Approval Exception Hierarchy (Phase 6)
Maps security, state-machine, expiry, and configuration failures cleanly
to deterministic HTTP status codes and audit failure categories.
"""

from typing import Optional


class ApprovalError(Exception):
    """Base exception for HITL approval failures."""

    def __init__(
        self,
        message: str,
        *,
        http_status: int = 400,
        failure_category: str = "approval_error",
    ):
        super().__init__(message)
        self.http_status = http_status
        self.failure_category = failure_category


class ApprovalNotFoundError(ApprovalError):
    """Raised when an approval_id does not exist."""

    def __init__(self, approval_id: str):
        super().__init__(
            f"Approval request '{approval_id}' was not found.",
            http_status=404,
            failure_category="approval_not_found",
        )


class ApprovalExpiredError(ApprovalError):
    """Raised when a pending approval has passed its TTL expiration timestamp."""

    def __init__(self, approval_id: str):
        super().__init__(
            f"Approval request '{approval_id}' has expired and can no longer be approved or executed.",
            http_status=410,
            failure_category="approval_expired",
        )


class ApprovalStateTransitionError(ApprovalError):
    """Raised on illegal or duplicate state transitions (replay / already decided)."""

    def __init__(self, message: str, *, failure_category: str = "approval_duplicate_attempt"):
        super().__init__(
            message,
            http_status=409,
            failure_category=failure_category,
        )


class ApprovalTamperingError(ApprovalError):
    """Raised when argument hashes, immutable arguments, or thread bindings mismatch."""

    def __init__(self, message: str):
        super().__init__(
            message,
            http_status=403,
            failure_category="approval_tampering_detected",
        )


class ApprovalUnauthorizedError(ApprovalError):
    """Raised when an unauthenticated or unauthorized actor attempts an approval decision."""

    def __init__(self, message: str = "Authentication required to approve or reject consequential actions."):
        super().__init__(
            message,
            http_status=401,
            failure_category="approval_unauthorized",
        )


class ApprovalConfigurationError(ApprovalError):
    """Raised when production HITL requires authentication without a configured verifier."""

    def __init__(
        self,
        message: str = (
            "HITL authentication is required in production mode, but no identity provider or "
            "HITL_AUTH_TOKEN is configured. Approval endpoints are disabled."
        ),
    ):
        super().__init__(
            message,
            http_status=503,
            failure_category="approval_auth_not_configured",
        )
