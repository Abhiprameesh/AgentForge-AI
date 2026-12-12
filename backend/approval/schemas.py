"""
AgentForge AI - Strict Pydantic v2 Schemas & Hashing Helpers for HITL Approvals (Phase 6)
"""

from datetime import datetime
from enum import Enum
import hashlib
import json
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field


class ApprovalStatus(str, Enum):
    """Strict approval lifecycle state machine."""

    PENDING = "PENDING"
    APPROVED = "APPROVED"
    REJECTED = "REJECTED"
    EXPIRED = "EXPIRED"
    EXECUTING = "EXECUTING"
    EXECUTED = "EXECUTED"
    EXECUTION_FAILED = "EXECUTION_FAILED"


class RiskLevel(str, Enum):
    """Risk classification assigned by the ApprovalPolicyEngine."""

    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


def canonicalize_action_payload(action_name: str, action_arguments: Dict[str, Any]) -> str:
    """Serialize (action_name, action_arguments) canonically for deterministic SHA-256 hashing."""
    return json.dumps(
        {
            "action_name": str(action_name or "").strip(),
            "action_arguments": action_arguments or {},
        },
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        default=str,
    )


def compute_argument_hash(action_name: str, action_arguments: Dict[str, Any]) -> str:
    """Compute SHA-256 cryptographic digest of canonicalized action name and arguments."""
    canonical = canonicalize_action_payload(action_name, action_arguments)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class ApprovalRequestRecord(BaseModel):
    """
    Immutable approval snapshot persisted in SQLite.
    Action arguments remain locked at creation time and hashed against tampering.
    """

    model_config = ConfigDict(extra="forbid")

    approval_id: str = Field(..., min_length=8, max_length=64)
    request_id: str = Field(..., min_length=1, max_length=64)
    thread_id: str = Field(..., min_length=4, max_length=128)
    action_name: str = Field(..., min_length=1, max_length=64)
    action_description: str = Field(..., min_length=1, max_length=500)
    action_arguments: Dict[str, Any] = Field(default_factory=dict)
    owner_user_id: Optional[str] = Field(default=None, max_length=64)
    requester_id: Optional[str] = Field(default=None, max_length=128)
    created_at: datetime
    expires_at: datetime
    status: ApprovalStatus = ApprovalStatus.PENDING
    risk_level: RiskLevel = RiskLevel.HIGH
    argument_hash: str = Field(..., min_length=64, max_length=64)
    execution_id: Optional[str] = Field(default=None, max_length=64)
    why_required: str = Field(default="Consequential persistent state modification.", max_length=400)
    sanitized_preview: Dict[str, Any] = Field(default_factory=dict)
    decision_by: Optional[str] = Field(default=None, max_length=128)
    decision_at: Optional[datetime] = None
    decision_reason: Optional[str] = Field(default=None, max_length=300)
    execution_result_summary: Optional[str] = Field(default=None, max_length=500)
    updated_at: datetime


class PendingApprovalSummary(BaseModel):
    """Safe API/UI view omitting raw private argument values unless pre-sanitized."""

    model_config = ConfigDict(extra="forbid")

    approval_id: str
    request_id: str
    thread_id: str
    action_name: str
    action_description: str
    why_required: str
    risk_level: RiskLevel
    status: ApprovalStatus
    created_at: datetime
    expires_at: datetime
    requester_id: Optional[str] = None
    execution_id: Optional[str] = None
    decision_at: Optional[datetime] = None
    decision_reason: Optional[str] = None
    sanitized_details: Dict[str, Any] = Field(default_factory=dict)
    execution_result_summary: Optional[str] = None


class ApprovalDecisionRequest(BaseModel):
    """
    Request payload accepted by /approve and /reject endpoints.
    Client-supplied requester_id is rejected as unverified; identity comes from auth layer.
    """

    model_config = ConfigDict(extra="forbid")

    reason: Optional[str] = Field(default=None, max_length=300)
    thread_id: Optional[str] = Field(default=None, max_length=128)


class ApprovalDecisionResponse(BaseModel):
    """Response payload returned after processing an approval or rejection."""

    model_config = ConfigDict(extra="forbid")

    approval_id: str
    thread_id: str
    status: ApprovalStatus
    action_name: str
    execution_id: Optional[str] = None
    response: Optional[str] = None
    message: str
    observability: Optional[Dict[str, Any]] = None


class PendingApprovalsListResponse(BaseModel):
    """Response payload for GET /approvals/pending."""

    model_config = ConfigDict(extra="forbid")

    count: int = Field(..., ge=0)
    approvals: List[PendingApprovalSummary] = Field(default_factory=list)
    auth_mode: str
