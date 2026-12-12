"""
AgentForge AI - Centralized HITL Approval Lifecycle & Execution Manager (Phase 6)
Coordinates approval creation, immutable argument hashing, state validation,
expiry checks, anti-tamper guards, and single-execution consequential dispatch.
"""

from datetime import datetime, timedelta, timezone
import hmac
import secrets
import time
from typing import Any, Callable, Dict, List, Optional

from approval.approval_audit import ApprovalAuditLogger, approval_audit_logger
from approval.approval_policy import (
    ApprovalPolicyEngine,
    AuthContext,
    approval_policy_engine,
    get_approval_ttl_seconds,
)
from approval.approval_store import SQLiteApprovalStore, approval_store
from approval.exceptions import (
    ApprovalExpiredError,
    ApprovalNotFoundError,
    ApprovalStateTransitionError,
    ApprovalTamperingError,
)
from approval.schemas import (
    ApprovalRequestRecord,
    ApprovalStatus,
    PendingApprovalSummary,
    compute_argument_hash,
)
from logging_config import get_logger
from security.audit_logger import redact_sensitive_text
from security.ownership import validate_owner_id
from security.request_context import authenticated_user_context, get_authenticated_user_id


logger = get_logger("approval.manager")


def _default_reset_all_memory_executor(_args: Dict[str, Any]) -> Dict[str, Any]:
    """Remove only the authenticated user's newly scoped records and documents."""
    user_id = validate_owner_id(_args.get("owner_user_id") or "")
    from agent_memory import delete_user_agent_memory
    from profile_memory import save_profile
    from research_agent import delete_user_research_memory
    from vector_memory import delete_user_memory
    from document_store import UserDocumentStore

    deleted_memories = (
        delete_user_memory(user_id=user_id)
        + delete_user_agent_memory(user_id=user_id)
        + delete_user_research_memory(user_id=user_id)
    )
    save_profile({}, user_id)
    documents = UserDocumentStore().delete_all(user_id)

    return {
        "status": "success",
        "message": f"Removed {deleted_memories} user memories and {documents} user document(s).",
    }


def _default_modify_user_profile_executor(args: Dict[str, Any]) -> Dict[str, Any]:
    """Update only the profile belonging to the persisted approval owner."""
    from profile_memory import load_profile, save_profile

    user_id = validate_owner_id(args.get("owner_user_id") or "")
    current = load_profile(user_id)
    if "career_interest" in args and args["career_interest"]:
        current["career_interest"] = str(args["career_interest"])[:200]
    if "skills" in args and isinstance(args["skills"], list):
        current["skills"] = [str(s)[:80] for s in args["skills"][:20]]
    if "resume_hash" in args and args["resume_hash"]:
        current["resume_hash"] = str(args["resume_hash"])[:128]
    if "resume_uploaded" in args:
        current["resume_uploaded"] = bool(args["resume_uploaded"])
    save_profile(current, user_id)
    return {"status": "success", "message": "Persistent user profile updated safely."}


def _default_delete_user_document_executor(args: Dict[str, Any]) -> Dict[str, Any]:
    """Delete a user-owned document only by its server-issued document ID."""
    from document_store import UserDocumentStore
    user_id = validate_owner_id(args.get("owner_user_id") or "")
    document_id = str(args.get("document_id") or "")
    UserDocumentStore().delete(user_id, document_id)
    return {"status": "success", "message": "User-owned document deleted."}


class ApprovalManager:
    """Orchestrates HITL approval lifecycle with fail-closed integrity verification."""

    def __init__(
        self,
        *,
        store: Optional[SQLiteApprovalStore] = None,
        policy: Optional[ApprovalPolicyEngine] = None,
        auditor: Optional[ApprovalAuditLogger] = None,
    ):
        self.store = store or approval_store
        self.policy = policy or approval_policy_engine
        self.auditor = auditor or approval_audit_logger
        self._executors: Dict[str, Callable[[Dict[str, Any]], Dict[str, Any]]] = {
            "reset_all_memory": _default_reset_all_memory_executor,
            "modify_user_profile": _default_modify_user_profile_executor,
            "delete_user_document": _default_delete_user_document_executor,
        }

    def register_executor(self, action_name: str, fn: Callable[[Dict[str, Any]], Dict[str, Any]]) -> None:
        """Register an execution handler for a policy-gated consequential action."""
        self._executors[str(action_name).strip()] = fn

    def create_or_get_pending_approval(
        self,
        *,
        request_id: str,
        thread_id: str,
        action_name: str,
        action_arguments: Optional[Dict[str, Any]] = None,
        authorization_header: Optional[str] = None,
        owner_user_id: Optional[str] = None,
        ttl_seconds: Optional[int] = None,
    ) -> ApprovalRequestRecord:
        """
        Create an immutable pending approval record (or return existing matching
        thread record cleanly during LangGraph interrupt() replay).
        """
        args = dict(action_arguments or {})
        owner_user_id = owner_user_id or get_authenticated_user_id()
        if owner_user_id:
            owner_user_id = validate_owner_id(owner_user_id)
        else:
            raise ValueError("A verified internal owner is required to create an approval.")
        rule = self.policy.require_approval_for_consequential_action(action_name)
        arg_hash = compute_argument_hash(action_name, args)

        existing = self.store.get_latest_for_thread_action(
            thread_id=thread_id,
            action_name=action_name,
            argument_hash=arg_hash,
            owner_user_id=owner_user_id,
        )
        if existing is not None:
            return existing

        now = datetime.now(timezone.utc)
        eff_ttl = ttl_seconds if ttl_seconds is not None else (rule.ttl_seconds or get_approval_ttl_seconds())
        expires_at = now + timedelta(seconds=max(1, int(eff_ttl)))
        approval_id = f"apr_{secrets.token_hex(12)}"
        requester_id = self.policy.resolve_request_identity(authorization_header=authorization_header)
        sanitized_preview = self.policy.build_sanitized_preview(action_name, args)

        record = ApprovalRequestRecord(
            approval_id=approval_id,
            request_id=request_id or "unknown",
            thread_id=thread_id,
            action_name=action_name,
            action_description=rule.description_template,
            action_arguments=args,
            requester_id=requester_id,
            owner_user_id=owner_user_id,
            created_at=now,
            expires_at=expires_at,
            status=ApprovalStatus.PENDING,
            risk_level=rule.risk_level,
            argument_hash=arg_hash,
            execution_id=None,
            why_required=rule.why_required,
            sanitized_preview=sanitized_preview,
            updated_at=now,
        )
        self.store.create(record)

        self.auditor.record_event(
            event_type="approval_requested",
            request_id=record.request_id,
            approval_id=record.approval_id,
            thread_id=record.thread_id,
            action_name=record.action_name,
            risk_level=record.risk_level.value,
            execution_status=ApprovalStatus.PENDING.value,
        )
        self.auditor.record_event(
            event_type="approval_pending",
            request_id=record.request_id,
            approval_id=record.approval_id,
            thread_id=record.thread_id,
            action_name=record.action_name,
            risk_level=record.risk_level.value,
            execution_status=ApprovalStatus.PENDING.value,
            details=f"Expires at {expires_at.isoformat()}",
        )
        return record

    def get_approval(self, approval_id: str, *, refresh_expiry: bool = True) -> ApprovalRequestRecord:
        if refresh_expiry:
            expired_now = self.store.mark_expired_if_due(approval_id)
            rec = self.store.get(approval_id)
            if rec is None:
                raise ApprovalNotFoundError(approval_id)
            if expired_now and rec.status == ApprovalStatus.EXPIRED:
                self.auditor.record_event(
                    event_type="approval_expired",
                    request_id=rec.request_id,
                    approval_id=rec.approval_id,
                    thread_id=rec.thread_id,
                    action_name=rec.action_name,
                    risk_level=rec.risk_level.value,
                    execution_status=ApprovalStatus.EXPIRED.value,
                )
            return rec

        rec = self.store.get(approval_id)
        if rec is None:
            raise ApprovalNotFoundError(approval_id)
        return rec

    def list_pending(
        self, *, thread_id: Optional[str] = None, owner_user_id: Optional[str] = None
    ) -> List[PendingApprovalSummary]:
        expired = self.store.sweep_expired(owner_user_id=owner_user_id)
        for exp in expired:
            self.auditor.record_event(
                event_type="approval_expired",
                request_id=exp.request_id,
                approval_id=exp.approval_id,
                thread_id=exp.thread_id,
                action_name=exp.action_name,
                risk_level=exp.risk_level.value,
                execution_status=ApprovalStatus.EXPIRED.value,
            )
        rows = self.store.list_pending(thread_id=thread_id, owner_user_id=owner_user_id)
        return [self.to_public_summary(r) for r in rows]

    @staticmethod
    def to_public_summary(record: ApprovalRequestRecord) -> PendingApprovalSummary:
        """Convert full internal record to a sanitized UI/API summary omitting raw sensitive args."""
        return PendingApprovalSummary(
            approval_id=record.approval_id,
            request_id=record.request_id,
            thread_id=record.thread_id,
            action_name=record.action_name,
            action_description=record.action_description,
            why_required=record.why_required,
            risk_level=record.risk_level,
            status=record.status,
            created_at=record.created_at,
            expires_at=record.expires_at,
            requester_id=record.requester_id,
            execution_id=record.execution_id,
            decision_at=record.decision_at,
            decision_reason=record.decision_reason,
            sanitized_details=record.sanitized_preview,
            execution_result_summary=record.execution_result_summary,
        )

    def _verify_record_integrity(
        self,
        record: ApprovalRequestRecord,
        *,
        expected_thread_id: Optional[str] = None,
        proposed_arguments: Optional[Dict[str, Any]] = None,
    ) -> str:
        """
        Verify thread binding and recompute canonical SHA-256 argument hash.
        Rejects any mutation to arguments, hash, or thread association.
        """
        if expected_thread_id is not None and not hmac.compare_digest(record.thread_id, expected_thread_id):
            self.auditor.record_event(
                event_type="approval_tampering_detected",
                request_id=record.request_id,
                approval_id=record.approval_id,
                thread_id=expected_thread_id,
                action_name=record.action_name,
                risk_level=record.risk_level.value,
                execution_status="BLOCKED",
                details="Approval thread_id mismatch.",
            )
            raise ApprovalTamperingError(
                f"Approval '{record.approval_id}' does not belong to workflow thread '{expected_thread_id}'."
            )

        recomputed_stored = compute_argument_hash(record.action_name, record.action_arguments)
        if not hmac.compare_digest(recomputed_stored, record.argument_hash):
            self.auditor.record_event(
                event_type="approval_tampering_detected",
                request_id=record.request_id,
                approval_id=record.approval_id,
                thread_id=record.thread_id,
                action_name=record.action_name,
                risk_level=record.risk_level.value,
                execution_status="BLOCKED",
                details="Stored action arguments failed SHA-256 integrity verification.",
            )
            raise ApprovalTamperingError(
                f"Tampering detected on approval '{record.approval_id}': stored argument hash mismatch."
            )

        if proposed_arguments is not None:
            proposed_hash = compute_argument_hash(record.action_name, proposed_arguments)
            if not hmac.compare_digest(proposed_hash, record.argument_hash):
                self.auditor.record_event(
                    event_type="approval_tampering_detected",
                    request_id=record.request_id,
                    approval_id=record.approval_id,
                    thread_id=record.thread_id,
                    action_name=record.action_name,
                    risk_level=record.risk_level.value,
                    execution_status="BLOCKED",
                    details="Proposed runtime arguments differ from approved snapshot.",
                )
                raise ApprovalTamperingError(
                    f"Action arguments for approval '{record.approval_id}' were modified after approval creation."
                )

        return recomputed_stored

    def approve(
        self,
        approval_id: str,
        *,
        expected_thread_id: Optional[str] = None,
        reason: Optional[str] = None,
        authorization_header: Optional[str] = None,
        verified_principal_id: Optional[str] = None,
    ) -> ApprovalRequestRecord:
        """Authorize actor, validate pending + expiry + integrity, and atomically mark APPROVED."""
        auth_ctx: AuthContext = (
            AuthContext(mode="authenticated", principal_id=str(verified_principal_id)[:128])
            if verified_principal_id
            else self.policy.authorize_decision_actor(authorization_header=authorization_header)
        )
        existing = self.store.get(approval_id)
        if existing is None:
            raise ApprovalNotFoundError(approval_id)

        self._verify_record_integrity(existing, expected_thread_id=expected_thread_id)

        try:
            updated = self.store.transition_pending_decision(
                approval_id=approval_id,
                target_status=ApprovalStatus.APPROVED,
                decision_by=auth_ctx.principal_id or auth_ctx.mode,
                decision_reason=redact_sensitive_text(reason)[:300] if reason else None,
                expected_owner_user_id=verified_principal_id,
            )
        except ApprovalExpiredError:
            self.auditor.record_event(
                event_type="approval_expired",
                request_id=existing.request_id,
                approval_id=existing.approval_id,
                thread_id=existing.thread_id,
                action_name=existing.action_name,
                risk_level=existing.risk_level.value,
                decision="EXPIRED",
                execution_status=ApprovalStatus.EXPIRED.value,
            )
            raise
        except ApprovalStateTransitionError:
            self.auditor.record_event(
                event_type="approval_duplicate_attempt",
                request_id=existing.request_id,
                approval_id=existing.approval_id,
                thread_id=existing.thread_id,
                action_name=existing.action_name,
                risk_level=existing.risk_level.value,
                decision="DUPLICATE_REJECTED",
                execution_status=existing.status.value,
            )
            raise

        self.auditor.record_event(
            event_type="approval_approved",
            request_id=updated.request_id,
            approval_id=updated.approval_id,
            thread_id=updated.thread_id,
            action_name=updated.action_name,
            risk_level=updated.risk_level.value,
            decision="APPROVED",
            execution_status=updated.status.value,
        )
        return updated

    def reject(
        self,
        approval_id: str,
        *,
        expected_thread_id: Optional[str] = None,
        reason: Optional[str] = None,
        authorization_header: Optional[str] = None,
        verified_principal_id: Optional[str] = None,
    ) -> ApprovalRequestRecord:
        """Authorize actor, validate state/thread, and atomically mark REJECTED."""
        auth_ctx: AuthContext = (
            AuthContext(mode="authenticated", principal_id=str(verified_principal_id)[:128])
            if verified_principal_id
            else self.policy.authorize_decision_actor(authorization_header=authorization_header)
        )
        existing = self.store.get(approval_id)
        if existing is None:
            raise ApprovalNotFoundError(approval_id)

        self._verify_record_integrity(existing, expected_thread_id=expected_thread_id)

        try:
            updated = self.store.transition_pending_decision(
                approval_id=approval_id,
                target_status=ApprovalStatus.REJECTED,
                decision_by=auth_ctx.principal_id or auth_ctx.mode,
                decision_reason=redact_sensitive_text(reason)[:300] if reason else "Rejected by user.",
                expected_owner_user_id=verified_principal_id,
            )
        except ApprovalExpiredError:
            self.auditor.record_event(
                event_type="approval_expired",
                request_id=existing.request_id,
                approval_id=existing.approval_id,
                thread_id=existing.thread_id,
                action_name=existing.action_name,
                risk_level=existing.risk_level.value,
                decision="EXPIRED",
                execution_status=ApprovalStatus.EXPIRED.value,
            )
            raise
        except ApprovalStateTransitionError:
            self.auditor.record_event(
                event_type="approval_duplicate_attempt",
                request_id=existing.request_id,
                approval_id=existing.approval_id,
                thread_id=existing.thread_id,
                action_name=existing.action_name,
                risk_level=existing.risk_level.value,
                decision="DUPLICATE_REJECTED",
                execution_status=existing.status.value,
            )
            raise

        self.auditor.record_event(
            event_type="approval_rejected",
            request_id=updated.request_id,
            approval_id=updated.approval_id,
            thread_id=updated.thread_id,
            action_name=updated.action_name,
            risk_level=updated.risk_level.value,
            decision="REJECTED",
            execution_status=updated.status.value,
            details=updated.decision_reason,
        )
        return updated

    def execute_approved_action(
        self,
        *,
        approval_id: str,
        thread_id: str,
        proposed_arguments: Optional[Dict[str, Any]] = None,
        custom_executor: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None,
        owner_user_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Execute an APPROVED action exactly once inside an atomic execution claim.
        Recomputes and verifies canonical argument hash and thread ID before running.
        """
        rec = self.store.get(approval_id)
        if rec is None:
            raise ApprovalNotFoundError(approval_id)
        if owner_user_id is not None:
            owner_user_id = validate_owner_id(owner_user_id)
            if rec.owner_user_id != owner_user_id:
                raise ApprovalNotFoundError(approval_id)

        expected_hash = self._verify_record_integrity(
            rec,
            expected_thread_id=thread_id,
            proposed_arguments=proposed_arguments,
        )

        execution_id = f"exec_{secrets.token_hex(8)}"
        try:
            claimed = self.store.claim_execution(
                approval_id=approval_id,
                thread_id=thread_id,
                expected_hash=expected_hash,
                execution_id=execution_id,
                expected_owner_user_id=owner_user_id,
            )
        except ApprovalExpiredError:
            self.auditor.record_event(
                event_type="approval_expired",
                request_id=rec.request_id,
                approval_id=rec.approval_id,
                thread_id=rec.thread_id,
                action_name=rec.action_name,
                risk_level=rec.risk_level.value,
                execution_status=ApprovalStatus.EXPIRED.value,
            )
            raise
        except ApprovalStateTransitionError:
            self.auditor.record_event(
                event_type="approval_duplicate_attempt",
                request_id=rec.request_id,
                approval_id=rec.approval_id,
                thread_id=rec.thread_id,
                action_name=rec.action_name,
                risk_level=rec.risk_level.value,
                execution_status=rec.status.value,
                details="Blocked duplicate or unapproved action execution attempt.",
            )
            raise

        self.auditor.record_event(
            event_type="approval_execution_started",
            request_id=claimed.request_id,
            approval_id=claimed.approval_id,
            thread_id=claimed.thread_id,
            action_name=claimed.action_name,
            risk_level=claimed.risk_level.value,
            decision="APPROVED",
            execution_status=ApprovalStatus.EXECUTING.value,
            execution_id=execution_id,
        )

        target_fn = custom_executor or self._executors.get(claimed.action_name)
        if target_fn is None:
            err_msg = f"No executor registered for approved action '{claimed.action_name}'."
            self.store.complete_execution(
                approval_id=approval_id,
                execution_id=execution_id,
                final_status=ApprovalStatus.EXECUTION_FAILED,
                result_summary=err_msg,
            )
            self.auditor.record_event(
                event_type="approval_execution_failed",
                request_id=claimed.request_id,
                approval_id=claimed.approval_id,
                thread_id=claimed.thread_id,
                action_name=claimed.action_name,
                risk_level=claimed.risk_level.value,
                execution_status=ApprovalStatus.EXECUTION_FAILED.value,
                execution_id=execution_id,
                details=err_msg,
            )
            return {
                "status": "error",
                "execution_id": execution_id,
                "final_status": ApprovalStatus.EXECUTION_FAILED.value,
                "message": err_msg,
            }

        start = time.perf_counter()
        try:
            # Pass an isolated copy of the stored immutable snapshot arguments
            execution_args = dict(claimed.action_arguments)
            if claimed.owner_user_id and custom_executor is None:
                execution_args["owner_user_id"] = claimed.owner_user_id
            with authenticated_user_context(claimed.owner_user_id):
                result = target_fn(execution_args)
            duration_ms = round((time.perf_counter() - start) * 1000.0, 2)
            summary = redact_sensitive_text(
                result.get("message") if isinstance(result, dict) else str(result)
            )[:400] or "Consequential action completed."

            if isinstance(result, dict) and result.get("status") == "error":
                self.store.complete_execution(
                    approval_id=approval_id,
                    execution_id=execution_id,
                    final_status=ApprovalStatus.EXECUTION_FAILED,
                    result_summary=summary,
                )
                self.auditor.record_event(
                    event_type="approval_execution_failed",
                    request_id=claimed.request_id,
                    approval_id=claimed.approval_id,
                    thread_id=claimed.thread_id,
                    action_name=claimed.action_name,
                    risk_level=claimed.risk_level.value,
                    execution_status=ApprovalStatus.EXECUTION_FAILED.value,
                    execution_id=execution_id,
                    duration_ms=duration_ms,
                    details=summary,
                )
                return {
                    "status": "error",
                    "execution_id": execution_id,
                    "final_status": ApprovalStatus.EXECUTION_FAILED.value,
                    "message": summary,
                }

            self.store.complete_execution(
                approval_id=approval_id,
                execution_id=execution_id,
                final_status=ApprovalStatus.EXECUTED,
                result_summary=summary,
            )
            self.auditor.record_event(
                event_type="approval_execution_completed",
                request_id=claimed.request_id,
                approval_id=claimed.approval_id,
                thread_id=claimed.thread_id,
                action_name=claimed.action_name,
                risk_level=claimed.risk_level.value,
                decision="APPROVED",
                execution_status=ApprovalStatus.EXECUTED.value,
                execution_id=execution_id,
                duration_ms=duration_ms,
                details=summary,
            )
            return {
                "status": "success",
                "execution_id": execution_id,
                "final_status": ApprovalStatus.EXECUTED.value,
                "message": summary,
                "result": result if isinstance(result, dict) else {"output": summary},
            }
        except Exception as exc:
            duration_ms = round((time.perf_counter() - start) * 1000.0, 2)
            safe_err = redact_sensitive_text(exc)[:400]
            self.store.complete_execution(
                approval_id=approval_id,
                execution_id=execution_id,
                final_status=ApprovalStatus.EXECUTION_FAILED,
                result_summary=safe_err,
            )
            self.auditor.record_event(
                event_type="approval_execution_failed",
                request_id=claimed.request_id,
                approval_id=claimed.approval_id,
                thread_id=claimed.thread_id,
                action_name=claimed.action_name,
                risk_level=claimed.risk_level.value,
                execution_status=ApprovalStatus.EXECUTION_FAILED.value,
                execution_id=execution_id,
                duration_ms=duration_ms,
                details=safe_err,
            )
            return {
                "status": "error",
                "execution_id": execution_id,
                "final_status": ApprovalStatus.EXECUTION_FAILED.value,
                "message": f"Execution failed: {safe_err}",
            }


approval_manager = ApprovalManager()
