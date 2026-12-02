"""
AgentForge AI - Centralized Security Policy Engine
Coordinates tool authorization, strict Pydantic input/output validation,
rate limiting, filesystem access validation, output sanitization, and audit logging.
"""

from dataclasses import dataclass
import inspect
import time
from typing import Any, Callable, Dict, List, Optional, Set

from security.audit_logger import SecurityAuditLogger, audit_logger, redact_sensitive_text
from security.rate_limiter import RateLimiter, rate_limiter
from security.validators import (
    FilesystemGuard,
    FilesystemSecurityError,
    TOOL_INPUT_SCHEMAS,
    filesystem_guard,
    sanitize_and_validate_output,
    validate_tool_input,
)


# Baseline least-privilege permission matrix matching Phase 1 specialist partitions
AGENT_TOOL_PERMISSIONS: Dict[str, Set[str]] = {
    "career": {
        "web_search",
        "get_current_time",
        "motivational_quote",
        "generate_ml_interview_question",
        "resume_tip",
    },
    "research": {
        "query_research_papers",
        "web_search",
        "get_current_time",
    },
    "interview": {
        "generate_ml_interview_question",
        "get_current_time",
        "motivational_quote",
    },
    "resume": {
        "resume_tip",
        "web_search",
    },
}


@dataclass
class PolicyDecision:
    """Authorization decision returned by PolicyEngine.authorize."""
    allowed: bool
    agent_name: str
    tool_name: str
    failure_category: Optional[str] = None
    reason: str = "Authorized"


class PolicyEngine:
    """
    Centralized policy enforcement point for all MCP tool calls and
    protected filesystem operations.
    """

    def __init__(
        self,
        permissions: Optional[Dict[str, Set[str]]] = None,
        limiter: Optional[RateLimiter] = None,
        auditor: Optional[SecurityAuditLogger] = None,
        fs_guard: Optional[FilesystemGuard] = None,
    ):
        self.permissions: Dict[str, Set[str]] = permissions or AGENT_TOOL_PERMISSIONS
        self.limiter: RateLimiter = limiter or rate_limiter
        self.auditor: SecurityAuditLogger = auditor or audit_logger
        self.fs_guard: FilesystemGuard = fs_guard or filesystem_guard

    def get_allowed_tools_for_agent(self, agent_name: str) -> List[str]:
        """Return sorted list of tools explicitly permitted for an agent."""
        normalized = str(agent_name or "").strip().lower()
        return sorted(self.permissions.get(normalized, set()))

    def authorize(self, agent_name: str, tool_name: str) -> PolicyDecision:
        """
        Enforce least-privilege default-deny tool authorization.
        Unknown agents and unknown tools are rejected by default.
        """
        agent = str(agent_name or "").strip().lower()
        tool = str(tool_name or "").strip()

        if not agent or agent not in self.permissions:
            return PolicyDecision(
                allowed=False,
                agent_name=agent or "unknown",
                tool_name=tool or "unknown",
                failure_category="unknown_agent",
                reason="Authorization denied: unrecognized agent.",
            )

        if not tool or tool not in TOOL_INPUT_SCHEMAS:
            return PolicyDecision(
                allowed=False,
                agent_name=agent,
                tool_name=tool or "unknown",
                failure_category="unknown_tool",
                reason=f"Authorization denied: unknown or unapproved tool '{redact_sensitive_text(tool)}'.",
            )

        if tool not in self.permissions[agent]:
            return PolicyDecision(
                allowed=False,
                agent_name=agent,
                tool_name=tool,
                failure_category="unauthorized_tool_for_agent",
                reason=f"Authorization denied: agent '{agent}' cannot execute tool '{tool}'.",
            )

        return PolicyDecision(
            allowed=True,
            agent_name=agent,
            tool_name=tool,
            reason="Authorized",
        )

    @staticmethod
    def _emit_trace_error(category: Optional[str], details: Any) -> None:
        """Forward sanitized security/validation errors to active Langfuse trace if present."""
        if not category:
            return
        try:
            from observability.tracing import get_current_trace_context
            trace_ctx = get_current_trace_context()
            if trace_ctx is not None:
                trace_ctx.record_error(category, details)
        except Exception:
            pass

    def _preflight_check(
        self,
        *,
        agent_name: str,
        tool_name: str,
        arguments: Optional[Dict[str, Any]],
        session_id: str,
        request_id: str,
    ):
        """
        Run authorization, schema validation, and rate limiting before execution.
        Returns (True, validated_args, None) on success or (False, None, error_dict) on deny.
        """
        decision = self.authorize(agent_name, tool_name)
        if not decision.allowed:
            self.auditor.log_event(
                agent_name=decision.agent_name,
                tool_name=decision.tool_name,
                authorization_result="DENY",
                execution_status="DENIED",
                request_id=request_id,
                session_id=session_id,
                failure_category=decision.failure_category,
                duration_ms=0.0,
                details=decision.reason,
            )
            self._emit_trace_error(decision.failure_category, decision.reason)
            return False, None, {
                "status": "error",
                "error": decision.reason,
                "failure_category": decision.failure_category,
            }

        valid, validated_args, err_msg = validate_tool_input(decision.tool_name, arguments)
        if not valid:
            safe_err = f"Input validation failed: {redact_sensitive_text(err_msg)}"
            self.auditor.log_event(
                agent_name=decision.agent_name,
                tool_name=decision.tool_name,
                authorization_result="ALLOW",
                execution_status="VALIDATION_ERROR",
                request_id=request_id,
                session_id=session_id,
                failure_category="input_validation_error",
                duration_ms=0.0,
                details=safe_err,
            )
            self._emit_trace_error("input_validation_error", safe_err)
            return False, None, {
                "status": "error",
                "error": safe_err,
                "failure_category": "input_validation_error",
            }

        rl_result = self.limiter.check_and_consume(
            tool_name=decision.tool_name,
            agent_name=decision.agent_name,
            session_id=session_id,
            arguments=validated_args,
        )
        if not rl_result.allowed:
            failure_cat = f"rate_limit_{rl_result.limit_type}"
            self.auditor.log_event(
                agent_name=decision.agent_name,
                tool_name=decision.tool_name,
                authorization_result="ALLOW",
                execution_status="RATE_LIMITED",
                request_id=request_id,
                session_id=session_id,
                failure_category=failure_cat,
                duration_ms=0.0,
                details=rl_result.message,
            )
            self._emit_trace_error(failure_cat, rl_result.message)
            return False, None, {
                "status": "error",
                "error": rl_result.message,
                "failure_category": failure_cat,
            }

        return True, validated_args, None

    @staticmethod
    def _resolve_default_executor(tool_name: str) -> Optional[Callable[..., Any]]:
        import mcp_server
        return mcp_server.TOOL_MAP.get(tool_name)

    def _finalize_result(
        self,
        *,
        agent_name: str,
        tool_name: str,
        raw_output: Any,
        start_time: float,
        session_id: str,
        request_id: str,
        max_output_chars: Optional[int] = None,
    ) -> Dict[str, Any]:
        duration_ms = (time.perf_counter() - start_time) * 1000.0
        sanitized = sanitize_and_validate_output(
            tool_name,
            raw_output,
            max_output_chars=max_output_chars,
        )
        status_val = sanitized.get("status", "error")
        exec_status = "SUCCESS" if status_val in ("success", "unavailable") else "EXECUTION_ERROR"
        failure_cat = None if exec_status == "SUCCESS" else "tool_returned_error"

        self.auditor.log_event(
            agent_name=str(agent_name).strip().lower(),
            tool_name=tool_name,
            authorization_result="ALLOW",
            execution_status=exec_status,
            request_id=request_id,
            session_id=session_id,
            failure_category=failure_cat,
            duration_ms=duration_ms,
            details=sanitized.get("error") if failure_cat else None,
        )
        return sanitized

    def execute_tool(
        self,
        *,
        agent_name: str,
        tool_name: str,
        arguments: Optional[Dict[str, Any]] = None,
        executor: Optional[Callable[..., Any]] = None,
        session_id: str = "default",
        request_id: str = "unknown",
        max_output_chars: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Synchronously authorize, validate, rate-limit, execute, sanitize, and audit a tool call."""
        ok, validated_args, err_payload = self._preflight_check(
            agent_name=agent_name,
            tool_name=tool_name,
            arguments=arguments,
            session_id=session_id,
            request_id=request_id,
        )
        if not ok:
            return err_payload

        target_fn = executor or self._resolve_default_executor(tool_name)
        if target_fn is None:
            self.auditor.log_event(
                agent_name=str(agent_name).strip().lower(),
                tool_name=tool_name,
                authorization_result="ALLOW",
                execution_status="EXECUTION_ERROR",
                request_id=request_id,
                session_id=session_id,
                failure_category="missing_executor",
                duration_ms=0.0,
                details="No tool executor registered.",
            )
            return {
                "status": "error",
                "error": f"Tool '{tool_name}' is not available for execution.",
                "failure_category": "missing_executor",
            }

        start = time.perf_counter()
        try:
            raw_output = target_fn(**validated_args)
        except Exception as exc:
            return self._handle_execution_error(
                agent_name=agent_name,
                tool_name=tool_name,
                exc=exc,
                start_time=start,
                request_id=request_id,
                session_id=session_id,
            )

        return self._finalize_result(
            agent_name=agent_name,
            tool_name=tool_name,
            raw_output=raw_output,
            start_time=start,
            session_id=session_id,
            request_id=request_id,
            max_output_chars=max_output_chars,
        )

    def _handle_execution_error(
        self,
        *,
        agent_name: str,
        tool_name: str,
        exc: Exception,
        start_time: float,
        request_id: str,
        session_id: str,
    ) -> Dict[str, Any]:
        """Log, trace, and normalize a runtime tool exception while preserving resilient failure categories."""
        duration_ms = (time.perf_counter() - start_time) * 1000.0
        safe_msg = redact_sensitive_text(str(exc))
        failure_cat = getattr(exc, "failure_category", None) or "tool_execution_exception"
        self.auditor.log_event(
            agent_name=str(agent_name).strip().lower(),
            tool_name=tool_name,
            authorization_result="ALLOW",
            execution_status="EXECUTION_ERROR",
            request_id=request_id,
            session_id=session_id,
            failure_category=failure_cat,
            duration_ms=duration_ms,
            details=safe_msg,
        )
        self._emit_trace_error(failure_cat, safe_msg)
        return {
            "status": "error",
            "error": f"Tool execution failed: {safe_msg}",
            "failure_category": failure_cat,
        }

    async def aexecute_tool(
        self,
        *,
        agent_name: str,
        tool_name: str,
        arguments: Optional[Dict[str, Any]] = None,
        executor: Optional[Callable[..., Any]] = None,
        session_id: str = "default",
        request_id: str = "unknown",
        max_output_chars: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Asynchronously authorize, validate, rate-limit, execute, sanitize, and audit a tool call."""
        ok, validated_args, err_payload = self._preflight_check(
            agent_name=agent_name,
            tool_name=tool_name,
            arguments=arguments,
            session_id=session_id,
            request_id=request_id,
        )
        if not ok:
            return err_payload

        target_fn = executor or self._resolve_default_executor(tool_name)
        if target_fn is None:
            self.auditor.log_event(
                agent_name=str(agent_name).strip().lower(),
                tool_name=tool_name,
                authorization_result="ALLOW",
                execution_status="EXECUTION_ERROR",
                request_id=request_id,
                session_id=session_id,
                failure_category="missing_executor",
                duration_ms=0.0,
                details="No tool executor registered.",
            )
            return {
                "status": "error",
                "error": f"Tool '{tool_name}' is not available for execution.",
                "failure_category": "missing_executor",
            }

        start = time.perf_counter()
        try:
            if inspect.iscoroutinefunction(target_fn):
                raw_output = await target_fn(**validated_args)
            else:
                raw_output = target_fn(**validated_args)
        except Exception as exc:
            return self._handle_execution_error(
                agent_name=agent_name,
                tool_name=tool_name,
                exc=exc,
                start_time=start,
                request_id=request_id,
                session_id=session_id,
            )

        return self._finalize_result(
            agent_name=agent_name,
            tool_name=tool_name,
            raw_output=raw_output,
            start_time=start,
            session_id=session_id,
            request_id=request_id,
            max_output_chars=max_output_chars,
        )

    def validate_file_access(
        self,
        file_path: str,
        *,
        operation: str = "document_read",
        agent_name: str = "system",
        session_id: str = "default",
        request_id: str = "unknown",
        require_exists: bool = True,
        check_pdf_signature: bool = True,
    ) -> str:
        """
        Validate a filesystem path via FilesystemGuard and record an audit event.
        Raises FilesystemSecurityError if denied.
        """
        start = time.perf_counter()
        try:
            safe_path = self.fs_guard.validate_file_path(
                file_path,
                require_exists=require_exists,
                check_pdf_signature=check_pdf_signature,
            )
            duration_ms = (time.perf_counter() - start) * 1000.0
            self.auditor.log_event(
                agent_name=agent_name,
                tool_name=operation,
                authorization_result="ALLOW",
                execution_status="SUCCESS",
                request_id=request_id,
                session_id=session_id,
                duration_ms=duration_ms,
                details="Validated file access within upload workspace.",
            )
            return safe_path
        except FilesystemSecurityError as fse:
            duration_ms = (time.perf_counter() - start) * 1000.0
            self.auditor.log_event(
                agent_name=agent_name,
                tool_name=operation,
                authorization_result="DENY",
                execution_status="FILESYSTEM_DENIED",
                request_id=request_id,
                session_id=session_id,
                failure_category="filesystem_security_violation",
                duration_ms=duration_ms,
                details=str(fse),
            )
            self._emit_trace_error("filesystem_security_violation", str(fse))
            raise


# Global singleton policy engine
policy_engine = PolicyEngine()
