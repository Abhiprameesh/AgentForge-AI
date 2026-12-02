"""
AgentForge AI - Explicit Approval Policy Engine & Auth Boundary (Phase 6)
Defines which consequential operations require human approval, leaves read-only
tools uninterrupted, provides natural-language consequential intent detection,
and enforces strict separation between local-dev and authenticated production modes.
"""

from dataclasses import dataclass
import hmac
import os
import re
from typing import Any, Callable, Dict, Optional, Set, Tuple

from approval.exceptions import ApprovalConfigurationError, ApprovalUnauthorizedError
from approval.schemas import RiskLevel


@dataclass(frozen=True)
class ApprovalPolicyRule:
    """Policy rule governing whether an action/tool requires human approval."""

    action_name: str
    requires_approval: bool
    risk_level: RiskLevel
    why_required: str
    description_template: str
    allowed_agents: Optional[Set[str]] = None
    ttl_seconds: Optional[int] = None


@dataclass(frozen=True)
class AuthContext:
    """Server-verified identity/authorization mode (never trusts client session_id)."""

    mode: str  # "local_dev_unauthenticated" | "authenticated"
    principal_id: Optional[str]


DEFAULT_POLICIES: Dict[str, ApprovalPolicyRule] = {
    # Consequential persistent actions requiring explicit HITL approval
    "reset_all_memory": ApprovalPolicyRule(
        action_name="reset_all_memory",
        requires_approval=True,
        risk_level=RiskLevel.CRITICAL,
        why_required=(
            "Permanently deletes all vector memories (chat, agent, and research databases), "
            "clears the candidate profile, and removes uploaded PDF documents."
        ),
        description_template="Reset all persistent AgentForge AI memories, vector databases, user profile, and uploaded PDFs.",
    ),
    "modify_user_profile": ApprovalPolicyRule(
        action_name="modify_user_profile",
        requires_approval=True,
        risk_level=RiskLevel.MEDIUM,
        why_required="Overwrites or modifies persistent candidate profile data stored on disk (user_profile.json).",
        description_template="Modify persistent user profile metadata (career interest / skills).",
    ),
    "overwrite_user_document": ApprovalPolicyRule(
        action_name="overwrite_user_document",
        requires_approval=True,
        risk_level=RiskLevel.HIGH,
        why_required="Overwrites an existing uploaded PDF document inside backend/uploads/.",
        description_template="Overwrite stored PDF document in the workspace.",
    ),
    "delete_user_document": ApprovalPolicyRule(
        action_name="delete_user_document",
        requires_approval=True,
        risk_level=RiskLevel.HIGH,
        why_required="Permanently deletes a stored user PDF document from backend/uploads/.",
        description_template="Delete stored PDF document from workspace.",
    ),
    "apply_resume_changes": ApprovalPolicyRule(
        action_name="apply_resume_changes",
        requires_approval=True,
        risk_level=RiskLevel.HIGH,
        why_required="Modifies or exports persistent changes to a saved resume document.",
        description_template="Apply generated resume revisions to saved resume storage.",
    ),
    # Existing read-only MCP / analysis tools that must execute without interruption
    "web_search": ApprovalPolicyRule(
        action_name="web_search",
        requires_approval=False,
        risk_level=RiskLevel.LOW,
        why_required="Read-only public web search.",
        description_template="Run read-only web search.",
    ),
    "get_current_time": ApprovalPolicyRule(
        action_name="get_current_time",
        requires_approval=False,
        risk_level=RiskLevel.LOW,
        why_required="Read-only clock lookup.",
        description_template="Retrieve current time.",
    ),
    "motivational_quote": ApprovalPolicyRule(
        action_name="motivational_quote",
        requires_approval=False,
        risk_level=RiskLevel.LOW,
        why_required="Read-only static quote lookup.",
        description_template="Retrieve motivational quote.",
    ),
    "resume_tip": ApprovalPolicyRule(
        action_name="resume_tip",
        requires_approval=False,
        risk_level=RiskLevel.LOW,
        why_required="Read-only static resume tip lookup.",
        description_template="Retrieve resume tip.",
    ),
    "generate_ml_interview_question": ApprovalPolicyRule(
        action_name="generate_ml_interview_question",
        requires_approval=False,
        risk_level=RiskLevel.LOW,
        why_required="Read-only interview question lookup.",
        description_template="Generate ML interview question.",
    ),
    "query_research_papers": ApprovalPolicyRule(
        action_name="query_research_papers",
        requires_approval=False,
        risk_level=RiskLevel.LOW,
        why_required="Read-only vector retrieval over indexed research papers.",
        description_template="Query indexed research papers.",
    ),
    "analyze_resume": ApprovalPolicyRule(
        action_name="analyze_resume",
        requires_approval=False,
        risk_level=RiskLevel.LOW,
        why_required="Read-only PDF text extraction within uploads directory.",
        description_template="Extract resume PDF text for analysis.",
    ),
}


def hitl_enabled() -> bool:
    return os.getenv("HITL_ENABLED", "true").strip().lower() in ("1", "true", "yes", "on")


def get_approval_ttl_seconds() -> int:
    raw = os.getenv("HITL_APPROVAL_TTL_SECONDS", "300").strip()
    try:
        return max(1, min(86400, int(raw)))
    except ValueError:
        return 300


def _parse_bool_env(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def get_auth_mode_config() -> Tuple[bool, bool]:
    """Return `(require_authentication, local_dev_mode)` cleanly."""
    local_dev = _parse_bool_env("HITL_LOCAL_DEV_MODE", True)
    # Production (local_dev=False) forces authentication required unless explicitly handled
    req_auth_default = not local_dev
    req_auth = _parse_bool_env("HITL_REQUIRE_AUTHENTICATION", req_auth_default)
    if not local_dev:
        req_auth = True
    return req_auth, local_dev


class ApprovalPolicyEngine:
    """
    Centralized HITL policy registry and server-side authentication boundary.
    """

    def __init__(self):
        self._rules: Dict[str, ApprovalPolicyRule] = dict(DEFAULT_POLICIES)
        self._custom_identity_provider: Optional[Callable[[Optional[str]], Optional[str]]] = None

    def register_rule(self, rule: ApprovalPolicyRule) -> None:
        """Register or extend an approval policy rule (e.g., for future write MCP tools)."""
        self._rules[rule.action_name] = rule

    def set_identity_provider(self, provider: Optional[Callable[[Optional[str]], Optional[str]]]) -> None:
        """Attach an external authentication verifier for production integrations."""
        self._custom_identity_provider = provider

    def get_rule(self, action_name: str) -> Optional[ApprovalPolicyRule]:
        return self._rules.get(str(action_name or "").strip())

    def requires_approval(self, action_name: str) -> bool:
        """
        Determine whether action_name requires HITL approval.
        Known read-only tools return False; consequential registered rules return their flag;
        any unknown action marked consequential defaults safe -> False unless registered as consequential,
        while unknown direct consequential action invocations require explicit approval.
        """
        if not hitl_enabled():
            return False
        rule = self.get_rule(action_name)
        if rule is None:
            return False
        return bool(rule.requires_approval)

    def require_approval_for_consequential_action(self, action_name: str) -> ApprovalPolicyRule:
        """Resolve rule for a proposed consequential action (fail-closed HIGH risk if unregistered)."""
        rule = self.get_rule(action_name)
        if rule is not None:
            return rule
        return ApprovalPolicyRule(
            action_name=action_name,
            requires_approval=True,
            risk_level=RiskLevel.HIGH,
            why_required="Unregistered consequential external or persistent operation.",
            description_template=f"Execute consequential operation '{action_name}'.",
        )

    def authorize_decision_actor(self, *, authorization_header: Optional[str] = None) -> AuthContext:
        """
        Verify actor authority before allowing approval/rejection decisions.
        Never uses client-provided session_id or requester_id as identity proof.
        """
        require_auth, local_dev = get_auth_mode_config()
        if not require_auth and local_dev:
            return AuthContext(mode="local_dev_unauthenticated", principal_id=None)

        # Authenticated / Production mode: fail closed unless auth verifier or HITL_AUTH_TOKEN is configured
        configured_token = (os.getenv("HITL_AUTH_TOKEN") or "").strip()
        if self._custom_identity_provider is None and not configured_token:
            raise ApprovalConfigurationError()

        bearer_token: Optional[str] = None
        if authorization_header and isinstance(authorization_header, str):
            parts = authorization_header.strip().split(None, 1)
            if len(parts) == 2 and parts[0].lower() == "bearer":
                bearer_token = parts[1].strip()

        if self._custom_identity_provider is not None:
            principal = self._custom_identity_provider(bearer_token)
            if not principal:
                raise ApprovalUnauthorizedError("Invalid or missing credentials from identity provider.")
            return AuthContext(mode="authenticated", principal_id=str(principal)[:128])

        if not bearer_token or not hmac.compare_digest(bearer_token, configured_token):
            raise ApprovalUnauthorizedError("Missing or invalid Bearer token for HITL approval decision.")

        return AuthContext(mode="authenticated", principal_id="authenticated_operator")

    def resolve_request_identity(self, *, authorization_header: Optional[str] = None) -> Optional[str]:
        """Extract authenticated requester_id ONLY when verified; never trust client body strings."""
        configured_token = (os.getenv("HITL_AUTH_TOKEN") or "").strip()
        if self._custom_identity_provider is None and not configured_token:
            return None
        try:
            ctx = self.authorize_decision_actor(authorization_header=authorization_header)
            return ctx.principal_id
        except Exception:
            return None

    def get_auth_mode_label(self) -> str:
        require_auth, local_dev = get_auth_mode_config()
        return "production_auth_required" if require_auth else ("local_dev_mode" if local_dev else "restricted")

    @staticmethod
    def build_sanitized_preview(action_name: str, action_arguments: Dict[str, Any]) -> Dict[str, Any]:
        """Produce a redacted metadata-only preview suitable for UI & API responses without PII/secrets."""
        if action_name == "reset_all_memory":
            return {
                "target": "All vector databases, candidate profile, and uploaded PDFs",
                "scope": action_arguments.get("scope", "full_reset"),
            }
        if action_name == "modify_user_profile":
            skills = action_arguments.get("skills")
            return {
                "target": "user_profile.json",
                "updates_career_interest": bool(action_arguments.get("career_interest")),
                "skills_count": len(skills) if isinstance(skills, list) else 0,
            }
        if action_name in ("overwrite_user_document", "delete_user_document"):
            fname = os.path.basename(str(action_arguments.get("file_name") or action_arguments.get("file_path") or "document.pdf"))
            return {"target_file": fname, "workspace": "backend/uploads"}
        if action_name == "apply_resume_changes":
            return {"target": "saved_resume", "operation": str(action_arguments.get("operation") or "update")}
        return {"argument_keys": sorted(str(k) for k in (action_arguments or {}).keys())[:10]}


_RESET_INTENT_RE = re.compile(
    r"\b(?:reset|wipe|clear|erase|delete)\s+"
    r"(?:(?:all|of|the|my|our|your|current|existing|saved|stored|persistent|entire|full)\s+){0,5}"
    r"(?:memory|memories|profile|vector\s*db|chromadb|data|user\s+data)\b",
    re.IGNORECASE,
)
_DELETE_DOC_INTENT_RE = re.compile(
    r"\b(?:delete|remove|erase)\s+"
    r"(?:(?:all|of|the|my|our|your|current|existing|saved|stored|uploaded|previous)\s+){0,4}"
    r"(?:resume|paper|document|pdf)s?\b",
    re.IGNORECASE,
)


def detect_consequential_chat_intent(user_input: str) -> Optional[Dict[str, Any]]:
    """
    Detect explicit user requests inside /chat that target consequential storage
    operations so they route cleanly into the HITL approval gate rather than failing
    or mutating state implicitly.
    """
    text = str(user_input or "").strip()
    if not text or not hitl_enabled():
        return None
    if _RESET_INTENT_RE.search(text):
        return {
            "action_name": "reset_all_memory",
            "action_arguments": {"scope": "all_collections_profile_uploads", "trigger": "chat_request"},
        }
    if _DELETE_DOC_INTENT_RE.search(text):
        return {
            "action_name": "delete_user_document",
            "action_arguments": {"scope": "uploaded_documents", "trigger": "chat_request"},
        }
    return None


approval_policy_engine = ApprovalPolicyEngine()
