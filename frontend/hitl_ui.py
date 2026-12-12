"""
AgentForge AI - Streamlit Human-in-the-Loop Approval Panel Helpers (Phase 6)
Clean, sanitized UI rendering and duplicate-click-safe API handlers for
pending approval inspection, Approve/Reject decisions, and resumed responses.
"""

from datetime import datetime
import os
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import requests


DEFAULT_BACKEND_URL = os.getenv("AGENTFORGE_BACKEND_URL", "http://127.0.0.1:8000").rstrip("/")
_FORBIDDEN_DISPLAY_KEYS = {
    "resume_text",
    "raw_pdf",
    "api_key",
    "secret",
    "token",
    "password",
    "profile_data",
    "action_arguments",
}


def sanitize_display_dict(raw: Any) -> Dict[str, Any]:
    """Strip any forbidden/sensitive keys before showing details in Streamlit UI."""
    if not isinstance(raw, dict):
        return {}
    cleaned: Dict[str, Any] = {}
    for k, v in raw.items():
        if str(k).lower() in _FORBIDDEN_DISPLAY_KEYS:
            cleaned[str(k)] = "[REDACTED]"
        elif isinstance(v, dict):
            cleaned[str(k)] = sanitize_display_dict(v)
        else:
            cleaned[str(k)] = str(v)[:180] if isinstance(v, str) else v
    return cleaned


def format_approval_card_data(approval: Dict[str, Any]) -> Dict[str, Any]:
    """Prepare safe, user-readable metadata fields for rendering an approval card."""
    return {
        "approval_id": str(approval.get("approval_id") or "unknown"),
        "thread_id": str(approval.get("thread_id") or "unknown"),
        "status": str(approval.get("status") or "PENDING"),
        "action_name": str(approval.get("action_name") or "unknown"),
        "action_description": str(approval.get("action_description") or "Consequential action requires confirmation."),
        "why_required": str(approval.get("why_required") or "Modifies persistent AgentForge state."),
        "risk_level": str(approval.get("risk_level") or "HIGH"),
        "created_at": str(approval.get("created_at") or "N/A"),
        "expires_at": str(approval.get("expires_at") or "N/A"),
        "sanitized_details": sanitize_display_dict(
            approval.get("sanitized_details") or approval.get("sanitized_preview") or {}
        ),
        "decision_reason": approval.get("decision_reason"),
        "execution_result_summary": approval.get("execution_result_summary"),
    }


def fetch_pending_approvals(
    *,
    backend_url: str = DEFAULT_BACKEND_URL,
    http_get: Callable[..., Any] = requests.get,
    auth_token: Optional[str] = None,
) -> Tuple[List[Dict[str, Any]], str]:
    """Fetch currently pending approvals from FastAPI backend safely."""
    try:
        kwargs = {"headers": {"Authorization": f"Bearer {auth_token}"}} if auth_token else {}
        resp = http_get(f"{backend_url.rstrip('/')}/approvals/pending", timeout=5, **kwargs)
        if getattr(resp, "status_code", 0) == 200:
            payload = resp.json()
            return list(payload.get("approvals") or []), str(payload.get("auth_mode") or "unknown")
    except Exception:
        pass
    return [], "unavailable"


def submit_approval_decision(
    *,
    approval_id: str,
    decision: str,
    thread_id: Optional[str] = None,
    reason: Optional[str] = None,
    session_state: Optional[Dict[str, Any]] = None,
    backend_url: str = DEFAULT_BACKEND_URL,
    http_post: Callable[..., Any] = requests.post,
    auth_token: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Submit an Approve or Reject decision once per approval_id.
    Prevents duplicate clicks/submissions on the client and handles HTTP errors safely.
    """
    norm_decision = decision.strip().lower()
    if norm_decision not in ("approve", "reject"):
        return {"status": "ERROR", "message": "Invalid decision action."}

    if session_state is not None:
        submitted: Set[str] = set(session_state.get("submitted_approvals") or [])
        if approval_id in submitted:
            return {
                "status": "DUPLICATE_PREVENTED",
                "approval_id": approval_id,
                "message": "Decision already submitted for this approval request.",
            }
        submitted.add(approval_id)
        session_state["submitted_approvals"] = list(submitted)

    body: Dict[str, Any] = {}
    if thread_id:
        body["thread_id"] = thread_id
    if reason:
        body["reason"] = str(reason)[:300]

    headers: Dict[str, str] = {}
    eff_token = (auth_token or "").removeprefix("Bearer ").strip()
    if eff_token:
        headers["Authorization"] = f"Bearer {eff_token}"

    try:
        resp = http_post(
            f"{backend_url.rstrip('/')}/approvals/{approval_id}/{norm_decision}",
            json=body,
            headers=headers or None,
            timeout=30,
        )
        data = resp.json() if hasattr(resp, "json") else {}
        if getattr(resp, "status_code", 500) >= 400:
            detail = data.get("detail") or f"Request rejected with HTTP {resp.status_code}."
            return {
                "status": "EXPIRED" if resp.status_code == 410 else "ERROR",
                "approval_id": approval_id,
                "message": str(detail)[:300],
            }
        return data
    except Exception:
        return {
            "status": "ERROR",
            "approval_id": approval_id,
            "message": "Unable to contact backend approval endpoint.",
        }


def render_hitl_panel(
    st_module: Any,
    session_state: Any,
    *,
    backend_url: str = DEFAULT_BACKEND_URL,
    http_get: Callable[..., Any] = requests.get,
    http_post: Callable[..., Any] = requests.post,
    auth_token: Optional[str] = None,
) -> None:
    """Render the dedicated Human-in-the-Loop approval panel in Streamlit."""
    st_module.subheader("🛡️ Human-in-the-Loop Approvals")

    # Refresh active pending approvals safely from backend and merge with active local cache
    remote_pending, auth_mode = fetch_pending_approvals(
        backend_url=backend_url, http_get=http_get, auth_token=auth_token
    )
    by_id: Dict[str, Dict[str, Any]] = {}
    for item in remote_pending:
        aid = item.get("approval_id")
        if aid:
            by_id[aid] = item
    for item in session_state.get("pending_approvals", []) or []:
        aid = item.get("approval_id")
        if aid and aid not in by_id and auth_mode == "unavailable":
            by_id[aid] = item

    pending_list = list(by_id.values())
    session_state["pending_approvals"] = pending_list

    last_outcome = session_state.get("last_approval_result")
    if isinstance(last_outcome, dict) and last_outcome.get("status"):
        outcome_status = str(last_outcome["status"])
        msg = str(last_outcome.get("message") or "")
        if outcome_status == "EXECUTED":
            st_module.success(f"Last Approval Outcome: {outcome_status} — {msg}")
        elif outcome_status in ("REJECTED", "EXPIRED", "EXECUTION_FAILED", "ERROR"):
            st_module.warning(f"Last Approval Outcome: {outcome_status} — {msg}")
        else:
            st_module.info(f"Last Approval Outcome: {outcome_status} — {msg}")

    if not pending_list:
        st_module.caption(f"No pending consequential actions. (Auth mode: {auth_mode})")
        return

    submitted_ids = set(session_state.get("submitted_approvals") or [])
    for raw_item in pending_list:
        card = format_approval_card_data(raw_item)
        aid = card["approval_id"]
        is_pending = card["status"] == "PENDING"
        already_submitted = aid in submitted_ids

        with st_module.container():
            st_module.warning(f"Pending Approval ({card['risk_level']} Risk) — {card['action_name']}")
            st_module.write("Approval ID:", aid)
            st_module.write("Status:", "PENDING_APPROVAL" if is_pending else card["status"])
            st_module.write("Action Name:", card["action_name"])
            st_module.write("Description:", card["action_description"])
            st_module.write("Why Required:", card["why_required"])
            st_module.write("Risk Level:", card["risk_level"])
            st_module.write("Requested At:", card["created_at"])
            st_module.write("Expires At:", card["expires_at"])
            if card["sanitized_details"]:
                st_module.json(card["sanitized_details"])

            c1, c2 = st_module.columns(2)
            approve_clicked = c1.button(
                "✅ Approve",
                key=f"approve_btn_{aid}",
                disabled=(not is_pending or already_submitted),
                use_container_width=True,
            )
            reject_clicked = c2.button(
                "❌ Reject",
                key=f"reject_btn_{aid}",
                disabled=(not is_pending or already_submitted),
                use_container_width=True,
            )

            if approve_clicked or reject_clicked:
                decision_kind = "approve" if approve_clicked else "reject"
                result = submit_approval_decision(
                    approval_id=aid,
                    decision=decision_kind,
                    thread_id=card["thread_id"],
                    session_state=session_state,
                    backend_url=backend_url,
                    http_post=http_post,
                    auth_token=auth_token,
                )
                session_state["last_approval_result"] = result
                resumed_text = result.get("response") or result.get("message")
                if resumed_text:
                    msgs = session_state.get("messages")
                    if isinstance(msgs, list):
                        msgs.append(
                            {
                                "role": "assistant",
                                "content": str(resumed_text),
                                "timestamp": datetime.now().strftime("%I:%M %p"),
                            }
                        )
                refreshed, _ = fetch_pending_approvals(
                    backend_url=backend_url, http_get=http_get, auth_token=auth_token
                )
                session_state["pending_approvals"] = refreshed
                st_module.rerun()
