"""
Phase 6 Verification Tests: Human-in-the-Loop Approval & Persistent Workflow Checkpointing
Covers all 35 required scenarios across persistent SQLite checkpointing, restart
resumption, approval lifecycle, concurrency/anti-tamper security, execution correctness,
FastAPI approval endpoints, Langfuse audit integration, and Streamlit HITL UI.
Uses temporary SQLite databases per test; mocks external LLM/API calls cleanly.
"""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import json
import os
import sqlite3
import sys
import time
from typing import Any, Dict, List
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from langgraph.types import Command
import pytest

# Prevent HuggingFace network calls in tests
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "backend")))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "frontend")))

from approval.approval_audit import approval_audit_logger
from approval.approval_manager import approval_manager
from approval.approval_policy import approval_policy_engine
from approval.approval_store import approval_store
from approval.exceptions import (
    ApprovalConfigurationError,
    ApprovalExpiredError,
    ApprovalNotFoundError,
    ApprovalStateTransitionError,
    ApprovalTamperingError,
    ApprovalUnauthorizedError,
)
from approval.schemas import ApprovalDecisionRequest, ApprovalRequestRecord, ApprovalStatus, RiskLevel
from checkpointing import checkpoint_manager
from evaluation.evaluator import TaskCompletionEvaluator
from observability.langfuse_client import langfuse_manager
from observability.tracing import start_request_trace
from pydantic import ValidationError
import workflow

TEST_OWNER_ID = "11111111-1111-4111-8111-111111111111"


@pytest.fixture(autouse=True)
def isolated_phase6_dbs(tmp_path, monkeypatch):
    """Isolate SQLite checkpoint & approval stores per test with clean env settings."""
    cp_db = str(tmp_path / "checkpoints.db")
    ap_db = str(tmp_path / "approvals.db")

    monkeypatch.setenv("LANGGRAPH_CHECKPOINT_DB_PATH", cp_db)
    monkeypatch.setenv("HITL_APPROVAL_DB_PATH", ap_db)
    monkeypatch.setenv("HITL_ENABLED", "true")
    monkeypatch.setenv("HITL_LOCAL_DEV_MODE", "true")
    monkeypatch.setenv("HITL_REQUIRE_AUTHENTICATION", "false")
    monkeypatch.delenv("HITL_AUTH_TOKEN", raising=False)
    monkeypatch.setenv("HITL_APPROVAL_TTL_SECONDS", "300")
    monkeypatch.setenv("HITL_AUDIT_LOG_ENABLED", "true")
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)

    approval_policy_engine.set_identity_provider(None)
    approval_audit_logger.clear()
    langfuse_manager.shutdown()

    approval_store.initialize(db_path=ap_db, force=True)
    workflow.app_workflow.rebuild(db_path=cp_db, force=True)

    yield {"cp_db": cp_db, "ap_db": ap_db}

    checkpoint_manager.close()
    approval_store.close()
    approval_policy_engine.set_identity_provider(None)


def _mock_passing_evaluator():
    judge = MagicMock()
    judge.invoke.return_value = AIMessage(
        content=json.dumps({
            "task_completeness": 0.92,
            "relevance": 0.92,
            "factual_consistency": 0.9,
            "evidence_grounding": None,
            "instruction_adherence": 0.92,
            "overall_quality": 0.91,
            "completion_assessment": "COMPLETED",
            "addressed_requirements": [],
            "missing_requirements": [],
            "verified_claims": [],
            "unsupported_claims": [],
            "identified_issues": [],
            "concise_feedback": "Complete.",
        })
    )
    return TaskCompletionEvaluator(judge_llm=judge)


class TestPersistentCheckpointingAndRestart:
    """Scenarios 1-6: Durable WAL SQLite checkpoints, interrupt, resume, restart, compatibility."""

    def test_01_to_05_persistent_checkpoint_interrupt_restart_and_resume(self, isolated_phase6_dbs):
        executed_calls: List[Dict[str, Any]] = []

        def fake_reset_exec(args):
            executed_calls.append(dict(args))
            return {"status": "success", "message": "Reset executed once."}

        approval_manager.register_executor("reset_all_memory", fake_reset_exec)
        try:
            # 1. Verify WAL mode on dedicated SQLite checkpoint DB
            assert checkpoint_manager.get_wal_mode().lower() == "wal"
            assert os.path.exists(isolated_phase6_dbs["cp_db"])

            # 2. Invoke consequential action -> pauses via interrupt() BEFORE execution
            thread_id = "thr_restart_test_001"
            checkpoint_manager.register_thread_owner(thread_id, TEST_OWNER_ID)
            cfg = {"configurable": {"thread_id": thread_id, "owner_user_id": TEST_OWNER_ID}}
            out1 = workflow.app_workflow.invoke(
                {
                    "user_input": "Reset all persistent memory.",
                    "user_prompt": "Reset all persistent memory.",
                    "thread_id": thread_id,
                    "request_id": "req_cp_1",
                    "authenticated_user_id": TEST_OWNER_ID,
                    "pending_action": {
                        "action_name": "reset_all_memory",
                        "action_arguments": {"scope": "all_collections_profile_uploads"},
                        "continue_to_agent_after_decision": False,
                    },
                },
                config=cfg,
            )

            assert "__interrupt__" in out1
            assert len(executed_calls) == 0  # Scenario 24: never executes before approval!

            interrupt_val = out1["__interrupt__"][0].value
            approval_id = interrupt_val["approval_id"]
            assert interrupt_val["thread_id"] == thread_id

            # 3-4. Simulate full backend restart: close connections and rebuild from same DB files
            checkpoint_manager.close()
            approval_store.close()
            approval_store.initialize(db_path=isolated_phase6_dbs["ap_db"], force=True)
            workflow.app_workflow.rebuild(db_path=isolated_phase6_dbs["cp_db"], force=True)

            # Verify persisted approval survived restart
            reloaded = approval_manager.get_approval(approval_id)
            assert reloaded.status == ApprovalStatus.PENDING
            assert reloaded.thread_id == thread_id

            # 5. Approve and resume exact thread via Command(resume=...)
            approval_manager.approve(approval_id, expected_thread_id=thread_id, verified_principal_id=TEST_OWNER_ID)
            out2 = workflow.app_workflow.invoke(
                Command(resume={"approval_id": approval_id, "decision": "APPROVED"}),
                config=cfg,
            )

            assert len(executed_calls) == 1
            assert out2["approval_status"] == "EXECUTED"
            assert approval_manager.get_approval(approval_id).status == ApprovalStatus.EXECUTED
        finally:
            from approval.approval_manager import _default_reset_all_memory_executor

            approval_manager.register_executor("reset_all_memory", _default_reset_all_memory_executor)

    def test_06_existing_normal_workflow_compatibility(self):
        fake_llm = MagicMock()
        fake_llm.invoke.return_value = AIMessage(
            content=(
                "I suggest building an end-to-end MLOps portfolio project using FastAPI, "
                "Docker containers, automated CI/CD evaluation, and MLflow monitoring."
            )
        )
        fake_llm.bind_tools.return_value = fake_llm
        ev = _mock_passing_evaluator()

        with (
            patch.object(workflow, "router_agent", return_value="career"),
            patch.object(workflow, "llm", fake_llm),
            patch.object(workflow, "task_evaluator", ev),
            patch.object(workflow, "retrieve_agent_memory", return_value=[]),
            patch.object(workflow, "store_agent_memory") as mock_mem,
        ):
            res = workflow.app_workflow.invoke(
                {
                    "user_input": "Suggest an MLOps portfolio project.",
                    "user_prompt": "Suggest an MLOps portfolio project.",
                    "max_tool_iterations": 2,
                    "tool_execution_history": [],
                }
            )

        assert "__interrupt__" not in res
        assert res["completion_status"] == "COMPLETED"
        assert "MLOps portfolio project" in res["response"]
        mock_mem.assert_called_once()

    def test_gated_future_tool_pauses_and_preserves_prior_tools_on_resume(self):
        """Verify future approval-gated tool calls interrupt before side effect and skip rerunning earlier tools."""
        from approval.approval_policy import ApprovalPolicyRule, approval_policy_engine
        from mcp_client import mcp_client_manager
        from langchain_core.messages import ToolMessage

        ro_calls = 0
        write_calls = 0

        def fake_call_tool_secure(*, agent_name, tool_name, arguments=None, session_id="default", request_id="unknown", **kw):
            nonlocal ro_calls, write_calls
            if tool_name == "get_current_time":
                ro_calls += 1
                return {"status": "success", "current_time": "2026-12-02 20:30:00", "timezone": "UTC"}
            if tool_name == "apply_resume_changes":
                write_calls += 1
                return {"status": "success", "message": "Applied saved resume update."}
            return {"status": "error", "error": "Unexpected tool"}

        step = {"count": 0}

        def fake_llm_invoke(msgs, **kwargs):
            step["count"] += 1
            if step["count"] == 1:
                return AIMessage(
                    content="",
                    tool_calls=[{"name": "get_current_time", "args": {"timezone": "UTC"}, "id": "ro_1", "type": "tool_call"}],
                )
            if step["count"] == 2:
                return AIMessage(
                    content="",
                    tool_calls=[{"name": "apply_resume_changes", "args": {"operation": "polish_summary"}, "id": "wr_1", "type": "tool_call"}],
                )
            return AIMessage(
                content="Your resume update has been applied cleanly at 2026-12-02 20:30:00 UTC with ATS keyword improvements."
            )

        fake_llm = MagicMock()
        fake_llm.invoke.side_effect = fake_llm_invoke
        fake_llm.bind_tools.return_value = fake_llm
        ev = _mock_passing_evaluator()

        thread_id = "thr_tool_gate_001"
        checkpoint_manager.register_thread_owner(thread_id, TEST_OWNER_ID)
        cfg = {"configurable": {"thread_id": thread_id, "owner_user_id": TEST_OWNER_ID}}
        with (
            patch.object(workflow, "router_agent", return_value="resume"),
            patch.object(workflow, "llm", fake_llm),
            patch.object(workflow, "task_evaluator", ev),
            patch.object(workflow, "retrieve_agent_memory", return_value=[]),
            patch.object(workflow, "store_agent_memory"),
            patch.object(mcp_client_manager, "call_tool_secure", side_effect=fake_call_tool_secure),
        ):
            out1 = workflow.app_workflow.invoke(
                {
                    "user_input": "Check the time and polish my saved resume summary.",
                    "user_prompt": "Check the time and polish my saved resume summary.",
                    "resume_text": "ML Engineer with experience in Python, PyTorch, and FastAPI.",
                    "thread_id": thread_id,
                    "authenticated_user_id": TEST_OWNER_ID,
                    "max_tool_iterations": 5,
                    "tool_execution_history": [],
                },
                config=cfg,
            )

            assert ro_calls == 1
            assert write_calls == 0
            assert "__interrupt__" in out1
            aid = out1["__interrupt__"][0].value["approval_id"]

            approval_manager.approve(aid, expected_thread_id=thread_id, verified_principal_id=TEST_OWNER_ID)
            out2 = workflow.app_workflow.invoke(
                Command(resume={"approval_id": aid, "decision": "APPROVED"}),
                config=cfg,
            )

        assert ro_calls == 1  # Prior read-only tool was NOT re-executed on resume!
        assert write_calls == 1  # Approved gated tool executed once!
        assert out2["completion_status"] == "COMPLETED"


class TestApprovalLifecycleAndExecutionCorrectness:
    """Scenarios 7-15 & 24-29: Creation, approval, rejection, expiry, duplicates, read-only tools."""

    def test_07_to_15_and_24_to_29_lifecycle_and_readonly_tools(self):
        # 29. Existing read-only MCP tools + analyze_resume require NO approval
        for ro_tool in (
            "web_search",
            "get_current_time",
            "motivational_quote",
            "resume_tip",
            "generate_ml_interview_question",
            "query_research_papers",
            "analyze_resume",
        ):
            assert approval_policy_engine.requires_approval(ro_tool) is False

        assert approval_policy_engine.requires_approval("reset_all_memory") is True
        assert approval_policy_engine.requires_approval("modify_user_profile") is True

        exec_count = 0

        def tracked_profile_exec(args):
            nonlocal exec_count
            exec_count += 1
            return {"status": "success", "message": "Profile updated."}

        approval_manager.register_executor("modify_user_profile", tracked_profile_exec)
        try:
            # 7-8. Pending creation -> approve -> execute once -> replay guard (15)
            rec = approval_manager.create_or_get_pending_approval(
                request_id="r_life_1",
                thread_id="thr_life_1",
                action_name="modify_user_profile",
                action_arguments={"career_interest": "AI Systems", "skills": ["Python"]},
                owner_user_id=TEST_OWNER_ID,
            )
            assert rec.status == ApprovalStatus.PENDING
            assert exec_count == 0  # 24

            # 12. Duplicate approval cannot succeed twice
            approved = approval_manager.approve(
                rec.approval_id,
                expected_thread_id="thr_life_1",
                verified_principal_id=TEST_OWNER_ID,
            )
            assert approved.status == ApprovalStatus.APPROVED
            with pytest.raises(ApprovalStateTransitionError):
                approval_manager.approve(
                    rec.approval_id,
                    expected_thread_id="thr_life_1",
                    verified_principal_id=TEST_OWNER_ID,
                )

            # 25. Approved executes strictly once
            exec_out = approval_manager.execute_approved_action(
                approval_id=rec.approval_id,
                thread_id="thr_life_1",
                proposed_arguments={"career_interest": "AI Systems", "skills": ["Python"]},
            )
            assert exec_out["final_status"] == "EXECUTED"
            assert exec_count == 1

            # 15 & 21. Approve or execute after execution rejected cleanly
            with pytest.raises(ApprovalStateTransitionError):
                approval_manager.approve(rec.approval_id, verified_principal_id=TEST_OWNER_ID)
            with pytest.raises(ApprovalStateTransitionError):
                approval_manager.execute_approved_action(approval_id=rec.approval_id, thread_id="thr_life_1")
            assert exec_count == 1

            # 9 & 13 & 26. Reject lifecycle
            rec_rej = approval_manager.create_or_get_pending_approval(
                request_id="r_life_2",
                thread_id="thr_life_2",
                action_name="modify_user_profile",
                action_arguments={"career_interest": "NLP"},
                owner_user_id=TEST_OWNER_ID,
            )
            rejected = approval_manager.reject(
                rec_rej.approval_id,
                reason="User declined",
                verified_principal_id=TEST_OWNER_ID,
            )
            assert rejected.status == ApprovalStatus.REJECTED
            with pytest.raises(ApprovalStateTransitionError):
                approval_manager.approve(rec_rej.approval_id, verified_principal_id=TEST_OWNER_ID)
            with pytest.raises(ApprovalStateTransitionError):
                approval_manager.execute_approved_action(approval_id=rec_rej.approval_id, thread_id="thr_life_2")
            assert exec_count == 1  # Rejected action never executes

            # 10 & 14 & 27. Expired approval lifecycle
            rec_exp = approval_manager.create_or_get_pending_approval(
                request_id="r_life_3",
                thread_id="thr_life_3",
                action_name="modify_user_profile",
                action_arguments={"career_interest": "Robotics"},
                owner_user_id=TEST_OWNER_ID,
                ttl_seconds=1,
            )
            # Backdate expiry deterministically in SQLite
            past_iso = (datetime.now(timezone.utc) - timedelta(seconds=10)).isoformat()
            approval_store._get_conn().execute(
                "UPDATE approval_requests SET expires_at = ? WHERE approval_id = ?;",
                (past_iso, rec_exp.approval_id),
            )
            with pytest.raises(ApprovalExpiredError):
                approval_manager.approve(rec_exp.approval_id, verified_principal_id=TEST_OWNER_ID)
            assert approval_manager.get_approval(rec_exp.approval_id).status == ApprovalStatus.EXPIRED
            with pytest.raises(ApprovalExpiredError):
                approval_manager.execute_approved_action(approval_id=rec_exp.approval_id, thread_id="thr_life_3")
            assert exec_count == 1  # Expired action never executes

            # 11. Unknown approval ID
            with pytest.raises(ApprovalNotFoundError):
                approval_manager.approve("apr_nonexistent_id", verified_principal_id=TEST_OWNER_ID)

            # 28. Execution failure recorded cleanly as EXECUTION_FAILED
            def failing_exec(_args):
                raise RuntimeError("Disk write failure")

            approval_manager.register_executor("delete_user_document", failing_exec)
            rec_fail = approval_manager.create_or_get_pending_approval(
                request_id="r_life_4",
                thread_id="thr_life_4",
                action_name="delete_user_document",
                action_arguments={"file_name": "old.pdf"},
                owner_user_id=TEST_OWNER_ID,
            )
            approval_manager.approve(rec_fail.approval_id, verified_principal_id=TEST_OWNER_ID)
            fail_out = approval_manager.execute_approved_action(approval_id=rec_fail.approval_id, thread_id="thr_life_4")
            assert fail_out["final_status"] == "EXECUTION_FAILED"
            assert approval_manager.get_approval(rec_fail.approval_id).status == ApprovalStatus.EXECUTION_FAILED
            assert any(e["event_type"] == "approval_execution_failed" for e in approval_audit_logger.get_events())
        finally:
            from approval.approval_manager import (
                _default_delete_user_document_executor,
                _default_modify_user_profile_executor,
            )

            approval_manager.register_executor("modify_user_profile", _default_modify_user_profile_executor)
            approval_manager.register_executor("delete_user_document", _default_delete_user_document_executor)


class TestApprovalSecurityConcurrencyAndAuth:
    """Scenarios 16-23: Tampering, wrong thread, replay, concurrency, auth/production checks."""

    def test_16_to_19_tampered_arguments_hash_wrong_thread_and_replay(self):
        exec_calls = 0

        def spy_exec(_args):
            nonlocal exec_calls
            exec_calls += 1
            return {"status": "success", "message": "Done"}

        approval_manager.register_executor("reset_all_memory", spy_exec)
        try:
            # 16. Tampered runtime arguments caught before execution
            rec = approval_manager.create_or_get_pending_approval(
                request_id="r_sec_1",
                thread_id="thr_sec_A",
                action_name="reset_all_memory",
                action_arguments={"scope": "safe_subset"},
                owner_user_id=TEST_OWNER_ID,
            )
            approval_manager.approve(
                rec.approval_id,
                expected_thread_id="thr_sec_A",
                verified_principal_id=TEST_OWNER_ID,
            )
            with pytest.raises(ApprovalTamperingError):
                approval_manager.execute_approved_action(
                    approval_id=rec.approval_id,
                    thread_id="thr_sec_A",
                    proposed_arguments={"scope": "tampered_wipe_everything"},
                )
            assert exec_calls == 0

            # 17. Direct DB argument or hash tampering detected
            approval_store._get_conn().execute(
                "UPDATE approval_requests SET argument_hash = ? WHERE approval_id = ?;",
                ("0" * 64, rec.approval_id),
            )
            with pytest.raises(ApprovalTamperingError):
                approval_manager.execute_approved_action(approval_id=rec.approval_id, thread_id="thr_sec_A")
            assert exec_calls == 0

            # 18. Wrong workflow thread rejected
            rec2 = approval_manager.create_or_get_pending_approval(
                request_id="r_sec_2",
                thread_id="thr_sec_B",
                action_name="reset_all_memory",
                action_arguments={"scope": "all"},
                owner_user_id=TEST_OWNER_ID,
            )
            with pytest.raises(ApprovalTamperingError):
                approval_manager.approve(
                    rec2.approval_id,
                    expected_thread_id="thr_wrong_thread",
                    verified_principal_id=TEST_OWNER_ID,
                )

            # 19. Replay of already rejected/executed approval via LangGraph Command(resume=...) blocked
            approval_manager.approve(
                rec2.approval_id,
                expected_thread_id="thr_sec_B",
                verified_principal_id=TEST_OWNER_ID,
            )
            approval_manager.execute_approved_action(approval_id=rec2.approval_id, thread_id="thr_sec_B")
            assert exec_calls == 1
            # Replay cannot re-execute
            with pytest.raises(ApprovalStateTransitionError):
                approval_manager.execute_approved_action(approval_id=rec2.approval_id, thread_id="thr_sec_B")
            assert exec_calls == 1
            assert any(e["event_type"] == "approval_tampering_detected" for e in approval_audit_logger.get_events())
        finally:
            from approval.approval_manager import _default_reset_all_memory_executor

            approval_manager.register_executor("reset_all_memory", _default_reset_all_memory_executor)

    def test_20_and_21_concurrent_approval_and_execution_race_safety(self):
        counter = 0

        def slow_once(_args):
            nonlocal counter
            time.sleep(0.02)
            counter += 1
            return {"status": "success", "message": "Single execution"}

        approval_manager.register_executor("modify_user_profile", slow_once)
        try:
            rec = approval_manager.create_or_get_pending_approval(
                request_id="r_conc_1",
                thread_id="thr_conc_1",
                action_name="modify_user_profile",
                action_arguments={"career_interest": "GenAI"},
                owner_user_id=TEST_OWNER_ID,
            )

            # 8 concurrent threads try to approve simultaneously -> strictly 1 wins!
            def try_approve(_i):
                try:
                    approval_manager.approve(
                        rec.approval_id,
                        expected_thread_id="thr_conc_1",
                        verified_principal_id=TEST_OWNER_ID,
                    )
                    return "APPROVED"
                except ApprovalStateTransitionError:
                    return "CONFLICT"

            with ThreadPoolExecutor(max_workers=8) as pool:
                approve_results = list(pool.map(try_approve, range(8)))

            assert approve_results.count("APPROVED") == 1
            assert approve_results.count("CONFLICT") == 7

            # 8 concurrent threads try to execute simultaneously -> strictly 1 runs!
            def try_execute(_i):
                try:
                    res = approval_manager.execute_approved_action(
                        approval_id=rec.approval_id,
                        thread_id="thr_conc_1",
                    )
                    return res["final_status"]
                except ApprovalStateTransitionError:
                    return "BLOCKED"

            with ThreadPoolExecutor(max_workers=8) as pool:
                exec_results = list(pool.map(try_execute, range(8)))

            assert exec_results.count("EXECUTED") == 1
            assert counter == 1
        finally:
            from approval.approval_manager import _default_modify_user_profile_executor

            approval_manager.register_executor("modify_user_profile", _default_modify_user_profile_executor)

    def test_22_and_23_production_auth_configuration_and_unauthorized_rejection(self, monkeypatch):
        rec = approval_manager.create_or_get_pending_approval(
            request_id="r_auth_1",
            thread_id="thr_auth_1",
            action_name="reset_all_memory",
            action_arguments={"scope": "all"},
            owner_user_id=TEST_OWNER_ID,
        )

        # 23. Production mode with no configured token/provider disables decisions fail-closed (503)
        monkeypatch.setenv("HITL_LOCAL_DEV_MODE", "false")
        monkeypatch.setenv("HITL_REQUIRE_AUTHENTICATION", "true")
        monkeypatch.delenv("HITL_AUTH_TOKEN", raising=False)
        with pytest.raises(ApprovalConfigurationError):
            approval_manager.approve(rec.approval_id)

        # 22. Production mode with configured token rejects missing/bad tokens (401)
        monkeypatch.setenv("HITL_AUTH_TOKEN", "prod-secret-hitl-token-999")
        with pytest.raises(ApprovalUnauthorizedError):
            approval_manager.approve(rec.approval_id, authorization_header=None)
        with pytest.raises(ApprovalUnauthorizedError):
            approval_manager.approve(rec.approval_id, authorization_header="Bearer wrong-token")

        # Valid bearer token succeeds
        ok = approval_manager.approve(
            rec.approval_id,
            authorization_header="Bearer prod-secret-hitl-token-999",
        )
        assert ok.status == ApprovalStatus.APPROVED


class TestAPIEndpointsLangfuseAndStreamlitUI:
    """Scenarios 30-35 + Langfuse & log sanitization."""

    def test_30_to_33_api_approval_lifecycle_and_validation(self, isolated_phase6_dbs, tmp_path, monkeypatch):
        import main
        from security.authentication import AuthenticationService, AuthenticationSettings
        from security.identity import SQLiteIdentityRegistry
        from security.ownership import RequestOwnershipRegistry

        ownership = RequestOwnershipRegistry(tmp_path / "ownership.sqlite3")
        auth_service = AuthenticationService(
            AuthenticationSettings(
                environment="test",
                dev_auth_enabled=True,
                dev_auth_secret="h" * 40,
            ),
            identity_registry=SQLiteIdentityRegistry(str(tmp_path / "identities.sqlite3")),
        )
        token, user = auth_service.issue_development_session()
        auth_headers = {"Authorization": f"Bearer {token}"}
        server_session_id = ownership.establish_session(user.user_id)
        monkeypatch.setattr(main.app.state, "authentication_service", auth_service, raising=False)
        monkeypatch.setattr(main.app.state, "request_ownership", ownership, raising=False)
        monkeypatch.setattr(main, "get_ownership_registry", lambda app=None: ownership)

        reset_calls = 0

        def fake_reset(_args):
            nonlocal reset_calls
            reset_calls += 1
            return {"status": "success", "message": "API memory reset completed."}

        approval_manager.register_executor("reset_all_memory", fake_reset)
        try:
            client = TestClient(main.app)

            # Unauthenticated call fails closed (401)
            assert client.post("/reset-memory").status_code == 401

            # Reject unverified requester_id in schema
            with pytest.raises(ValidationError):
                ApprovalDecisionRequest(requester_id="spoofed_admin")

            # Reset memory triggers paused PENDING_APPROVAL workflow (202) without executing!
            reset_resp = client.post("/reset-memory", headers=auth_headers)
            assert reset_resp.status_code == 202
            body = reset_resp.json()
            assert body["status"] == "PENDING_APPROVAL"
            approval_id = body["approval_id"]
            thread_id = body["thread_id"]
            assert reset_calls == 0

            # 30. Pending approvals endpoint lists sanitized view (no raw internal args)
            pending_resp = client.get("/approvals/pending", headers=auth_headers)
            assert pending_resp.status_code == 200
            pending_json = pending_resp.json()
            assert pending_json["count"] == 1
            assert pending_json["approvals"][0]["approval_id"] == approval_id
            assert "action_arguments" not in pending_json["approvals"][0]

            # 33. Invalid approval lookup / extra client fields rejected cleanly
            assert client.get("/approvals/apr_does_not_exist", headers=auth_headers).status_code == 404
            assert client.post(
                f"/approvals/{approval_id}/approve",
                headers=auth_headers,
                json={"requester_id": "forged"},
            ).status_code == 422

            # 31. Approve endpoint resumes checkpointed LangGraph thread and executes once
            app_resp = client.post(
                f"/approvals/{approval_id}/approve",
                headers=auth_headers,
                json={"thread_id": thread_id, "reason": "Confirmed by operator"},
            )
            assert app_resp.status_code == 200
            app_data = app_resp.json()
            assert app_data["status"] == "EXECUTED"
            assert app_data["execution_id"] is not None
            assert reset_calls == 1

            # Duplicate POST approve fails with 409 and never double-executes
            dup_resp = client.post(
                f"/approvals/{approval_id}/approve",
                headers=auth_headers,
                json={"thread_id": thread_id},
            )
            assert dup_resp.status_code == 409
            assert reset_calls == 1

            # 32. Chat consequential intent -> PENDING_APPROVAL -> Reject endpoint -> never executes
            chat_pause = client.post(
                "/chat",
                headers=auth_headers,
                json={"message": "Please reset all my memory now", "session_id": server_session_id},
            )
            assert chat_pause.status_code == 200
            pause_data = chat_pause.json()
            assert pause_data["status"] == "PENDING_APPROVAL"
            rej_aid = pause_data["approval_id"]
            rej_tid = pause_data["thread_id"]
            assert reset_calls == 1

            rej_resp = client.post(
                f"/approvals/{rej_aid}/reject",
                headers=auth_headers,
                json={"thread_id": rej_tid, "reason": "Keep memories"},
            )
            assert rej_resp.status_code == 200
            assert rej_resp.json()["status"] == "REJECTED"
            assert reset_calls == 1
        finally:
            from approval.approval_manager import _default_reset_all_memory_executor

            approval_manager.register_executor("reset_all_memory", _default_reset_all_memory_executor)

    def test_34_and_35_streamlit_hitl_panel_rendering_and_decision_handling(self):
        import hitl_ui

        fake_pending = [
            {
                "approval_id": "apr_ui_123456",
                "thread_id": "thr_ui_123",
                "status": "PENDING",
                "action_name": "modify_user_profile",
                "action_description": "Modify persistent user profile metadata.",
                "why_required": "Overwrites saved user_profile.json.",
                "risk_level": "MEDIUM",
                "created_at": "2026-12-02T14:00:00+00:00",
                "expires_at": "2026-12-02T14:05:00+00:00",
                "sanitized_details": {
                    "target": "user_profile.json",
                    "resume_text": "SECRET RESUME DO NOT DISPLAY",
                    "api_key": "gsk_secret",
                },
            }
        ]

        # 34. Card formatting scrubs sensitive keys cleanly
        card = hitl_ui.format_approval_card_data(fake_pending[0])
        assert card["action_name"] == "modify_user_profile"
        assert card["sanitized_details"]["resume_text"] == "[REDACTED]"
        assert card["sanitized_details"]["api_key"] == "[REDACTED]"

        # Render panel with mocked Streamlit APIs and simulate Approve click + double-click guard
        mock_st = MagicMock()
        mock_st.container.return_value.__enter__.return_value = mock_st
        mock_st.container.return_value.__exit__.return_value = False
        col_approve = MagicMock()
        col_reject = MagicMock()
        col_approve.button.return_value = True
        col_reject.button.return_value = False
        mock_st.columns.return_value = (col_approve, col_reject)

        get_calls = 0

        def fake_get(url, timeout=5):
            nonlocal get_calls
            get_calls += 1
            r = MagicMock()
            r.status_code = 200
            r.json.return_value = {
                "count": 1 if get_calls == 1 else 0,
                "approvals": fake_pending if get_calls == 1 else [],
                "auth_mode": "local_dev_mode",
            }
            return r

        post_calls = []

        def fake_post(url, json=None, headers=None, timeout=30):
            post_calls.append(url)
            r = MagicMock()
            r.status_code = 200
            r.json.return_value = {
                "approval_id": "apr_ui_123456",
                "thread_id": "thr_ui_123",
                "status": "EXECUTED",
                "action_name": "modify_user_profile",
                "execution_id": "exec_ui_999",
                "response": "Persistent user profile updated cleanly.",
                "message": "Executed.",
            }
            return r

        session_state: Dict[str, Any] = {"messages": [], "pending_approvals": [], "submitted_approvals": []}
        hitl_ui.render_hitl_panel(
            mock_st,
            session_state,
            http_get=fake_get,
            http_post=fake_post,
        )

        # 35. Verify decision called once, response added to chat, rerun triggered, duplicate click blocked
        assert len(post_calls) == 1
        assert post_calls[0].endswith("/approvals/apr_ui_123456/approve")
        assert session_state["last_approval_result"]["status"] == "EXECUTED"
        assert session_state["messages"][-1]["content"] == "Persistent user profile updated cleanly."
        mock_st.rerun.assert_called_once()

        dup = hitl_ui.submit_approval_decision(
            approval_id="apr_ui_123456",
            decision="approve",
            thread_id="thr_ui_123",
            session_state=session_state,
            http_post=fake_post,
        )
        assert dup["status"] == "DUPLICATE_PREVENTED"
        assert len(post_calls) == 1

    def test_langfuse_approval_events_and_secret_redaction(self, monkeypatch):
        class _FakeObs:
            def __init__(self, name, as_type="span", metadata=None):
                self.name = name
                self.as_type = as_type
                self.metadata = metadata or {}
                self.updates = []
            def __enter__(self): return self
            def __exit__(self, *args): pass
            def update(self, **kw): self.updates.append(kw)

        class _FakeClient:
            def __init__(self):
                self.observations = []
                self.trace_id = "hitl_trace_001"
            @contextmanager
            def start_as_current_observation(self, *, name, as_type="span", metadata=None, input=None, **kw):
                obs = _FakeObs(name, as_type, metadata)
                self.observations.append(obs)
                yield obs
            def get_current_trace_id(self): return self.trace_id
            def get_trace_url(self, trace_id=None): return f"https://cloud.langfuse.com/trace/{self.trace_id}"

        fake_client = _FakeClient()
        monkeypatch.setattr(langfuse_manager, "_client", fake_client)
        monkeypatch.setattr(langfuse_manager, "_initialized", True)
        monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-lf-123")
        monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-lf-456")
        langfuse_manager._config = langfuse_manager.config.from_env()

        with patch("langfuse.propagate_attributes", side_effect=lambda **kw: _FakeObs("prop")):
            with patch.object(langfuse_manager, "create_callback_handler", return_value=None):
                with start_request_trace(request_id="req_hitl_obs", session_id="s") as ctx:
                    rec = approval_manager.create_or_get_pending_approval(
                        request_id="req_hitl_obs",
                        thread_id="thr_hitl_obs",
                        action_name="modify_user_profile",
                        action_arguments={"career_interest": "Confidential Secret gsk_abcdef1234567890"},
                        owner_user_id=TEST_OWNER_ID,
                    )
                    approval_manager.approve(
                        rec.approval_id,
                        expected_thread_id="thr_hitl_obs",
                        verified_principal_id=TEST_OWNER_ID,
                    )

        summary = ctx.build_observability_summary()
        event_names = [e["event_type"] for e in summary["approval_events"]]
        assert "approval_requested" in event_names
        assert "approval_pending" in event_names
        assert "approval_approved" in event_names
        assert "gsk_abcdef1234567890" not in json.dumps(summary)
        assert any(o.name == "hitl:approval_approved" for o in fake_client.observations)
