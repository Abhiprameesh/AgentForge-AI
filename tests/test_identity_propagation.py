"""Isolated tests for Stage 2 authentication context and ownership boundaries."""

from pathlib import Path
import ast
import sys

import pytest
from fastapi import HTTPException

BACKEND_PATH = str(Path(__file__).parents[1] / "backend")
if BACKEND_PATH not in sys.path:
    sys.path.insert(0, BACKEND_PATH)

from security.ownership import RequestOwnershipRegistry

USER_A = "a1d57e4f-7b49-4308-910f-e7ca6d1079a3"
USER_B = "b2e68f50-8c5a-4419-a21f-f8db7e2180b4"


def test_session_is_created_by_backend_and_cannot_be_claimed_by_another_user(tmp_path):
    ownership = RequestOwnershipRegistry(tmp_path / "ownership.sqlite3")
    session_id = ownership.establish_session(USER_A)
    assert session_id
    assert ownership.establish_session(USER_A, session_id) == session_id
    with pytest.raises(HTTPException) as cross_user:
        ownership.establish_session(USER_B, session_id)
    assert cross_user.value.status_code == 404
    with pytest.raises(HTTPException) as unregistered:
        ownership.establish_session(USER_A, "client-chosen-id")
    assert unregistered.value.status_code == 404


def test_thread_ownership_rejects_unknown_and_cross_user_threads(tmp_path):
    ownership = RequestOwnershipRegistry(tmp_path / "ownership.sqlite3")
    ownership.register_thread("thread-a", USER_A)
    ownership.assert_thread_owner("thread-a", USER_A)
    assert ownership.owned_thread_ids(USER_A) == {"thread-a"}
    for thread_id in ("thread-a", "not-registered"):
        with pytest.raises(HTTPException) as denied:
            ownership.assert_thread_owner(thread_id, USER_B)
        assert denied.value.status_code == 404


def test_fastapi_private_routes_declare_authentication_dependencies():
    source = Path(__file__).parents[1].joinpath("backend", "main.py").read_text(encoding="utf-8")
    module = ast.parse(source)
    required = {
        "list_pending_approvals_endpoint": "require_permissions",
        "get_approval_endpoint": "require_permissions",
        "approve_action_endpoint": "require_permissions",
        "reject_action_endpoint": "require_permissions",
        "reset_memory_endpoint": "require_permissions",
        "chat": "require_permissions",
    }
    found = {}
    for node in module.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in required:
            found[node.name] = ast.unparse(node.args)
    assert set(found) == set(required)
    for route, dependency in required.items():
        assert dependency in found[route]


def test_langgraph_state_and_tool_execution_receive_server_identity_context():
    source = Path(__file__).parents[1].joinpath("backend", "workflow.py").read_text(encoding="utf-8")
    module = ast.parse(source)
    state = next(node for node in module.body if isinstance(node, ast.ClassDef) and node.name == "AgentState")
    assert any(isinstance(item, ast.AnnAssign) and getattr(item.target, "id", None) == "authenticated_user_id" for item in state.body)
    tool_node = next(
        node for node in module.body
        if isinstance(node, ast.FunctionDef) and node.name == "secure_tool_node"
    )
    assert "authenticated_user_id" in ast.unparse(tool_node)
    assert "user_id=" in ast.unparse(tool_node)


def test_verified_identity_reaches_tool_executor_without_becoming_tool_argument(monkeypatch):
    import types
    import mcp_client
    from security.request_context import get_authenticated_user_id

    manager = mcp_client.MCPClientManager.__new__(mcp_client.MCPClientManager)
    observed = []
    manager._raw_executors = {
        "safe_local_tool": lambda value: observed.append((value, get_authenticated_user_id())) or "ok"
    }
    monkeypatch.setattr(
        mcp_client,
        "get_timeout_config",
        lambda: types.SimpleNamespace(mcp_tool_timeout_seconds=2),
    )
    monkeypatch.setattr(mcp_client, "get_current_trace_context", lambda: None)

    def execute_tool(*, executor, arguments, **kwargs):
        return {"status": "success", "value": executor(**arguments)}

    monkeypatch.setattr(mcp_client.policy_engine, "execute_tool", execute_tool)
    result = manager.call_tool_secure(
        agent_name="career",
        tool_name="safe_local_tool",
        arguments={"value": "input"},
        session_id="session-owned-by-backend",
        request_id="request-123",
        user_id="opaque-user-uuid",
    )
    assert result["status"] == "success"
    assert observed == [("input", "opaque-user-uuid")]


def test_auth_trace_context_records_opaque_user_identifier_without_credentials():
    from observability.tracing import start_request_trace

    with start_request_trace(
        request_id="request-test",
        session_id="session-test",
        user_id="internal-opaque-123",
    ) as trace:
        metadata = trace.get_langchain_metadata()
    assert metadata["user_id"] == "internal-opaque-123"
    assert "token" not in metadata
    assert "subject" not in metadata

