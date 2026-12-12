"""
Phase 2 Verification Tests: Centralized Security, Tool Execution Guardrails,
Pydantic Input/Output Validation, Rate Limiting, Filesystem Security,
Network/Content Guards, Secret Redaction, and Security Audit Logging.
"""

import json
import os
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

# Prevent HuggingFace network hangs in offline/test environments
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "backend")))

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.graph import END

import mcp_server
from mcp_client import mcp_client_manager
from security.audit_logger import SecurityAuditLogger, audit_logger, redact_sensitive_text
from security.policy_engine import AGENT_TOOL_PERMISSIONS, PolicyEngine, policy_engine
from security.rate_limiter import RateLimiter
from security.validators import (
    FilesystemGuard,
    FilesystemSecurityError,
    TOOL_OUTPUT_SCHEMAS,
    sanitize_and_validate_output,
    validate_external_url,
    validate_tool_input,
)
from workflow import app_workflow, route_back_to_agent, secure_tool_node


@pytest.fixture
def isolated_engine(tmp_path):
    """Create an isolated PolicyEngine with dedicated limiter, auditor, and upload dir."""
    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)
    limiter = RateLimiter(
        window_seconds=60,
        default_tool_limit=10,
        agent_limit=20,
        session_limit=30,
        max_identical_calls=5,
        per_tool_limits={"web_search": 5, "get_current_time": 10},
    )
    auditor = SecurityAuditLogger(max_buffer=200)
    fs_guard = FilesystemGuard(upload_dir=str(upload_dir), max_file_size_bytes=1024 * 1024)
    engine = PolicyEngine(limiter=limiter, auditor=auditor, fs_guard=fs_guard)
    return engine, upload_dir, auditor, limiter, fs_guard


class TestAuthorizationAndPolicyEngine:
    """Tests 1-4 & 19: Authorization, default-deny, and execution prevention."""

    def test_01_authorized_tool_execution_succeeds(self, isolated_engine):
        engine, _, auditor, _, _ = isolated_engine
        res = engine.execute_tool(
            agent_name="career",
            tool_name="get_current_time",
            arguments={"timezone": "UTC"},
            session_id="sess_01",
            request_id="req_01",
        )
        assert res["status"] == "success"
        assert res["timezone"] == "UTC"
        events = auditor.get_recent_events()
        assert events[-1]["authorization_result"] == "ALLOW"
        assert events[-1]["execution_status"] == "SUCCESS"

    def test_02_unauthorized_agent_tool_rejected(self, isolated_engine):
        engine, _, auditor, _, _ = isolated_engine
        # resume agent is NOT allowed to execute generate_ml_interview_question or query_research_papers
        res = engine.execute_tool(
            agent_name="resume",
            tool_name="generate_ml_interview_question",
            arguments={"topic": "rag", "difficulty": "medium"},
            session_id="sess_02",
            request_id="req_02",
        )
        assert res["status"] == "error"
        assert res["failure_category"] == "unauthorized_tool_for_agent"
        events = auditor.get_recent_events()
        assert events[-1]["authorization_result"] == "DENY"
        assert events[-1]["execution_status"] == "DENIED"

    def test_03_unknown_tool_rejected(self, isolated_engine):
        engine, _, auditor, _, _ = isolated_engine
        res = engine.execute_tool(
            agent_name="career",
            tool_name="execute_shell_command",
            arguments={"cmd": "whoami"},
        )
        assert res["status"] == "error"
        assert res["failure_category"] == "unknown_tool"
        assert auditor.get_recent_events()[-1]["authorization_result"] == "DENY"

    def test_04_unknown_agent_rejected(self, isolated_engine):
        engine, _, auditor, _, _ = isolated_engine
        res = engine.execute_tool(
            agent_name="super_admin_agent",
            tool_name="get_current_time",
            arguments={"timezone": "UTC"},
        )
        assert res["status"] == "error"
        assert res["failure_category"] == "unknown_agent"
        assert auditor.get_recent_events()[-1]["authorization_result"] == "DENY"

    def test_19_denied_tool_never_reaches_implementation(self, isolated_engine):
        engine, _, _, _, _ = isolated_engine
        mock_executor = MagicMock(return_value={"status": "success", "quote": "hi", "author": "a"})

        # Unauthorized combination
        res = engine.execute_tool(
            agent_name="resume",
            tool_name="motivational_quote",
            arguments={"category": "general"},
            executor=mock_executor,
        )
        assert res["status"] == "error"
        mock_executor.assert_not_called()

        # Unknown agent
        res2 = engine.execute_tool(
            agent_name="evil",
            tool_name="motivational_quote",
            arguments={"category": "general"},
            executor=mock_executor,
        )
        assert res2["status"] == "error"
        mock_executor.assert_not_called()

        # Invalid arguments on authorized agent
        res3 = engine.execute_tool(
            agent_name="career",
            tool_name="motivational_quote",
            arguments={"category": "invalid_cat", "unexpected_arg": 123},
            executor=mock_executor,
        )
        assert res3["status"] == "error"
        mock_executor.assert_not_called()


class TestPydanticValidationAndNetworkSecurity:
    """Tests 5-8: Input validation, extra params, timezones, query limits, URL checks."""

    def test_05_malformed_tool_inputs_rejected(self, isolated_engine):
        engine, _, auditor, _, _ = isolated_engine
        # Wrong argument type (bool instead of int, non-dict args, empty query)
        res_empty = engine.execute_tool(
            agent_name="career",
            tool_name="web_search",
            arguments={"query": "   ", "max_results": 2},
        )
        assert res_empty["status"] == "error"
        assert res_empty["failure_category"] == "input_validation_error"

        res_bool_int = engine.execute_tool(
            agent_name="career",
            tool_name="web_search",
            arguments={"query": "LangGraph", "max_results": True},
        )
        assert res_bool_int["status"] == "error"
        assert res_bool_int["failure_category"] == "input_validation_error"

        res_oob = engine.execute_tool(
            agent_name="research",
            tool_name="query_research_papers",
            arguments={"query": "transformers", "top_k": 99},
        )
        assert res_oob["status"] == "error"
        assert res_oob["failure_category"] == "input_validation_error"
        assert auditor.get_recent_events()[-1]["execution_status"] == "VALIDATION_ERROR"

    def test_06_unexpected_parameters_rejected(self, isolated_engine):
        engine, _, _, _, _ = isolated_engine
        res = engine.execute_tool(
            agent_name="interview",
            tool_name="generate_ml_interview_question",
            arguments={"topic": "rag", "difficulty": "hard", "admin_override": True},
        )
        assert res["status"] == "error"
        assert res["failure_category"] == "input_validation_error"

    def test_07_invalid_timezones_rejected(self, isolated_engine):
        engine, _, _, _, _ = isolated_engine
        res = engine.execute_tool(
            agent_name="career",
            tool_name="get_current_time",
            arguments={"timezone": "Mars/Olympus_Mons"},
        )
        assert res["status"] == "error"
        assert res["failure_category"] == "input_validation_error"

        # Valid named IANA timezone succeeds
        res_ok = engine.execute_tool(
            agent_name="career",
            tool_name="get_current_time",
            arguments={"timezone": "Asia/Tokyo"},
        )
        assert res_ok["status"] == "success"
        assert res_ok["timezone"] == "Asia/Tokyo"

    def test_08_excessively_long_search_queries_rejected(self, isolated_engine):
        engine, _, _, _, _ = isolated_engine
        long_query = "A" * 501
        res = engine.execute_tool(
            agent_name="research",
            tool_name="web_search",
            arguments={"query": long_query, "max_results": 2},
        )
        assert res["status"] == "error"
        assert res["failure_category"] == "input_validation_error"

        # Unsafe URL schemes in query also rejected
        res_scheme = engine.execute_tool(
            agent_name="research",
            tool_name="web_search",
            arguments={"query": "file:///etc/passwd", "max_results": 2},
        )
        assert res_scheme["status"] == "error"
        assert res_scheme["failure_category"] == "input_validation_error"

    def test_network_url_guard_and_domain_policy(self):
        assert validate_external_url("http://127.0.0.1:8000/secret")[0] is False
        assert validate_external_url("http://169.254.169.254/latest/meta-data")[0] is False
        assert validate_external_url("http://localhost:8501")[0] is False
        assert validate_external_url("file:///C:/Windows/System32")[0] is False
        assert validate_external_url("https://arxiv.org/abs/1706.03762")[0] is True
        assert validate_external_url(
            "https://evil.example.com",
            allowed_domains={"arxiv.org"},
        )[0] is False
        assert validate_external_url(
            "https://arxiv.org/pdf/1706.03762",
            allowed_domains={"arxiv.org"},
        )[0] is True


class TestRateLimiting:
    """Tests 9-10: Enforcement and configurability of rate limits."""

    def test_09_rate_limits_enforced(self, isolated_engine):
        engine, _, auditor, _, _ = isolated_engine
        # Configure tight tool limit = 2, identical loop limit = 5 so tool limit hits on 3rd distinct call
        engine.limiter.configure(
            window_seconds=60,
            per_tool_limits={"get_current_time": 2},
            max_identical_calls=5,
        )
        r1 = engine.execute_tool(
            agent_name="career",
            tool_name="get_current_time",
            arguments={"timezone": "UTC"},
            session_id="rl_sess",
        )
        r2 = engine.execute_tool(
            agent_name="career",
            tool_name="get_current_time",
            arguments={"timezone": "Asia/Tokyo"},
            session_id="rl_sess",
        )
        r3 = engine.execute_tool(
            agent_name="career",
            tool_name="get_current_time",
            arguments={"timezone": "America/New_York"},
            session_id="rl_sess",
        )
        assert r1["status"] == "success"
        assert r2["status"] == "success"
        assert r3["status"] == "error"
        assert r3["failure_category"] == "rate_limit_per_tool"
        assert auditor.get_recent_events()[-1]["execution_status"] == "RATE_LIMITED"

        # Repeated identical call loop protection
        engine.limiter.reset()
        engine.limiter.configure(window_seconds=60, per_tool_limits={"motivational_quote": 10}, max_identical_calls=2)
        assert engine.execute_tool(agent_name="career", tool_name="motivational_quote", arguments={"category": "general"}, session_id="loop_s")["status"] == "success"
        assert engine.execute_tool(agent_name="career", tool_name="motivational_quote", arguments={"category": "general"}, session_id="loop_s")["status"] == "success"
        loop_blocked = engine.execute_tool(agent_name="career", tool_name="motivational_quote", arguments={"category": "general"}, session_id="loop_s")
        assert loop_blocked["status"] == "error"
        assert loop_blocked["failure_category"] == "rate_limit_identical_call_loop"

    def test_10_rate_limit_env_configuration_works(self, monkeypatch):
        monkeypatch.setenv("RATE_LIMIT_WINDOW_SECONDS", "120")
        monkeypatch.setenv("RATE_LIMIT_TOOL_WEB_SEARCH", "7")
        monkeypatch.setenv("RATE_LIMIT_AGENT_MAX", "11")
        monkeypatch.setenv("RATE_LIMIT_SESSION_MAX", "13")
        monkeypatch.setenv("RATE_LIMIT_MAX_IDENTICAL_CALLS", "2")

        custom_limiter = RateLimiter()
        assert custom_limiter.window_seconds == 120
        assert custom_limiter.per_tool_limits["web_search"] == 7
        assert custom_limiter.agent_limit == 11
        assert custom_limiter.session_limit == 13
        assert custom_limiter.max_identical_calls == 2


class TestFilesystemSecurity:
    """Tests 11-14: Path traversal, arbitrary reads, extensions, magic bytes, file sizes."""

    def test_11_path_traversal_rejected(self, isolated_engine):
        engine, upload_dir, auditor, _, _ = isolated_engine
        with pytest.raises(FilesystemSecurityError):
            engine.validate_file_access(str(upload_dir / ".." / ".env"), operation="analyze_resume")
        with pytest.raises(FilesystemSecurityError):
            engine.validate_file_access("../../backend/.env", operation="analyze_resume")
        assert auditor.get_recent_events()[-1]["execution_status"] == "FILESYSTEM_DENIED"

    def test_12_arbitrary_filesystem_access_prevented(self, isolated_engine, tmp_path):
        engine, _, _, _, _ = isolated_engine
        outside_pdf = tmp_path / "outside_secret.pdf"
        outside_pdf.write_bytes(b"%PDF-1.4\n1 0 obj\n<<>>\nendobj\n%%EOF")

        with pytest.raises(FilesystemSecurityError):
            engine.validate_file_access(str(outside_pdf), operation="store_research_paper")

        # Also check tools.analyze_resume rejects arbitrary paths
        from tools import analyze_resume
        out = analyze_resume.invoke({"document_id": "a9c319cc-508c-4c24-9652-75b177d70b47"})
        assert "Error" in out or "denied" in out.lower()

    def test_13_invalid_file_extensions_and_fake_pdf_rejected(self, isolated_engine):
        engine, upload_dir, _, _, _ = isolated_engine
        txt_file = upload_dir / "notes.txt"
        txt_file.write_text("hello")
        with pytest.raises(FilesystemSecurityError):
            engine.validate_file_access(str(txt_file))

        # Spoofed extension (.pdf without %PDF- magic bytes)
        spoofed = upload_dir / "malicious.pdf"
        spoofed.write_text("not actually a pdf")
        with pytest.raises(FilesystemSecurityError):
            engine.validate_file_access(str(spoofed))

        # Genuine minimal PDF header inside upload_dir succeeds
        valid_pdf = upload_dir / "valid_resume.pdf"
        valid_pdf.write_bytes(b"%PDF-1.4\n%Valid header\n")
        resolved = engine.validate_file_access(str(valid_pdf))
        assert os.path.realpath(str(valid_pdf)) == resolved

    def test_14_oversized_files_rejected(self, isolated_engine):
        engine, upload_dir, _, _, fs_guard = isolated_engine
        big_pdf = upload_dir / "huge.pdf"
        # fs_guard max is 1 MB in fixture; write 1.2 MB
        big_pdf.write_bytes(b"%PDF-1.4\n" + (b"0" * (1200 * 1024)))
        with pytest.raises(FilesystemSecurityError):
            engine.validate_file_access(str(big_pdf))


class TestOutputSanitizationAndAudit:
    """Tests 15-18: Output schema validation, truncation, secret redaction, audit logging."""

    def test_15_tool_outputs_follow_expected_schemas(self, isolated_engine, tmp_path, monkeypatch):
        import research_agent
        from security.request_context import authenticated_user_context

        engine, _, _, _, _ = isolated_engine
        test_user_id = "22222222-2222-4222-8222-222222222222"

        # Fail closed when private research retrieval is invoked without verified user context
        unauth_research = engine.execute_tool(
            agent_name="research",
            tool_name="query_research_papers",
            arguments={"query": "transformer attention", "top_k": 2},
        )
        assert unauth_research["status"] == "error"
        assert "Verified user context" in unauth_research["error"]

        class _FakeEmbedding:
            def tolist(self):
                return [1.0, 0.0]

        fake_model = MagicMock()
        fake_model.encode.return_value = _FakeEmbedding()
        fake_col = MagicMock()
        fake_col.query.return_value = {"documents": [["Attention mechanisms weigh sequence tokens dynamically."]]}
        monkeypatch.setattr(research_agent, "embedding_model", fake_model)
        monkeypatch.setattr(research_agent.embedding_service, "get_model", lambda: fake_model)
        monkeypatch.setattr(research_agent.embedding_service, "encode", lambda text: [1.0, 0.0])
        monkeypatch.setattr(research_agent, "get_collection", lambda: fake_col)

        # Test each local tool executes and validates against TOOL_OUTPUT_SCHEMAS under verified user context
        checks = [
            ("career", "get_current_time", {"timezone": "UTC"}),
            ("career", "motivational_quote", {"category": "career"}),
            ("resume", "resume_tip", {"category": "ats"}),
            ("interview", "generate_ml_interview_question", {"topic": "rag", "difficulty": "hard"}),
            ("research", "query_research_papers", {"query": "transformer attention", "top_k": 2}),
        ]
        with authenticated_user_context(test_user_id):
            for agent, tool_name, args in checks:
                res = engine.execute_tool(agent_name=agent, tool_name=tool_name, arguments=args)
                assert res["status"] == "success"
                validated = TOOL_OUTPUT_SCHEMAS[tool_name].model_validate(res)
                assert validated.status == "success"

        # Mocked web_search verifies untrusted framing and unsafe URL filtering
        mock_search = MagicMock(return_value={
            "status": "success",
            "query": "LangGraph docs",
            "count": 2,
            "results": [
                {"title": "Docs", "url": "https://langchain-ai.github.io/langgraph/", "content": "Official docs"},
                {"title": "Internal", "url": "http://127.0.0.1:8080/admin", "content": "Should be stripped"},
            ],
        })
        ws_res = engine.execute_tool(
            agent_name="career",
            tool_name="web_search",
            arguments={"query": "LangGraph docs", "max_results": 2},
            executor=mock_search,
        )
        assert ws_res["status"] == "success"
        assert ws_res["untrusted_content"] is True
        assert len(ws_res["results"]) == 1
        assert ws_res["results"][0]["url"] == "https://langchain-ai.github.io/langgraph/"

    def test_16_oversized_tool_responses_controlled(self, isolated_engine):
        engine, _, _, _, _ = isolated_engine
        huge_results = [
            {"title": f"Result {i}", "url": f"https://example.com/{i}", "content": "X" * 1800}
            for i in range(5)
        ]
        mock_search = MagicMock(return_value={
            "status": "success",
            "query": "large search",
            "count": 5,
            "results": huge_results,
        })
        res = engine.execute_tool(
            agent_name="career",
            tool_name="web_search",
            arguments={"query": "large search", "max_results": 5},
            executor=mock_search,
            max_output_chars=1500,
        )
        serialized = json.dumps(res)
        assert len(serialized) <= 1500
        assert res.get("truncated") is True

    def test_17_sensitive_information_not_exposed_in_errors(self, isolated_engine, monkeypatch):
        engine, _, auditor, _, _ = isolated_engine
        monkeypatch.setenv("GROQ_API_KEY", "gsk_super_secret_test_value_12345")
        monkeypatch.setenv("TAVILY_API_KEY", "tvly-secret_test_token_99999")

        def leaky_tool(**kwargs):
            raise RuntimeError("Upstream failed using key gsk_super_secret_test_value_12345 and tvly-secret_test_token_99999")

        res = engine.execute_tool(
            agent_name="career",
            tool_name="web_search",
            arguments={"query": "test", "max_results": 1},
            executor=leaky_tool,
        )
        assert res["status"] == "error"
        assert "gsk_super_secret_test_value_12345" not in res["error"]
        assert "tvly-secret_test_token_99999" not in res["error"]
        assert "[REDACTED_SECRET]" in res["error"]

        # Verify audit log also redacted it
        last_event = auditor.get_recent_events()[-1]
        assert "gsk_super_secret_test_value_12345" not in (last_event.get("details") or "")

    def test_18_security_events_recorded(self, isolated_engine):
        engine, _, auditor, _, _ = isolated_engine
        auditor.clear_events()

        engine.execute_tool(
            agent_name="interview",
            tool_name="get_current_time",
            arguments={"timezone": "UTC"},
            session_id="audit_sess",
            request_id="audit_req_1",
        )
        engine.execute_tool(
            agent_name="interview",
            tool_name="web_search",
            arguments={"query": "blocked"},
            session_id="audit_sess",
            request_id="audit_req_2",
        )

        events = auditor.get_recent_events()
        assert len(events) == 2
        assert events[0]["request_id"] == "audit_req_1"
        assert events[0]["session_id"] == "audit_sess"
        assert events[0]["authorization_result"] == "ALLOW"
        assert events[0]["execution_status"] == "SUCCESS"
        assert events[0]["duration_ms"] is not None

        assert events[1]["request_id"] == "audit_req_2"
        assert events[1]["authorization_result"] == "DENY"
        assert events[1]["execution_status"] == "DENIED"
        assert events[1]["failure_category"] == "unauthorized_tool_for_agent"


class TestLangGraphSecureToolNodeIntegration:
    """Verify manually injected or tampered tool calls in AgentState are blocked at runtime."""

    def test_tampered_agent_and_injected_tool_call_blocked_in_workflow(self):
        audit_logger.clear_events()

        # Simulate state where resume agent has a manually injected unauthorized tool call
        malicious_state = {
            "selected_agent": "resume",
            "session_id": "graph_sec_test",
            "request_id": "req_graph_1",
            "messages": [
                HumanMessage(content="Hi"),
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "query_research_papers",
                            "args": {"query": "secret paper", "top_k": 2},
                            "id": "injected_call_1",
                            "type": "tool_call",
                        }
                    ],
                ),
            ],
        }
        out = secure_tool_node(malicious_state)
        assert len(out["messages"]) == 1
        msg = out["messages"][0]
        assert isinstance(msg, ToolMessage)
        payload = json.loads(msg.content)
        assert payload["status"] == "error"
        assert payload["failure_category"] == "unauthorized_tool_for_agent"

        # Tampered unknown selected_agent must be denied AND routed to END
        tampered_state = {
            "selected_agent": "attacker_agent",
            "session_id": "graph_sec_test",
            "request_id": "req_graph_2",
            "messages": [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "get_current_time",
                            "args": {"timezone": "UTC"},
                            "id": "injected_call_2",
                            "type": "tool_call",
                        }
                    ],
                )
            ],
        }
        out2 = secure_tool_node(tampered_state)
        payload2 = json.loads(out2["messages"][0].content)
        assert payload2["status"] == "error"
        assert payload2["failure_category"] == "unknown_agent"
        assert route_back_to_agent(tampered_state) == END
