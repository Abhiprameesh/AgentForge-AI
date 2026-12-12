"""
Phase 3 Verification Tests: Langfuse Agent Tracing, Observability,
Token & Cost Accounting, Latency Metrics, Privacy Masking, and Fail-Open Behavior.
All external LLM & Langfuse network calls are mocked; no paid API keys required.
"""

from contextlib import contextmanager
import json
import os
import sys
from unittest.mock import MagicMock, patch
from uuid import uuid4

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, LLMResult
import pytest

# Prevent HuggingFace network calls in tests
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "backend")))

from mcp_client import mcp_client_manager
from observability.langfuse_client import LangfuseManager, langfuse_manager, sanitize_telemetry_data
from observability.tracing import (
    AgentForgeTelemetryCallback,
    calculate_cost_usd,
    extract_token_usage,
    get_current_trace_context,
    start_request_trace,
)
import research_agent
from security.audit_logger import audit_logger
from security.rate_limiter import rate_limiter
import workflow


class _FakeObservation:
    """In-memory fake Langfuse span/observation recording all updates."""

    def __init__(self, name: str, as_type: str = "span", metadata=None, input_data=None, trace_id="trace_fake_001"):
        self.name = name
        self.as_type = as_type
        self.metadata = metadata or {}
        self.input_data = input_data
        self.trace_id = trace_id
        self.updates = []
        self.ended = False

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.ended = True

    def update(self, **kwargs):
        self.updates.append(kwargs)
        return self

    def end(self):
        self.ended = True


class _FakeLangfuseClient:
    """Mock Langfuse SDK v5 client tracking root and child observations."""

    def __init__(self, base_url="https://cloud.langfuse.com", fail_on_start=False):
        self.base_url = base_url
        self.fail_on_start = fail_on_start
        self.observations = []
        self.flushed = False
        self.shut_down = False
        self.trace_id = "abc123def456trace"

    @contextmanager
    def start_as_current_observation(self, *, name, as_type="span", metadata=None, input=None, **kwargs):
        if self.fail_on_start:
            raise ConnectionError("Simulated Langfuse network outage")
        obs = _FakeObservation(
            name=name,
            as_type=as_type,
            metadata=metadata,
            input_data=input,
            trace_id=self.trace_id,
        )
        self.observations.append(obs)
        yield obs

    def get_current_trace_id(self):
        return self.trace_id

    def get_trace_url(self, *, trace_id=None):
        tid = trace_id or self.trace_id
        return f"{self.base_url}/trace/{tid}"

    def flush(self):
        self.flushed = True

    def shutdown(self):
        self.shut_down = True


@pytest.fixture(autouse=True)
def reset_observability_state(monkeypatch):
    """Ensure every test starts with clean environment and unpolluted singleton state."""
    for var in (
        "LANGFUSE_PUBLIC_KEY",
        "LANGFUSE_SECRET_KEY",
        "LANGFUSE_BASE_URL",
        "LANGFUSE_HOST",
        "LANGFUSE_ENABLED",
        "LANGFUSE_CAPTURE_CONTENT",
        "MODEL_INPUT_COST_PER_1M",
        "MODEL_OUTPUT_COST_PER_1M",
    ):
        monkeypatch.delenv(var, raising=False)
    langfuse_manager.shutdown()
    rate_limiter.reset()
    audit_logger.clear_events()
    yield
    langfuse_manager.shutdown()


def _activate_fake_langfuse(monkeypatch):
    fake_client = _FakeLangfuseClient()
    monkeypatch.setattr(langfuse_manager, "_client", fake_client)
    monkeypatch.setattr(langfuse_manager, "_initialized", True)
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-lf-123")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-lf-456")
    langfuse_manager._config = langfuse_manager.config.from_env()
    return fake_client


class TestLangfuseClientConfiguration:
    """Tests 1-3: Client initialization, missing credentials, and disable toggle."""

    def test_01_langfuse_client_initializes_correctly(self, monkeypatch):
        monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-lf-test-123")
        monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-lf-test-456")
        monkeypatch.setenv("LANGFUSE_BASE_URL", "http://localhost:3000")
        monkeypatch.setenv("LANGFUSE_ENABLED", "true")

        fake_instance = _FakeLangfuseClient(base_url="http://localhost:3000")
        with patch("langfuse.Langfuse", return_value=fake_instance) as mock_cls:
            mgr = LangfuseManager()
            client1 = mgr.initialize()
            client2 = mgr.get_client()

            assert client1 is fake_instance
            assert client2 is client1
            mock_cls.assert_called_once()
            assert mgr.is_active is True
            assert mgr.config.is_cloud is False
            mgr.shutdown()
            assert fake_instance.flushed is True
            assert fake_instance.shut_down is True

    def test_02_missing_credentials_do_not_crash(self):
        mgr = LangfuseManager()
        client = mgr.initialize()
        assert client is None
        assert mgr.is_active is False
        assert mgr.create_callback_handler() is None
        mgr.flush()
        mgr.shutdown()

    def test_03_tracing_can_be_disabled(self, monkeypatch):
        monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-lf-test-123")
        monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-lf-test-456")
        monkeypatch.setenv("LANGFUSE_ENABLED", "false")

        with patch("langfuse.Langfuse") as mock_cls:
            mgr = LangfuseManager()
            client = mgr.initialize()
            assert client is None
            assert mgr.is_active is False
            mock_cls.assert_not_called()


class TestTraceHierarchyAndNodeObservability:
    """Tests 4-11: Root trace, request/session propagation, router, specialist, LLM, MCP, RAG."""

    def test_04_request_generates_one_root_trace(self, monkeypatch):
        fake_client = _activate_fake_langfuse(monkeypatch)
        with patch("langfuse.propagate_attributes", side_effect=lambda **kw: _FakeObservation("prop")):
            with patch.object(langfuse_manager, "create_callback_handler", return_value=None):
                with start_request_trace(request_id="req_root_1", session_id="sess_1") as ctx:
                    with ctx.observe("nested_child_1", as_type="span"):
                        with ctx.observe("nested_child_2", as_type="tool"):
                            pass

        root_traces = [o for o in fake_client.observations if o.name == "agentforge_chat_request"]
        assert len(root_traces) == 1
        assert len(fake_client.observations) == 3

    def test_05_request_id_propagates_correctly(self, monkeypatch):
        _activate_fake_langfuse(monkeypatch)
        captured_attrs = {}

        @contextmanager
        def _fake_propagate(**kwargs):
            captured_attrs.update(kwargs)
            yield

        with patch("langfuse.propagate_attributes", side_effect=_fake_propagate):
            with patch.object(langfuse_manager, "create_callback_handler", return_value=None):
                with start_request_trace(request_id="req_prop_999", session_id="sess_a") as ctx:
                    assert get_current_trace_context() is ctx
                    assert ctx.get_langchain_metadata()["request_id"] == "req_prop_999"

        assert captured_attrs["metadata"]["request_id"] == "req_prop_999"
        assert ctx.build_observability_summary()["request_id"] == "req_prop_999"

    def test_06_session_metadata_propagates_correctly(self, monkeypatch):
        _activate_fake_langfuse(monkeypatch)
        captured_attrs = {}

        @contextmanager
        def _fake_propagate(**kwargs):
            captured_attrs.update(kwargs)
            yield

        with patch("langfuse.propagate_attributes", side_effect=_fake_propagate):
            with patch.object(langfuse_manager, "create_callback_handler", return_value=None):
                with start_request_trace(request_id="req_s1", session_id="client_sess_42") as ctx:
                    pass

        assert captured_attrs["session_id"] == "client_sess_42"
        assert captured_attrs["metadata"]["unauthenticated_client_session"] == "true"
        assert "user_id" not in captured_attrs or captured_attrs.get("user_id") is None
        assert ctx.build_observability_summary()["session_id"] == "client_sess_42"

    def test_07_router_execution_is_observable(self, monkeypatch):
        fake_client = _activate_fake_langfuse(monkeypatch)
        with patch("langfuse.propagate_attributes", side_effect=lambda **kw: _FakeObservation("prop")):
            with patch.object(langfuse_manager, "create_callback_handler", return_value=None):
                with patch.object(workflow, "router_agent", return_value="research"):
                    with start_request_trace(request_id="req_rtr", session_id="s") as ctx:
                        res = workflow.router_node({"user_input": "Explain attention"})

        assert res["selected_agent"] == "research"
        router_obs = [o for o in fake_client.observations if o.name == "router_node"]
        assert len(router_obs) == 1
        assert router_obs[0].updates[-1]["metadata"]["selected_agent"] == "research"
        assert ctx.router_duration_ms is not None

    def test_08_specialist_execution_is_observable(self, monkeypatch):
        fake_client = _activate_fake_langfuse(monkeypatch)
        fake_bound = MagicMock()
        fake_bound.invoke.return_value = AIMessage(content="Great ML career roadmap!")
        fake_llm = MagicMock()
        fake_llm.bind_tools.return_value = fake_bound

        with patch("langfuse.propagate_attributes", side_effect=lambda **kw: _FakeObservation("prop")):
            with patch.object(langfuse_manager, "create_callback_handler", return_value=None):
                with patch.object(workflow, "llm", fake_llm):
                    with patch.object(workflow, "retrieve_agent_memory", return_value=[]):
                        with patch.object(workflow, "store_agent_memory"):
                            with start_request_trace(request_id="req_sp", session_id="s") as ctx:
                                res = workflow.career_node({"user_input": "Roadmap please"})

        assert res["selected_agent"] == "career"
        sp_obs = [o for o in fake_client.observations if o.name == "specialist_agent:career"]
        assert len(sp_obs) == 1
        assert sp_obs[0].as_type == "agent"
        assert sp_obs[0].updates[-1]["metadata"]["completion_status"] == "completed"
        assert ctx.specialist_duration_ms is not None

    def test_09_llm_generations_are_captured(self):
        msg = AIMessage(
            content="Hello",
            usage_metadata={"input_tokens": 20, "output_tokens": 10, "total_tokens": 30},
            response_metadata={"model_name": "llama-3.3-70b-versatile"},
        )
        llm_res = LLMResult(generations=[[ChatGeneration(message=msg)]])

        with start_request_trace(request_id="req_llm", session_id="s") as ctx:
            cb = ctx.telemetry_callback
            rid = uuid4()
            cb.on_chat_model_start({"kwargs": {"model": "llama-3.3-70b-versatile"}}, [[]], run_id=rid)
            cb.on_llm_end(llm_res, run_id=rid)

        summary = ctx.build_observability_summary()
        assert summary["llm_call_count"] == 1
        assert len(summary["llm_durations_ms"]) == 1
        assert summary["model_name"] == "llama-3.3-70b-versatile"

    def test_10_mcp_tool_executions_are_captured(self, monkeypatch):
        fake_client = _activate_fake_langfuse(monkeypatch)
        with patch("langfuse.propagate_attributes", side_effect=lambda **kw: _FakeObservation("prop")):
            with patch.object(langfuse_manager, "create_callback_handler", return_value=None):
                with start_request_trace(request_id="req_mcp", session_id="sess_mcp") as ctx:
                    res = mcp_client_manager.call_tool_secure(
                        agent_name="career",
                        tool_name="get_current_time",
                        arguments={"timezone": "UTC"},
                        session_id="sess_mcp",
                        request_id="req_mcp",
                    )

        assert res["status"] == "success"
        tool_obs = [o for o in fake_client.observations if o.name == "mcp_tool:get_current_time"]
        assert len(tool_obs) == 1
        assert tool_obs[0].as_type == "tool"
        assert tool_obs[0].updates[-1]["metadata"]["requesting_agent"] == "career"
        summary = ctx.build_observability_summary()
        assert summary["tool_call_count"] == 1
        assert summary["tool_duration_ms"] is not None

    def test_11_rag_retrieval_is_observable(self, monkeypatch):
        fake_client = _activate_fake_langfuse(monkeypatch)
        fake_model = MagicMock()
        fake_model.encode.return_value.tolist.return_value = [0.1, 0.2, 0.3]
        fake_col = MagicMock()
        fake_col.query.return_value = {"documents": [["Attention excerpt 1", "Excerpt 2"]]}

        with patch("langfuse.propagate_attributes", side_effect=lambda **kw: _FakeObservation("prop")):
            with patch.object(langfuse_manager, "create_callback_handler", return_value=None):
                with patch.object(research_agent, "embedding_model", fake_model):
                    with patch.object(research_agent, "get_collection", return_value=fake_col):
                        with start_request_trace(request_id="req_rag", session_id="sess_rag") as ctx:
                            chunks = research_agent.retrieve_research_context(
                                "attention", n_results=2,
                                user_id="e6972945-65e1-4c63-a284-8e276ba5a055",
                            )

        assert len(chunks) == 2
        rag_obs = [o for o in fake_client.observations if o.name == "research_rag_retrieval"]
        assert len(rag_obs) == 1
        assert rag_obs[0].as_type == "retriever"
        assert rag_obs[0].updates[-1]["metadata"]["chunk_count"] == 2
        assert ctx.rag_duration_ms is not None


class TestTokensCostErrorsAndPrivacy:
    """Tests 12-16: Token usage, missing usage, errors, secret redaction, privacy."""

    def test_12_token_usage_captured_when_available(self):
        msg = AIMessage(
            content="Answer",
            usage_metadata={"input_tokens": 200, "output_tokens": 50, "total_tokens": 250},
            response_metadata={"model_name": "llama-3.3-70b-versatile"},
        )
        llm_res = LLMResult(generations=[[ChatGeneration(message=msg)]])

        cb = AgentForgeTelemetryCallback()
        rid = uuid4()
        cb.on_chat_model_start({"kwargs": {"model": "llama-3.3-70b-versatile"}}, [[]], run_id=rid)
        cb.on_llm_end(llm_res, run_id=rid)

        assert cb.tokens_available is True
        assert cb.prompt_tokens == 200
        assert cb.completion_tokens == 50
        assert cb.total_tokens == 250
        assert cb.cost_source == "estimated"
        assert cb.estimated_cost_usd > 0

        cost, source = calculate_cost_usd(
            model_name="custom",
            prompt_tokens=100,
            completion_tokens=20,
            provider_cost_usd=0.0042,
        )
        assert cost == 0.0042
        assert source == "provider_reported"

    def test_13_missing_token_usage_handled_honestly(self):
        msg = AIMessage(content="No usage returned")
        llm_res = LLMResult(generations=[[ChatGeneration(message=msg)]])

        extracted = extract_token_usage(llm_res)
        assert extracted["tokens_available"] is False
        assert extracted["prompt_tokens"] is None
        assert extracted["completion_tokens"] is None
        assert extracted["total_tokens"] is None

        cb = AgentForgeTelemetryCallback()
        rid = uuid4()
        cb.on_chat_model_start({"kwargs": {"model": "openai/gpt-oss-120b"}}, [[]], run_id=rid)
        cb.on_llm_end(llm_res, run_id=rid)
        assert cb.tokens_available is False
        assert cb.prompt_tokens is None
        assert cb.total_tokens is None
        assert cb.estimated_cost_usd is None
        assert cb.cost_source == "unavailable"

    def test_14_errors_are_recorded_in_trace(self, monkeypatch):
        fake_client = _activate_fake_langfuse(monkeypatch)
        with patch("langfuse.propagate_attributes", side_effect=lambda **kw: _FakeObservation("prop")):
            with patch.object(langfuse_manager, "create_callback_handler", return_value=None):
                with start_request_trace(request_id="req_err", session_id="sess_err") as ctx:
                    res = mcp_client_manager.call_tool_secure(
                        agent_name="resume",
                        tool_name="generate_ml_interview_question",
                        arguments={"topic": "rag"},
                        session_id="sess_err",
                        request_id="req_err",
                    )
                    assert res["status"] == "error"

                    cb = ctx.telemetry_callback
                    rid = uuid4()
                    cb.on_chat_model_start({}, [[]], run_id=rid)
                    cb.on_llm_error(RuntimeError("Upstream Groq timeout"), run_id=rid)

        summary = ctx.build_observability_summary()
        assert "unauthorized_tool_for_agent" in summary["error_categories"]
        assert "llm_api_error" in summary["error_categories"]
        assert summary["execution_status"] in ("partial_error", "error")
        root_obs = fake_client.observations[0]
        assert any(u.get("level") == "ERROR" for u in root_obs.updates)

    def test_15_sensitive_information_is_redacted(self, monkeypatch):
        monkeypatch.setenv("GROQ_API_KEY", "gsk_very_secret_key_987654")
        raw_payload = {
            "selected_agent": "career",
            "api_key": "gsk_very_secret_key_987654",
            "secret_key": "sk-lf-secret-000000",
            "error": "Connection failed using gsk_very_secret_key_987654 and tvly-dev-abcdef123456",
        }
        masked = sanitize_telemetry_data(raw_payload, capture_content=True)
        serialized = json.dumps(masked)
        assert "gsk_very_secret_key_987654" not in serialized
        assert "sk-lf-secret-000000" not in serialized
        assert "tvly-dev-abcdef123456" not in serialized
        assert masked["api_key"] == "[REDACTED_SENSITIVE_FIELD]"
        assert "[REDACTED_SECRET]" in masked["error"]

    def test_16_resume_contents_not_accidentally_captured(self):
        raw_payload = {
            "selected_agent": "resume",
            "request_id": "req_priv_1",
            "resume_text": "John Doe Confidential SSN 123-45-6789 Work History Google",
            "user_prompt": "Analyze my confidential resume text",
            "reasoning_content": "Internal chain of thought",
            "profile_data": {"career_interest": "ML"},
        }
        masked_default = sanitize_telemetry_data(raw_payload, capture_content=False)
        serialized = json.dumps(masked_default)
        assert "John Doe" not in serialized
        assert "123-45-6789" not in serialized
        assert "Internal chain of thought" not in serialized
        assert masked_default["resume_text"] == "[REDACTED_SENSITIVE_FIELD]"
        assert masked_default["selected_agent"] == "resume"

        masked_dev = sanitize_telemetry_data(raw_payload, capture_content=True)
        assert "John Doe" not in json.dumps(masked_dev)


class TestFailOpenAndCompatibility:
    """Tests 17-20: Langfuse outage resilience, security, MCP, and disabled tracing."""

    def test_17_langfuse_connection_failure_does_not_break_fastapi(self, tmp_path, monkeypatch):
        import main
        from security.authentication import AuthenticationService, AuthenticationSettings
        from security.identity import SQLiteIdentityRegistry
        from security.ownership import RequestOwnershipRegistry

        broken_client = _FakeLangfuseClient(fail_on_start=True)
        monkeypatch.setattr(langfuse_manager, "_client", broken_client)
        monkeypatch.setattr(langfuse_manager, "_initialized", True)
        monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-lf-123")
        monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-lf-456")
        langfuse_manager._config = langfuse_manager.config.from_env()

        ownership = RequestOwnershipRegistry(tmp_path / "ownership.sqlite3")
        auth_service = AuthenticationService(
            AuthenticationSettings(
                environment="test",
                dev_auth_enabled=True,
                dev_auth_secret="t" * 40,
            ),
            identity_registry=SQLiteIdentityRegistry(str(tmp_path / "identities.sqlite3")),
        )
        token, user = auth_service.issue_development_session()
        session_id = ownership.establish_session(user.user_id)
        monkeypatch.setattr(main.app.state, "authentication_service", auth_service, raising=False)
        monkeypatch.setattr(main.app.state, "request_ownership", ownership, raising=False)
        monkeypatch.setattr(main, "get_ownership_registry", lambda app=None: ownership)

        async def fake_ainvoke(wf_input, config=None):
            return {
                "response": "Career advice works despite Langfuse outage.",
                "selected_agent": "career",
                "retrieved_chunks": [],
            }

        client = TestClient(main.app)
        with patch.object(main, "retrieve_memory", return_value=[]):
            with patch.object(main, "store_memory"):
                with patch.object(main.app_workflow, "ainvoke", side_effect=fake_ainvoke):
                    resp = client.post(
                        "/chat",
                        headers={"Authorization": f"Bearer {token}"},
                        json={"message": "Give me AI career advice", "session_id": session_id},
                    )

        assert resp.status_code == 200
        body = resp.json()
        assert "Career advice works despite Langfuse outage." in body["response"]
        assert body["observability"]["trace_id"] is None
        assert body["observability"]["trace_url"] is None

    def test_18_existing_security_enforcement_remains_functional(self, monkeypatch):
        _activate_fake_langfuse(monkeypatch)
        with patch("langfuse.propagate_attributes", side_effect=lambda **kw: _FakeObservation("prop")):
            with patch.object(langfuse_manager, "create_callback_handler", return_value=None):
                with start_request_trace(request_id="sec_r1", session_id="sec_s1"):
                    denied = mcp_client_manager.call_tool_secure(
                        agent_name="interview",
                        tool_name="web_search",
                        arguments={"query": "blocked"},
                        session_id="sec_s1",
                        request_id="sec_r1",
                    )
        assert denied["status"] == "error"
        assert denied["failure_category"] == "unauthorized_tool_for_agent"

    def test_19_existing_mcp_execution_remains_functional(self, monkeypatch):
        _activate_fake_langfuse(monkeypatch)
        with patch("langfuse.propagate_attributes", side_effect=lambda **kw: _FakeObservation("prop")):
            with patch.object(langfuse_manager, "create_callback_handler", return_value=None):
                with start_request_trace(request_id="mcp_r1", session_id="mcp_s1"):
                    allowed = mcp_client_manager.call_tool_secure(
                        agent_name="career",
                        tool_name="motivational_quote",
                        arguments={"category": "learning"},
                        session_id="mcp_s1",
                        request_id="mcp_r1",
                    )
        assert allowed["status"] == "success"
        assert "quote" in allowed

    def test_20_existing_workflow_works_when_tracing_disabled(self, tmp_path, monkeypatch):
        import main
        from security.authentication import AuthenticationService, AuthenticationSettings
        from security.identity import SQLiteIdentityRegistry
        from security.ownership import RequestOwnershipRegistry

        monkeypatch.setenv("LANGFUSE_ENABLED", "false")
        langfuse_manager.initialize(force_reinit=True)
        assert langfuse_manager.is_active is False

        ownership = RequestOwnershipRegistry(tmp_path / "ownership.sqlite3")
        auth_service = AuthenticationService(
            AuthenticationSettings(
                environment="test",
                dev_auth_enabled=True,
                dev_auth_secret="t" * 40,
            ),
            identity_registry=SQLiteIdentityRegistry(str(tmp_path / "identities.sqlite3")),
        )
        token, user = auth_service.issue_development_session()
        session_id = ownership.establish_session(user.user_id)
        monkeypatch.setattr(main.app.state, "authentication_service", auth_service, raising=False)
        monkeypatch.setattr(main.app.state, "request_ownership", ownership, raising=False)
        monkeypatch.setattr(main, "get_ownership_registry", lambda app=None: ownership)

        async def fake_ainvoke(wf_input, config=None):
            return {
                "response": "Works with tracing disabled.",
                "selected_agent": "career",
                "retrieved_chunks": [],
            }

        client = TestClient(main.app)
        with patch.object(main, "retrieve_memory", return_value=[]):
            with patch.object(main, "store_memory"):
                with patch.object(main.app_workflow, "ainvoke", side_effect=fake_ainvoke):
                    resp = client.post(
                        "/chat",
                        headers={"Authorization": f"Bearer {token}"},
                        json={"message": "Hello", "session_id": session_id},
                    )

        assert resp.status_code == 200
        body = resp.json()
        assert body["response"] == "Works with tracing disabled."
        assert body["observability"]["tracing_enabled"] is False
        assert body["observability"]["trace_url"] is None
