"""
Phase 4 Verification Tests: Error Handling, Retries, Timeouts, Circuit Breakers,
Provider Fallback, Structured Logging, Shared Embedding Service, and Langfuse Resilience Telemetry.
All external APIs and Langfuse network calls are mocked; no live paid API calls required.
"""

from contextlib import contextmanager
import json
import logging
import os
import sys
import threading
import time
from unittest.mock import AsyncMock, MagicMock, patch

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
import pytest

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "backend")))

from agent import ResilientChatModel
import agent_memory
from embedding_service import embedding_service
from logging_config import StructuredJsonFormatter
from mcp_client import mcp_client_manager
from observability.langfuse_client import langfuse_manager
from observability.tracing import start_request_trace
import research_agent
from resilience.circuit_breaker import CircuitBreaker, CircuitState, circuit_breaker_registry
from resilience.exceptions import (
    CircuitBreakerOpenError,
    NonRetryableError,
    OperationTimeoutError,
    ProviderFallbackExhaustedError,
    RAGRetrievalError,
    extract_retry_after_seconds,
    is_retryable_exception,
)
from resilience.retry import RetryAfterOrExponentialJitterWait, RetryConfig, execute_with_retry
from resilience.timeout import TimeoutConfig, compute_graph_deadline, run_async_with_timeout, run_sync_with_timeout
from security.audit_logger import audit_logger
from security.policy_engine import policy_engine
from security.rate_limiter import rate_limiter
from security.validators import FilesystemSecurityError
import workflow


class _FakeHttpError(Exception):
    def __init__(self, message: str, status_code: int, headers=None):
        super().__init__(message)
        self.status_code = status_code
        self.headers = headers or {}
        self.response = MagicMock(status_code=status_code, headers=self.headers)


class _FakeObservation:
    def __init__(self, name: str, as_type: str = "span", metadata=None):
        self.name = name
        self.as_type = as_type
        self.metadata = metadata or {}
        self.trace_id = "trace_phase4_001"
        self.updates = []

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        pass

    def update(self, **kwargs):
        self.updates.append(kwargs)
        return self


class _FakeLangfuseClient:
    def __init__(self):
        self.observations = []
        self.trace_id = "trace_phase4_001"

    @contextmanager
    def start_as_current_observation(self, *, name, as_type="span", metadata=None, **kwargs):
        obs = _FakeObservation(name=name, as_type=as_type, metadata=metadata)
        self.observations.append(obs)
        yield obs

    def get_current_trace_id(self):
        return self.trace_id

    def get_trace_url(self, *, trace_id=None):
        return f"https://cloud.langfuse.com/trace/{trace_id or self.trace_id}"


@pytest.fixture(autouse=True)
def clean_resilience_state(monkeypatch):
    circuit_breaker_registry.clear()
    rate_limiter.reset()
    audit_logger.clear_events()
    langfuse_manager.shutdown()
    for var in (
        "RETRY_MAX_ATTEMPTS",
        "RETRY_BASE_DELAY_SECONDS",
        "RETRY_MAX_DELAY_SECONDS",
        "RETRY_JITTER_SECONDS",
        "GRAPH_TIMEOUT_SECONDS",
        "LLM_TIMEOUT_SECONDS",
        "MCP_TOOL_TIMEOUT_SECONDS",
        "LANGFUSE_PUBLIC_KEY",
        "LANGFUSE_SECRET_KEY",
        "LANGFUSE_ENABLED",
    ):
        monkeypatch.delenv(var, raising=False)
    yield
    circuit_breaker_registry.clear()
    langfuse_manager.shutdown()


class TestRetryPolicies:
    """Tests 1-9: Tenacity retries, backoff, jitter, 429/503, and non-retryable isolation."""

    def test_01_transient_llm_failure_followed_by_successful_retry(self):
        calls = {"n": 0}

        def flaky_primary(prompt, **kwargs):
            calls["n"] += 1
            if calls["n"] < 2:
                raise ConnectionError("Temporary connection reset")
            return AIMessage(content="Recovered response")

        primary = MagicMock()
        primary.invoke.side_effect = flaky_primary

        model = ResilientChatModel(
            primary_provider="groq",
            primary_model=primary,
            retry_config=RetryConfig(max_attempts=3, base_delay_seconds=0.01, max_delay_seconds=0.05, jitter_seconds=0.01),
            timeout_seconds=5.0,
        )
        res = model.invoke("Hello")
        assert res.content == "Recovered response"
        assert calls["n"] == 2

    def test_02_maximum_retry_attempts_enforced(self):
        calls = {"n": 0}

        def always_fail():
            calls["n"] += 1
            raise ConnectionError("Upstream down")

        with pytest.raises(ConnectionError):
            execute_with_retry(
                always_fail,
                operation_name="test_op",
                config=RetryConfig(max_attempts=3, base_delay_seconds=0.01, max_delay_seconds=0.02, jitter_seconds=0.0),
            )
        assert calls["n"] == 3

    def test_03_and_04_exponential_backoff_and_jitter_configuration(self, monkeypatch):
        monkeypatch.setenv("RETRY_MAX_ATTEMPTS", "4")
        monkeypatch.setenv("RETRY_BASE_DELAY_SECONDS", "0.25")
        monkeypatch.setenv("RETRY_MAX_DELAY_SECONDS", "5.0")
        monkeypatch.setenv("RETRY_JITTER_SECONDS", "0.5")

        cfg = RetryConfig.from_env()
        assert cfg.max_attempts == 4
        assert cfg.base_delay_seconds == 0.25
        assert cfg.max_delay_seconds == 5.0
        assert cfg.jitter_seconds == 0.5

        wait = RetryAfterOrExponentialJitterWait(base=0.25, max_wait=5.0, jitter=0.5)
        state1 = MagicMock(attempt_number=1, outcome=MagicMock(failed=False))
        state3 = MagicMock(attempt_number=3, outcome=MagicMock(failed=False))
        d1 = wait(state1)
        d3 = wait(state3)
        assert 0.25 <= d1 <= 0.75
        assert 1.0 <= d3 <= 1.5

    def test_05_http_429_and_retry_after_handling(self):
        err_429 = _FakeHttpError("Rate limited", status_code=429, headers={"Retry-After": "1.5"})
        assert is_retryable_exception(err_429) is True
        assert extract_retry_after_seconds(err_429) == 1.5

        wait = RetryAfterOrExponentialJitterWait(base=0.1, max_wait=1.0, jitter=0.05)
        state = MagicMock(
            attempt_number=1,
            outcome=MagicMock(failed=True, exception=MagicMock(return_value=err_429)),
        )
        assert wait(state) >= 1.5

        calls = {"n": 0}

        def recovers_after_429():
            calls["n"] += 1
            if calls["n"] == 1:
                raise _FakeHttpError("Too many requests", status_code=429, headers={"Retry-After": "0.01"})
            return "ok"

        out = execute_with_retry(
            recovers_after_429,
            config=RetryConfig(max_attempts=3, base_delay_seconds=0.01, max_delay_seconds=0.05, jitter_seconds=0.0),
        )
        assert out == "ok"
        assert calls["n"] == 2

    def test_06_http_503_handling(self):
        calls = {"n": 0}

        def flaky_503():
            calls["n"] += 1
            if calls["n"] < 3:
                raise _FakeHttpError("Service Unavailable", status_code=503)
            return "healthy"

        out = execute_with_retry(
            flaky_503,
            config=RetryConfig(max_attempts=3, base_delay_seconds=0.01, max_delay_seconds=0.02, jitter_seconds=0.0),
        )
        assert out == "healthy"
        assert calls["n"] == 3

    def test_07_non_retryable_validation_errors_not_retried(self):
        calls = {"n": 0}

        def bad_input():
            calls["n"] += 1
            raise ValueError("Invalid parameter value")

        with pytest.raises(ValueError):
            execute_with_retry(
                bad_input,
                config=RetryConfig(max_attempts=4, base_delay_seconds=0.01, max_delay_seconds=0.05, jitter_seconds=0.0),
            )
        assert calls["n"] == 1

        err_400 = _FakeHttpError("Bad Request", status_code=400)
        err_401 = _FakeHttpError("Unauthorized", status_code=401)
        assert is_retryable_exception(err_400) is False
        assert is_retryable_exception(err_401) is False

    def test_08_unauthorized_tool_calls_are_not_retried(self):
        mock_exec = MagicMock(return_value={"status": "success"})
        with patch.object(policy_engine, "authorize", wraps=policy_engine.authorize) as auth_spy:
            res = mcp_client_manager.call_tool_secure(
                agent_name="resume",
                tool_name="generate_ml_interview_question",
                arguments={"topic": "rag"},
                session_id="p4_s1",
                request_id="p4_r1",
            )
        assert res["status"] == "error"
        assert res["failure_category"] == "unauthorized_tool_for_agent"
        assert auth_spy.call_count == 1
        mock_exec.assert_not_called()

    def test_09_filesystem_security_denials_are_not_retried(self):
        with patch.object(policy_engine.fs_guard, "validate_file_path", side_effect=FilesystemSecurityError("Path traversal blocked")) as fs_spy:
            with pytest.raises(FilesystemSecurityError):
                execute_with_retry(
                    lambda: policy_engine.validate_file_access("../../secret.txt"),
                    config=RetryConfig(max_attempts=3, base_delay_seconds=0.01, max_delay_seconds=0.02, jitter_seconds=0.0),
                )
        assert fs_spy.call_count == 1


class TestTimeouts:
    """Tests 10-12: MCP timeout, LLM timeout, and graph execution timeout."""

    def test_10_mcp_timeout_handling(self):
        def slow_tool(**kwargs):
            time.sleep(0.4)
            return {"status": "success", "current_time": "late"}

        with patch.dict(mcp_client_manager._raw_executors, {"get_current_time": slow_tool}):
            res = mcp_client_manager.call_tool_secure(
                agent_name="career",
                tool_name="get_current_time",
                arguments={"timezone": "UTC"},
                session_id="to_s1",
                request_id="to_r1",
                timeout_seconds=0.05,
            )
        assert res["status"] == "error"
        assert res["failure_category"] == "operation_timeout"

    def test_11_llm_timeout_handling(self):
        def slow_llm(*args, **kwargs):
            time.sleep(0.4)
            return AIMessage(content="too late")

        primary = MagicMock()
        primary.invoke.side_effect = slow_llm

        model = ResilientChatModel(
            primary_provider="groq",
            primary_model=primary,
            retry_config=RetryConfig(max_attempts=1, base_delay_seconds=0.01, max_delay_seconds=0.02, jitter_seconds=0.0),
            timeout_seconds=0.05,
        )
        with pytest.raises(OperationTimeoutError):
            model.invoke("Hello")

    def test_12_graph_execution_timeout(self, tmp_path, monkeypatch):
        import main
        from security.authentication import AuthenticationService, AuthenticationSettings
        from security.identity import SQLiteIdentityRegistry
        from security.ownership import RequestOwnershipRegistry

        # Verify dynamic deadline scales with max_tool_iterations
        d1 = compute_graph_deadline(max_tool_iterations=1, config=TimeoutConfig(llm_timeout_seconds=30, mcp_tool_timeout_seconds=15, graph_timeout_seconds=10))
        d5 = compute_graph_deadline(max_tool_iterations=5, config=TimeoutConfig(llm_timeout_seconds=30, mcp_tool_timeout_seconds=15, graph_timeout_seconds=10))
        assert d5 > d1

        # Verify /chat cleanly cancels an overdue async LangGraph run
        monkeypatch.setenv("GRAPH_TIMEOUT_SECONDS", "0.05")
        ownership = RequestOwnershipRegistry(tmp_path / "ownership.sqlite3")
        auth_service = AuthenticationService(
            AuthenticationSettings(
                environment="test",
                dev_auth_enabled=True,
                dev_auth_secret="r" * 40,
            ),
            identity_registry=SQLiteIdentityRegistry(str(tmp_path / "identities.sqlite3")),
        )
        token, user = auth_service.issue_development_session()
        session_id = ownership.establish_session(user.user_id)
        monkeypatch.setattr(main.app.state, "authentication_service", auth_service, raising=False)
        monkeypatch.setattr(main.app.state, "request_ownership", ownership, raising=False)
        monkeypatch.setattr(main, "get_ownership_registry", lambda app=None: ownership)

        async def slow_graph(*args, **kwargs):
            import asyncio
            await asyncio.sleep(0.5)
            return {"response": "never reached", "selected_agent": "career"}

        client = TestClient(main.app)
        with patch.object(main, "retrieve_memory", return_value=[]):
            with patch.object(main.app_workflow, "ainvoke", side_effect=slow_graph):
                resp = client.post(
                    "/chat",
                    headers={"Authorization": f"Bearer {token}"},
                    json={"message": "Give career advice", "session_id": session_id},
                )

        assert resp.status_code == 200
        body = resp.json()
        assert "exceeded the maximum execution time limit" in body["response"]
        assert body["observability"]["execution_status"] == "timeout"
        assert "graph_timeout" in body["observability"]["error_categories"]


class TestCircuitBreakerAndFallback:
    """Tests 13-17: Circuit breaker state transitions, Groq->Gemini fallback, loop prevention."""

    def test_13_to_15_circuit_breaker_open_half_open_and_reset(self):
        fake_now = [100.0]
        cb = CircuitBreaker(
            "test_service",
            failure_threshold=2,
            recovery_timeout_seconds=5.0,
            half_open_max_calls=1,
            clock=lambda: fake_now[0],
        )
        assert cb.state == CircuitState.CLOSED

        # 2 transient failures open the breaker
        for _ in range(2):
            with pytest.raises(ConnectionError):
                cb.call(lambda: (_ for _ in ()).throw(ConnectionError("down")))

        assert cb.state == CircuitState.OPEN
        with pytest.raises(CircuitBreakerOpenError):
            cb.call(lambda: "blocked")

        # Advance deterministic clock past recovery timeout -> transitions cleanly to HALF_OPEN
        fake_now[0] += 5.5
        assert cb.state == CircuitState.HALF_OPEN

        # Successful probe resets breaker back to CLOSED
        out = cb.call(lambda: "recovered")
        assert out == "recovered"
        assert cb.state == CircuitState.CLOSED

    def test_16_groq_to_gemini_fallback(self):
        primary = MagicMock()
        primary.invoke.side_effect = _FakeHttpError("Groq outage", status_code=503)

        fallback = MagicMock()
        fallback.invoke.return_value = AIMessage(content="Fallback Gemini answer")

        model = ResilientChatModel(
            primary_provider="groq",
            primary_model=primary,
            fallback_provider="gemini",
            fallback_model=fallback,
            retry_config=RetryConfig(max_attempts=2, base_delay_seconds=0.01, max_delay_seconds=0.02, jitter_seconds=0.0),
            timeout_seconds=5.0,
        )

        with start_request_trace(request_id="fb_r1", session_id="fb_s1") as ctx:
            res = model.invoke("Explain attention")

        assert res.content == "Fallback Gemini answer"
        summary = ctx.build_observability_summary()
        assert summary["active_provider"] == "gemini"
        assert summary["fallback_used"] is True
        assert summary["fallback_from"] == "groq"
        assert summary["fallback_to"] == "gemini"

    def test_17_fallback_loop_prevention_and_no_fallback_on_bad_input(self):
        primary = MagicMock()
        primary.invoke.side_effect = ConnectionError("Groq down")

        fallback = MagicMock()
        fallback.invoke.side_effect = ConnectionError("Gemini also down")

        model = ResilientChatModel(
            primary_provider="groq",
            primary_model=primary,
            fallback_provider="gemini",
            fallback_model=fallback,
            retry_config=RetryConfig(max_attempts=1, base_delay_seconds=0.01, max_delay_seconds=0.02, jitter_seconds=0.0),
            timeout_seconds=5.0,
        )

        # Each provider called once; raises ProviderFallbackExhaustedError without looping
        with pytest.raises(ProviderFallbackExhaustedError):
            model.invoke("Test")
        assert primary.invoke.call_count == 1
        assert fallback.invoke.call_count == 1

        # Non-retryable validation error does NOT trigger fallback
        primary.reset_mock()
        fallback.reset_mock()
        primary.invoke.side_effect = NonRetryableError("Malformed prompt")
        with pytest.raises(NonRetryableError):
            model.invoke("Bad")
        assert fallback.invoke.call_count == 0


class TestGracefulDegradationLoggingResourcesAndObservability:
    """Tests 18-23: TTS degradation, RAG error vs empty, Langfuse retries, log redaction, shared embeddings, security."""

    def test_18_tts_failure_preserves_text_output(self, tmp_path, monkeypatch):
        import main
        from security.authentication import AuthenticationService, AuthenticationSettings
        from security.identity import SQLiteIdentityRegistry
        from security.ownership import RequestOwnershipRegistry

        ownership = RequestOwnershipRegistry(tmp_path / "ownership.sqlite3")
        auth_service = AuthenticationService(
            AuthenticationSettings(
                environment="test",
                dev_auth_enabled=True,
                dev_auth_secret="r" * 40,
            ),
            identity_registry=SQLiteIdentityRegistry(str(tmp_path / "identities.sqlite3")),
        )
        token, user = auth_service.issue_development_session()
        session_id = ownership.establish_session(user.user_id)
        monkeypatch.setattr(main.app.state, "authentication_service", auth_service, raising=False)
        monkeypatch.setattr(main.app.state, "request_ownership", ownership, raising=False)
        monkeypatch.setattr(main, "get_ownership_registry", lambda app=None: ownership)

        async def fake_ainvoke(*args, **kwargs):
            return {
                "response": "Your interview answer has solid structure.",
                "selected_agent": "interview",
                "retrieved_chunks": [],
            }

        broken_comm = MagicMock()
        broken_comm.save = AsyncMock(side_effect=ConnectionError("Edge-TTS service unreachable"))

        client = TestClient(main.app)
        with patch.object(main, "retrieve_memory", return_value=[]):
            with patch.object(main, "store_memory"):
                with patch.object(main.app_workflow, "ainvoke", side_effect=fake_ainvoke):
                    with patch("edge_tts.Communicate", return_value=broken_comm):
                        resp = client.post(
                            "/chat",
                            headers={"Authorization": f"Bearer {token}"},
                            json={"message": "Start mock interview", "session_id": session_id},
                        )

        assert resp.status_code == 200
        body = resp.json()
        assert body["response"] == "Your interview answer has solid structure."
        assert body["audio_response"] is None
        assert body["audio_status"] == "failed"

    def test_19_rag_failure_distinguished_from_empty_retrieval(self):
        fake_model = MagicMock()
        fake_model.encode.return_value.tolist.return_value = [0.1, 0.2]

        empty_col = MagicMock()
        empty_col.query.return_value = {"documents": [[]]}
        with patch.object(research_agent, "embedding_model", fake_model):
            with patch.object(research_agent, "get_collection", return_value=empty_col):
                empty_out = research_agent.retrieve_research_context_status(
                    "query", user_id="1e157bbd-f9bd-463c-8d73-0f57facbec75"
                )
        assert empty_out["status"] == "empty"
        assert empty_out["chunks"] == []

        failing_col = MagicMock()
        failing_col.query.side_effect = ConnectionError("ChromaDB locked or unavailable")
        with patch.object(research_agent, "embedding_model", fake_model):
            with patch.object(research_agent, "get_collection", return_value=failing_col):
                err_out = research_agent.retrieve_research_context_status(
                    "query", user_id="1e157bbd-f9bd-463c-8d73-0f57facbec75"
                )
        assert err_out["status"] == "error"
        assert err_out["error"]

    def test_20_retry_attempts_recorded_in_langfuse_telemetry(self, monkeypatch):
        fake_lf = _FakeLangfuseClient()
        monkeypatch.setattr(langfuse_manager, "_client", fake_lf)
        monkeypatch.setattr(langfuse_manager, "_initialized", True)
        monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-lf-123")
        monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-lf-456")
        langfuse_manager._config = langfuse_manager.config.from_env()

        calls = {"n": 0}

        def flaky():
            calls["n"] += 1
            if calls["n"] == 1:
                raise ConnectionError("Transient network drop")
            return "ok"

        with patch("langfuse.propagate_attributes", side_effect=lambda **kw: _FakeObservation("prop")):
            with patch.object(langfuse_manager, "create_callback_handler", return_value=None):
                with start_request_trace(request_id="rt_r1", session_id="rt_s1") as ctx:
                    out = execute_with_retry(
                        flaky,
                        operation_name="unit_flaky",
                        provider="groq",
                        config=RetryConfig(max_attempts=3, base_delay_seconds=0.01, max_delay_seconds=0.02, jitter_seconds=0.0),
                    )

        assert out == "ok"
        summary = ctx.build_observability_summary()
        assert summary["retry_count"] == 1
        assert len(summary["retry_events"]) >= 2
        assert any(o.name.startswith("retry:unit_flaky") for o in fake_lf.observations)

    def test_21_secrets_excluded_from_structured_logs(self, monkeypatch):
        monkeypatch.setenv("GROQ_API_KEY", "gsk_live_secret_value_123456")
        formatter = StructuredJsonFormatter()
        record = logging.LogRecord(
            name="agentforge.test",
            level=logging.ERROR,
            pathname=__file__,
            lineno=1,
            msg="Failure with gsk_live_secret_value_123456 and tvly-dev-secret_token_999",
            args=(),
            exc_info=None,
        )
        record.request_id = "req_log_1"
        record.failure_category = "llm_api_error"
        record.retry_attempt = 2
        formatted = formatter.format(record)
        parsed = json.loads(formatted)

        assert "gsk_live_secret_value_123456" not in formatted
        assert "tvly-dev-secret_token_999" not in formatted
        assert "[REDACTED_SECRET]" in parsed["message"]
        assert parsed["request_id"] == "req_log_1"
        assert parsed["failure_category"] == "llm_api_error"
        assert parsed["retry_attempt"] == 2

    def test_22_shared_embedding_model_initialization(self):
        # Verify single shared instance reused across research_agent and agent_memory
        assert research_agent.embedding_model is agent_memory.embedding_model
        results = []

        def _fetch():
            results.append(embedding_service.get_model())

        threads = [threading.Thread(target=_fetch) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert len(results) == 4
        assert all(m is results[0] for m in results)

    def test_23_existing_security_policy_remains_functional(self):
        denied = mcp_client_manager.call_tool_secure(
            agent_name="unknown_evil_agent",
            tool_name="web_search",
            arguments={"query": "test"},
            session_id="sec_p4",
            request_id="sec_r4",
        )
        assert denied["status"] == "error"
        assert denied["failure_category"] == "unknown_agent"
