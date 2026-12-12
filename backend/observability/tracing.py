"""
AgentForge AI - Request-Level Tracing, Node Observability, Token & Cost Tracking
Coordinates a single root Langfuse trace per request, nested LangChain/LangGraph
observations, latency metrics, honest token/cost accounting, and error recording.
All Langfuse operations are wrapped in fail-open guards.
"""

from contextlib import ExitStack, contextmanager
import contextvars
from dataclasses import dataclass, field
import logging
import os
import re
import sys
import threading
import time
from typing import Any, Dict, Iterator, List, Optional, Tuple
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.outputs import ChatGeneration, LLMResult

from observability.langfuse_client import langfuse_manager, sanitize_telemetry_data
from security.audit_logger import redact_sensitive_text


logger = logging.getLogger("agentforge.observability.tracing")
if not logger.handlers:
    _handler = logging.StreamHandler(sys.stderr)
    _handler.setFormatter(logging.Formatter("[%(asctime)s] [%(levelname)s] [Tracing] %(message)s"))
    logger.addHandler(_handler)
logger.setLevel(logging.INFO)


# Published reference USD pricing per 1M tokens: (input_per_1m, output_per_1m).
# Models not listed here (or without env overrides) report cost_source="unavailable".
MODEL_PRICING_PER_1M_TOKENS: Dict[str, Tuple[float, float]] = {
    "llama-3.3-70b-versatile": (0.59, 0.79),
    "llama-3.1-8b-instant": (0.05, 0.08),
    "gemini-2.5-flash": (0.15, 0.60),
    "gemini-2.0-flash": (0.10, 0.40),
}


_current_trace_ctx: contextvars.ContextVar[Optional["RequestTraceContext"]] = contextvars.ContextVar(
    "agentforge_current_trace_ctx",
    default=None,
)


def get_current_trace_context() -> Optional["RequestTraceContext"]:
    """Return the active RequestTraceContext for the current execution context."""
    return _current_trace_ctx.get()


def _ascii_safe(value: Any, max_len: int = 128) -> str:
    text = redact_sensitive_text(str(value or ""))
    ascii_only = text.encode("ascii", errors="ignore").decode("ascii").strip()
    return ascii_only[:max_len]


def _safe_environment(env_name: str) -> str:
    cleaned = re.sub(r"[^a-z0-9_-]", "-", str(env_name or "development").strip().lower())
    cleaned = cleaned.strip("-_") or "development"
    if cleaned.startswith("langfuse"):
        cleaned = "app-" + cleaned
    return cleaned[:40]


def _parse_optional_float_env(name: str) -> Optional[float]:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return None
    try:
        val = float(raw.strip())
        return val if val >= 0.0 else None
    except ValueError:
        return None


def extract_token_usage(response: Any) -> Dict[str, Any]:
    """
    Extract real token usage and provider-reported cost (if present) from
    LangChain LLMResult or AIMessage objects.
    Marks tokens_available=False and counts=None when provider does not supply usage.
    """
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None
    total_tokens: Optional[int] = None
    provider_cost: Optional[float] = None
    model_name: Optional[str] = None

    def _from_usage_dict(usage: Any) -> None:
        nonlocal prompt_tokens, completion_tokens, total_tokens, provider_cost
        if not isinstance(usage, dict):
            return
        in_tok = usage.get("input_tokens")
        if in_tok is None:
            in_tok = usage.get("prompt_tokens")
        out_tok = usage.get("output_tokens")
        if out_tok is None:
            out_tok = usage.get("completion_tokens")
        tot_tok = usage.get("total_tokens")

        if isinstance(in_tok, int) and not isinstance(in_tok, bool):
            prompt_tokens = in_tok
        if isinstance(out_tok, int) and not isinstance(out_tok, bool):
            completion_tokens = out_tok
        if isinstance(tot_tok, int) and not isinstance(tot_tok, bool):
            total_tokens = tot_tok
        elif prompt_tokens is not None and completion_tokens is not None:
            total_tokens = prompt_tokens + completion_tokens

        raw_cost = usage.get("total_cost") or usage.get("cost")
        if isinstance(raw_cost, (int, float)) and not isinstance(raw_cost, bool):
            provider_cost = float(raw_cost)

    if isinstance(response, LLMResult):
        if isinstance(response.llm_output, dict):
            _from_usage_dict(response.llm_output.get("token_usage") or response.llm_output.get("usage"))
            if not model_name:
                m = response.llm_output.get("model_name") or response.llm_output.get("model")
                if isinstance(m, str) and m.strip():
                    model_name = m.strip()

        if response.generations:
            for gen_group in response.generations:
                for gen in gen_group:
                    msg = getattr(gen, "message", None) if isinstance(gen, ChatGeneration) else None
                    if msg is not None:
                        if prompt_tokens is None and completion_tokens is None:
                            _from_usage_dict(getattr(msg, "usage_metadata", None))
                        resp_meta = getattr(msg, "response_metadata", None)
                        if isinstance(resp_meta, dict):
                            if prompt_tokens is None and completion_tokens is None:
                                _from_usage_dict(resp_meta.get("token_usage") or resp_meta.get("usage"))
                            if not model_name:
                                m = resp_meta.get("model_name") or resp_meta.get("model")
                                if isinstance(m, str) and m.strip():
                                    model_name = m.strip()
                            if provider_cost is None:
                                c = resp_meta.get("cost") or resp_meta.get("total_cost")
                                if isinstance(c, (int, float)) and not isinstance(c, bool):
                                    provider_cost = float(c)
    else:
        _from_usage_dict(getattr(response, "usage_metadata", None))
        resp_meta = getattr(response, "response_metadata", None)
        if isinstance(resp_meta, dict):
            if prompt_tokens is None and completion_tokens is None:
                _from_usage_dict(resp_meta.get("token_usage") or resp_meta.get("usage"))
            m = resp_meta.get("model_name") or resp_meta.get("model")
            if isinstance(m, str) and m.strip():
                model_name = m.strip()

    tokens_available = any(x is not None for x in (prompt_tokens, completion_tokens, total_tokens))
    return {
        "tokens_available": tokens_available,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
        "provider_cost_usd": provider_cost,
        "model_name": model_name,
    }


def calculate_cost_usd(
    *,
    model_name: Optional[str],
    prompt_tokens: Optional[int],
    completion_tokens: Optional[int],
    provider_cost_usd: Optional[float] = None,
) -> Tuple[Optional[float], str]:
    """
    Compute honest generation cost and clearly label its provenance:
    - 'provider_reported': returned directly by the upstream provider
    - 'estimated': computed from verified pricing table or explicit env rates
    - 'unavailable': pricing or token usage is missing (never invents zero)
    """
    if provider_cost_usd is not None:
        return round(float(provider_cost_usd), 8), "provider_reported"

    if prompt_tokens is None or completion_tokens is None:
        return None, "unavailable"

    env_in = _parse_optional_float_env("MODEL_INPUT_COST_PER_1M")
    env_out = _parse_optional_float_env("MODEL_OUTPUT_COST_PER_1M")
    if env_in is not None and env_out is not None:
        cost = (prompt_tokens / 1_000_000.0) * env_in + (completion_tokens / 1_000_000.0) * env_out
        return round(cost, 8), "estimated"

    if model_name:
        normalized = model_name.strip().lower()
        rates = MODEL_PRICING_PER_1M_TOKENS.get(normalized)
        if rates is not None:
            in_rate, out_rate = rates
            cost = (prompt_tokens / 1_000_000.0) * in_rate + (completion_tokens / 1_000_000.0) * out_rate
            return round(cost, 8), "estimated"

    return None, "unavailable"


class AgentForgeTelemetryCallback(BaseCallbackHandler):
    """
    Lightweight LangChain callback handler collecting request-scoped LLM latency,
    generation counts, real token usage, honest cost provenance, and errors.
    """

    def __init__(self, trace_ctx: Optional["RequestTraceContext"] = None):
        super().__init__()
        self._lock = threading.Lock()
        self._trace_ctx = trace_ctx
        self._llm_starts: Dict[UUID, float] = {}
        self._llm_models: Dict[UUID, Optional[str]] = {}
        self.llm_call_count: int = 0
        self.llm_durations_ms: List[float] = []
        self.model_name: Optional[str] = None
        self.tokens_available: bool = False
        self.prompt_tokens: Optional[int] = None
        self.completion_tokens: Optional[int] = None
        self.total_tokens: Optional[int] = None
        self.estimated_cost_usd: Optional[float] = None
        self.cost_source: str = "unavailable"
        self.error_categories: List[str] = []

    @staticmethod
    def _detect_model_name(serialized: Optional[Dict[str, Any]], kwargs: Dict[str, Any]) -> Optional[str]:
        inv_params = kwargs.get("invocation_params") or {}
        if isinstance(inv_params, dict):
            for key in ("model_name", "model"):
                val = inv_params.get(key)
                if isinstance(val, str) and val.strip():
                    return val.strip()
        if isinstance(serialized, dict):
            ser_kwargs = serialized.get("kwargs") or {}
            if isinstance(ser_kwargs, dict):
                for key in ("model_name", "model"):
                    val = ser_kwargs.get(key)
                    if isinstance(val, str) and val.strip():
                        return val.strip()
        return None

    def on_chat_model_start(
        self,
        serialized: Optional[Dict[str, Any]],
        messages: List[Any],
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        with self._lock:
            self._llm_starts[run_id] = time.perf_counter()
            detected = self._detect_model_name(serialized, kwargs)
            self._llm_models[run_id] = detected
            if detected and not self.model_name:
                self.model_name = detected

    def on_llm_start(
        self,
        serialized: Optional[Dict[str, Any]],
        prompts: List[str],
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        with self._lock:
            self._llm_starts[run_id] = time.perf_counter()
            detected = self._detect_model_name(serialized, kwargs)
            self._llm_models[run_id] = detected
            if detected and not self.model_name:
                self.model_name = detected

    def on_llm_end(self, response: LLMResult, *, run_id: UUID, **kwargs: Any) -> None:
        usage = extract_token_usage(response)
        now = time.perf_counter()

        with self._lock:
            start = self._llm_starts.pop(run_id, None)
            run_model = self._llm_models.pop(run_id, None)
            if start is not None:
                self.llm_durations_ms.append(round((now - start) * 1000.0, 2))
            self.llm_call_count += 1

            eff_model = usage.get("model_name") or run_model or self.model_name
            if eff_model:
                self.model_name = eff_model

            if usage["tokens_available"]:
                self.tokens_available = True
                p_tok = usage["prompt_tokens"]
                c_tok = usage["completion_tokens"]
                t_tok = usage["total_tokens"]

                if p_tok is not None:
                    self.prompt_tokens = (self.prompt_tokens or 0) + p_tok
                if c_tok is not None:
                    self.completion_tokens = (self.completion_tokens or 0) + c_tok
                if t_tok is not None:
                    self.total_tokens = (self.total_tokens or 0) + t_tok

                cost, source = calculate_cost_usd(
                    model_name=eff_model,
                    prompt_tokens=p_tok,
                    completion_tokens=c_tok,
                    provider_cost_usd=usage.get("provider_cost_usd"),
                )
                if cost is not None:
                    self.estimated_cost_usd = round((self.estimated_cost_usd or 0.0) + cost, 8)
                    self.cost_source = source

    def on_llm_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        now = time.perf_counter()
        with self._lock:
            start = self._llm_starts.pop(run_id, None)
            self._llm_models.pop(run_id, None)
            if start is not None:
                self.llm_durations_ms.append(round((now - start) * 1000.0, 2))
            self.llm_call_count += 1
            self.error_categories.append("llm_api_error")

        if self._trace_ctx is not None:
            self._trace_ctx.record_error("llm_api_error", error)


@dataclass
class RequestTraceContext:
    """
    Tracks end-to-end request observability metrics and coordinates one root
    Langfuse trace per incoming user request.
    """
    request_id: str
    session_id: str
    user_id: Optional[str] = None
    app_version: str = "3.0.0"
    environment: str = "development"
    selected_agent: str = "Unknown"
    execution_status: str = "success"
    total_duration_ms: Optional[float] = None
    router_duration_ms: Optional[float] = None
    specialist_duration_ms: Optional[float] = None
    rag_duration_ms: Optional[float] = None
    tool_duration_ms: float = 0.0
    transcription_duration_ms: Optional[float] = None
    tts_duration_ms: Optional[float] = None
    tool_call_count: int = 0
    rag_chunk_count: int = 0
    rag_status: Optional[str] = None
    audio_status: Optional[str] = None
    active_provider: Optional[str] = None
    fallback_used: bool = False
    fallback_from: Optional[str] = None
    fallback_to: Optional[str] = None
    retry_count: int = 0
    recovery_duration_ms: float = 0.0
    retry_events: List[Dict[str, Any]] = field(default_factory=list)
    circuit_breaker_events: List[Dict[str, Any]] = field(default_factory=list)
    evaluation_duration_ms: Optional[float] = None
    evaluator_model: Optional[str] = None
    task_type: Optional[str] = None
    evaluation_scores: Dict[str, Any] = field(default_factory=dict)
    overall_score: Optional[float] = None
    completion_status: Optional[str] = None
    missing_requirements: List[str] = field(default_factory=list)
    refinement_attempts: int = 0
    refinement_improved: Optional[bool] = None
    evaluator_status: Optional[str] = None
    evaluation_summary: Optional[str] = None
    score_label: Optional[str] = None
    correctness_verified: bool = False
    approval_events: List[Dict[str, Any]] = field(default_factory=list)
    error_categories: List[str] = field(default_factory=list)
    trace_id: Optional[str] = None
    trace_url: Optional[str] = None

    _start_perf: float = field(default_factory=time.perf_counter, init=False, repr=False)
    _exit_stack: Optional[ExitStack] = field(default=None, init=False, repr=False)
    _root_span: Optional[Any] = field(default=None, init=False, repr=False)
    _ctx_token: Optional[contextvars.Token] = field(default=None, init=False, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)
    telemetry_callback: AgentForgeTelemetryCallback = field(init=False, repr=False)

    def __post_init__(self):
        self.telemetry_callback = AgentForgeTelemetryCallback(trace_ctx=self)

    def __enter__(self) -> "RequestTraceContext":
        self._start_perf = time.perf_counter()
        self._ctx_token = _current_trace_ctx.set(self)

        client = langfuse_manager.get_client()
        if client is not None:
            try:
                stack = ExitStack()
                safe_session = _ascii_safe(self.session_id or "default", max_len=128) or "default"
                safe_env = _safe_environment(self.environment)
                safe_meta = {
                    "request_id": _ascii_safe(self.request_id, 64),
                    "app_version": _ascii_safe(self.app_version, 64),
                    "unauthenticated_client_session": "true",
                }
                stack.enter_context(
                    self._enter_propagate_attributes(
                        session_id=safe_session,
                        environment=safe_env,
                        version=_ascii_safe(self.app_version, 64),
                        trace_name="agentforge_chat_request",
                        tags=["agentforge", f"env:{safe_env}"],
                        metadata=safe_meta,
                    )
                )
                root_span = stack.enter_context(
                    client.start_as_current_observation(
                        name="agentforge_chat_request",
                        as_type="span",
                        metadata={
                            "request_id": self.request_id,
                            "session_id": safe_session,
                            "app_version": self.app_version,
                            "environment": safe_env,
                        },
                    )
                )
                self._exit_stack = stack
                self._root_span = root_span
                self.trace_id = getattr(root_span, "trace_id", None) or client.get_current_trace_id()
                if self.trace_id and hasattr(client, "get_trace_url"):
                    self.trace_url = client.get_trace_url(trace_id=self.trace_id)
            except Exception as e:
                logger.warning(f"Langfuse root trace creation failed (fail-open): {redact_sensitive_text(e)}")
                if self._exit_stack is not None:
                    try:
                        self._exit_stack.close()
                    except Exception:
                        pass
                self._exit_stack = None
                self._root_span = None
                self.trace_id = None
                self.trace_url = None

        return self

    @staticmethod
    def _enter_propagate_attributes(**kwargs: Any):
        from langfuse import propagate_attributes
        return propagate_attributes(**kwargs)

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.total_duration_ms = round((time.perf_counter() - self._start_perf) * 1000.0, 2)
        if exc_val is not None:
            self.record_error("unhandled_request_error", exc_val)
            self.execution_status = "error"

        if self._root_span is not None:
            try:
                summary = self.build_observability_summary()
                update_kwargs: Dict[str, Any] = {
                    "metadata": sanitize_telemetry_data(summary, capture_content=True),
                }
                if self.error_categories:
                    update_kwargs["level"] = "ERROR"
                    update_kwargs["status_message"] = f"errors={','.join(self.error_categories[:5])}"
                self._root_span.update(**update_kwargs)
            except Exception as e:
                logger.warning(f"Failed updating Langfuse root span (ignored): {redact_sensitive_text(e)}")

        if self._exit_stack is not None:
            try:
                self._exit_stack.close()
            except Exception as e:
                logger.warning(f"Failed closing Langfuse trace context (ignored): {redact_sensitive_text(e)}")
            finally:
                self._exit_stack = None
                self._root_span = None

        if self._ctx_token is not None:
            _current_trace_ctx.reset(self._ctx_token)
            self._ctx_token = None

    @contextmanager
    def observe(
        self,
        name: str,
        *,
        as_type: str = "span",
        metadata: Optional[Dict[str, Any]] = None,
        input_data: Optional[Any] = None,
    ) -> Iterator[Optional[Any]]:
        """
        Create a child observation under the active root trace, failing open
        to a no-op if Langfuse is inactive or unavailable.
        """
        client = langfuse_manager.get_client()
        if client is None or self._root_span is None:
            yield None
            return

        capture = langfuse_manager.config.capture_content
        safe_meta = sanitize_telemetry_data(metadata or {}, capture_content=True)
        safe_in = sanitize_telemetry_data(input_data, capture_content=capture) if input_data is not None else None

        span_obj = None
        cm = None
        try:
            cm = client.start_as_current_observation(
                name=name,
                as_type=as_type,  # type: ignore[arg-type]
                metadata=safe_meta,
                input=safe_in,
            )
            span_obj = cm.__enter__()
        except Exception as e:
            logger.warning(f"Langfuse child observation '{name}' start failed (fail-open): {redact_sensitive_text(e)}")
            yield None
            return

        try:
            yield span_obj
        except Exception as exc:
            try:
                if span_obj is not None:
                    span_obj.update(
                        level="ERROR",
                        status_message=redact_sensitive_text(exc)[:300],
                    )
            except Exception:
                pass
            raise
        finally:
            try:
                if cm is not None:
                    cm.__exit__(None, None, None)
            except Exception:
                pass

    def record_error(self, category: str, error: Any, span: Optional[Any] = None) -> None:
        """Record a sanitized error category and message without leaking secrets."""
        clean_cat = _ascii_safe(category or "error", 64) or "error"
        clean_msg = redact_sensitive_text(error)[:300]
        with self._lock:
            if clean_cat not in self.error_categories:
                self.error_categories.append(clean_cat)
            if self.execution_status == "success":
                self.execution_status = "partial_error"

        target = span or self._root_span
        if target is not None:
            try:
                target.update(
                    level="ERROR",
                    status_message=f"[{clean_cat}] {clean_msg}",
                )
            except Exception:
                pass

    def record_tool_execution(
        self,
        *,
        tool_name: str,
        agent_name: str,
        duration_ms: float,
        success: bool,
        failure_category: Optional[str] = None,
    ) -> None:
        with self._lock:
            self.tool_call_count += 1
            self.tool_duration_ms = round(self.tool_duration_ms + max(0.0, duration_ms), 2)
            if not success and failure_category:
                if failure_category not in self.error_categories:
                    self.error_categories.append(failure_category)

    def record_retry_event(
        self,
        *,
        operation: str,
        provider: Optional[str],
        attempt: int,
        failure_category: Optional[str],
        status: str,
        delay_seconds: Optional[float] = None,
        duration_ms: Optional[float] = None,
    ) -> None:
        """Record retry attempts, retry successes, and retry exhaustion cleanly."""
        event = {
            "operation": _ascii_safe(operation, 64),
            "provider": _ascii_safe(provider, 32) if provider else None,
            "attempt": int(attempt),
            "failure_category": _ascii_safe(failure_category, 64) if failure_category else None,
            "status": status,
            "delay_seconds": delay_seconds,
            "duration_ms": duration_ms,
        }
        with self._lock:
            if status == "retrying":
                self.retry_count += 1
            if duration_ms is not None and status in ("retry_succeeded", "retry_exhausted"):
                self.recovery_duration_ms = round(self.recovery_duration_ms + max(0.0, duration_ms), 2)
            if len(self.retry_events) < 50:
                self.retry_events.append(event)

        if self._root_span is not None:
            try:
                with self.observe(
                    f"retry:{event['operation']}:{status}",
                    as_type="span",
                    metadata={k: v for k, v in event.items() if v is not None},
                ) as sp:
                    if sp is not None and status == "retry_exhausted":
                        sp.update(level="ERROR", status_message=f"Retry exhausted ({event['failure_category']})")
            except Exception:
                pass

    def record_circuit_breaker_event(
        self,
        *,
        service: str,
        from_state: str,
        to_state: str,
        reason: str,
    ) -> None:
        """Record circuit breaker state transitions into trace telemetry."""
        event = {
            "service": _ascii_safe(service, 32),
            "from_state": from_state,
            "to_state": to_state,
            "reason": _ascii_safe(reason, 64),
        }
        with self._lock:
            if len(self.circuit_breaker_events) < 30:
                self.circuit_breaker_events.append(event)

        if self._root_span is not None:
            try:
                with self.observe(
                    f"circuit_breaker:{event['service']}",
                    as_type="span",
                    metadata=event,
                ) as sp:
                    if sp is not None and to_state == "OPEN":
                        sp.update(level="WARNING", status_message=f"Circuit OPEN: {event['reason']}")
            except Exception:
                pass

    def record_provider_fallback(
        self,
        *,
        from_provider: str,
        to_provider: str,
        reason: str,
    ) -> None:
        """Record fallback activation from primary LLM provider to backup provider."""
        with self._lock:
            self.fallback_used = True
            self.fallback_from = from_provider
            self.fallback_to = to_provider
            self.active_provider = to_provider

        if self._root_span is not None:
            try:
                with self.observe(
                    f"provider_fallback:{from_provider}_to_{to_provider}",
                    as_type="span",
                    metadata={
                        "from_provider": from_provider,
                        "to_provider": to_provider,
                        "reason": _ascii_safe(reason, 100),
                    },
                ) as sp:
                    if sp is not None:
                        sp.update(level="WARNING", status_message=f"Fallback {from_provider} -> {to_provider}")
            except Exception:
                pass

    def record_evaluation(
        self,
        eval_result: Any,
        *,
        is_final: bool = True,
        refinement_improved: Optional[bool] = None,
    ) -> None:
        """Record Phase 5 task completion evaluation scores and status without leaking sensitive content."""
        if hasattr(eval_result, "model_dump"):
            ev = eval_result.model_dump(mode="json")
        elif isinstance(eval_result, dict):
            ev = dict(eval_result)
        else:
            return

        dur = ev.get("evaluation_duration_ms")
        raw_status = ev.get("completion_status") or "INCONCLUSIVE"
        status_val = raw_status.value if hasattr(raw_status, "value") else str(raw_status)
        raw_task_type = ev.get("task_type") or "simple_qa"
        task_type_val = raw_task_type.value if hasattr(raw_task_type, "value") else str(raw_task_type)
        model_val = ev.get("evaluator_model")
        attempts = int(ev.get("refinement_attempt") or 0)
        missing = [redact_sensitive_text(str(m))[:200] for m in (ev.get("missing_requirements") or [])[:10]]
        scores = {
            "completeness_score": ev.get("completeness_score"),
            "relevance_score": ev.get("relevance_score"),
            "correctness_score": ev.get("correctness_score"),
            "groundedness_score": ev.get("groundedness_score"),
            "tool_execution_score": ev.get("tool_execution_score"),
            "overall_score": ev.get("overall_score"),
        }

        with self._lock:
            if isinstance(dur, (int, float)):
                self.evaluation_duration_ms = round((self.evaluation_duration_ms or 0.0) + float(dur), 2)
            self.evaluator_model = _ascii_safe(model_val, 128) if model_val else self.evaluator_model
            self.task_type = _ascii_safe(task_type_val, 64)
            self.evaluation_scores = scores
            self.overall_score = ev.get("overall_score")
            self.completion_status = _ascii_safe(status_val, 32)
            self.missing_requirements = missing
            self.refinement_attempts = max(self.refinement_attempts, attempts)
            if refinement_improved is not None:
                self.refinement_improved = refinement_improved
            self.evaluator_status = _ascii_safe(ev.get("evaluator_status"), 32) if ev.get("evaluator_status") else None
            self.evaluation_summary = redact_sensitive_text(str(ev.get("evaluation_summary") or ""))[:300]
            self.score_label = _ascii_safe(ev.get("score_label"), 64) if ev.get("score_label") else "evaluator_estimate"
            self.correctness_verified = bool(ev.get("correctness_verified", False))

            if is_final and status_val == "FAILED" and self.execution_status == "success":
                self.execution_status = "evaluation_failed"
                if "task_completion_failed" not in self.error_categories:
                    self.error_categories.append("task_completion_failed")

        if self._root_span is not None:
            try:
                obs_meta = {
                    "evaluator_model": self.evaluator_model,
                    "evaluator_status": self.evaluator_status,
                    "task_type": self.task_type,
                    "completion_status": self.completion_status,
                    "overall_score": self.overall_score,
                    "completeness_score": scores["completeness_score"],
                    "relevance_score": scores["relevance_score"],
                    "correctness_score": scores["correctness_score"],
                    "groundedness_score": scores["groundedness_score"],
                    "tool_execution_score": scores["tool_execution_score"],
                    "score_label": self.score_label,
                    "correctness_verified": self.correctness_verified,
                    "refinement_attempts": attempts,
                    "refinement_improved": self.refinement_improved,
                    "evaluation_duration_ms": dur,
                    "missing_requirements": missing,
                    "is_final": is_final,
                }
                with self.observe(
                    "evaluation_node",
                    as_type="span",
                    metadata={k: v for k, v in obs_meta.items() if v is not None},
                ) as sp:
                    if sp is not None and status_val == "FAILED":
                        sp.update(level="ERROR", status_message=f"Task completion FAILED (attempt={attempts})")
                    elif sp is not None and status_val == "PARTIALLY_COMPLETED":
                        sp.update(level="WARNING", status_message=f"Task PARTIALLY_COMPLETED (attempt={attempts})")
            except Exception:
                pass

    def record_approval_event(self, event: Dict[str, Any]) -> None:
        """Record sanitized HITL approval lifecycle event to local telemetry and Langfuse (fail-open)."""
        if not isinstance(event, dict):
            return

        safe_ev = {
            "event_type": _ascii_safe(event.get("event_type"), 64),
            "request_id": _ascii_safe(event.get("request_id"), 64),
            "approval_id": _ascii_safe(event.get("approval_id"), 64),
            "thread_id": _ascii_safe(event.get("thread_id"), 128),
            "action_name": _ascii_safe(event.get("action_name"), 64),
            "risk_level": _ascii_safe(event.get("risk_level"), 16),
            "decision": _ascii_safe(event.get("decision"), 32) if event.get("decision") else None,
            "execution_status": _ascii_safe(event.get("execution_status"), 32) if event.get("execution_status") else None,
            "execution_id": _ascii_safe(event.get("execution_id"), 64) if event.get("execution_id") else None,
            "duration_ms": event.get("duration_ms"),
            "timestamp": event.get("timestamp"),
        }
        with self._lock:
            if len(self.approval_events) < 50:
                self.approval_events.append(safe_ev)
            ev_type = safe_ev["event_type"]
            if ev_type == "approval_pending" and self.execution_status == "success":
                self.execution_status = "pending_approval"
            elif ev_type == "approval_rejected" and self.execution_status in ("success", "pending_approval"):
                self.execution_status = "approval_rejected"
            elif ev_type == "approval_execution_completed":
                self.execution_status = "success"
            elif ev_type in ("approval_tampering_detected", "approval_execution_failed"):
                if ev_type not in self.error_categories:
                    self.error_categories.append(ev_type)
                self.execution_status = "error"

        if self._root_span is not None:
            try:
                with self.observe(
                    f"hitl:{safe_ev['event_type']}",
                    as_type="span",
                    metadata={k: v for k, v in safe_ev.items() if v is not None},
                ) as sp:
                    if sp is not None and safe_ev["event_type"] in ("approval_tampering_detected", "approval_execution_failed"):
                        sp.update(level="ERROR", status_message=f"HITL event {safe_ev['event_type']}")
                    elif sp is not None and safe_ev["event_type"] in ("approval_rejected", "approval_expired", "approval_duplicate_attempt"):
                        sp.update(level="WARNING", status_message=f"HITL event {safe_ev['event_type']}")
            except Exception:
                pass

    def get_langchain_callbacks(self) -> List[BaseCallbackHandler]:
        """Return LangChain callbacks attaching Langfuse + local telemetry."""
        callbacks: List[BaseCallbackHandler] = [self.telemetry_callback]
        lf_cb = langfuse_manager.create_callback_handler()
        if lf_cb is not None:
            callbacks.append(lf_cb)
        return callbacks

    def get_langchain_metadata(self) -> Dict[str, Any]:
        """Return safe correlation metadata for LangChain/LangGraph config."""
        metadata = {
            "request_id": self.request_id,
            "session_id": self.session_id,
            "app_version": self.app_version,
            "environment": self.environment,
        }
        if self.user_id:
            metadata["user_id"] = self.user_id
        return metadata

    def build_observability_summary(self) -> Dict[str, Any]:
        """Compile structured telemetry summary for API responses and UI observability."""
        cb = self.telemetry_callback
        elapsed = self.total_duration_ms
        if elapsed is None:
            elapsed = round((time.perf_counter() - self._start_perf) * 1000.0, 2)

        merged_errors = list(dict.fromkeys(self.error_categories + cb.error_categories))

        return {
            "request_id": self.request_id,
            "session_id": self.session_id,
            "selected_agent": self.selected_agent,
            "execution_status": self.execution_status,
            "total_duration_ms": elapsed,
            "router_duration_ms": self.router_duration_ms,
            "specialist_duration_ms": self.specialist_duration_ms,
            "rag_duration_ms": self.rag_duration_ms,
            "tool_duration_ms": self.tool_duration_ms if self.tool_call_count > 0 else None,
            "llm_durations_ms": list(cb.llm_durations_ms),
            "transcription_duration_ms": self.transcription_duration_ms,
            "tts_duration_ms": self.tts_duration_ms,
            "llm_call_count": cb.llm_call_count,
            "tool_call_count": self.tool_call_count,
            "rag_chunk_count": self.rag_chunk_count,
            "rag_status": self.rag_status,
            "audio_status": self.audio_status,
            "active_provider": self.active_provider,
            "fallback_used": self.fallback_used,
            "fallback_from": self.fallback_from,
            "fallback_to": self.fallback_to,
            "retry_count": self.retry_count,
            "recovery_duration_ms": self.recovery_duration_ms if self.retry_count > 0 else 0.0,
            "retry_events": list(self.retry_events),
            "circuit_breaker_events": list(self.circuit_breaker_events),
            "approval_events": list(self.approval_events),
            "evaluation": {
                "completion_status": self.completion_status,
                "evaluator_status": self.evaluator_status,
                "evaluator_model": self.evaluator_model,
                "task_type": self.task_type,
                "overall_score": self.overall_score,
                "completeness_score": self.evaluation_scores.get("completeness_score"),
                "relevance_score": self.evaluation_scores.get("relevance_score"),
                "correctness_score": self.evaluation_scores.get("correctness_score"),
                "groundedness_score": self.evaluation_scores.get("groundedness_score"),
                "tool_execution_score": self.evaluation_scores.get("tool_execution_score"),
                "score_label": self.score_label,
                "correctness_verified": self.correctness_verified,
                "missing_requirements": list(self.missing_requirements),
                "refinement_attempts": self.refinement_attempts,
                "refinement_improved": self.refinement_improved,
                "evaluation_duration_ms": self.evaluation_duration_ms,
                "evaluation_summary": self.evaluation_summary,
            } if self.completion_status is not None else None,
            "model_name": cb.model_name,
            "tokens_available": cb.tokens_available,
            "prompt_tokens": cb.prompt_tokens if cb.tokens_available else None,
            "completion_tokens": cb.completion_tokens if cb.tokens_available else None,
            "total_tokens": cb.total_tokens if cb.tokens_available else None,
            "estimated_cost_usd": cb.estimated_cost_usd,
            "cost_source": cb.cost_source,
            "error_categories": merged_errors,
            "tracing_enabled": langfuse_manager.is_active,
            "trace_id": self.trace_id,
            "trace_url": self.trace_url,
            "environment": self.environment,
            "app_version": self.app_version,
        }


def start_request_trace(
    *,
    request_id: str,
    session_id: str = "default",
    user_id: Optional[str] = None,
    app_version: Optional[str] = None,
    environment: Optional[str] = None,
) -> RequestTraceContext:
    """Create a RequestTraceContext configured from active runtime settings."""
    cfg = langfuse_manager.config
    return RequestTraceContext(
        request_id=request_id,
        session_id=session_id,
        user_id=user_id,
        app_version=app_version or cfg.release,
        environment=environment or cfg.environment,
    )
