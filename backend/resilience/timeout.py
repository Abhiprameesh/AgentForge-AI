"""
AgentForge AI - Centralized Timeout Configuration & Cooperative Deadline Helpers

LIMITATION NOTICE FOR SYNC OPERATIONS:
Async coroutines (Edge-TTS, LangGraph ainvoke, async MCP calls) are cancelled
cooperatively via `asyncio.wait_for`. Blocking synchronous libraries (PyPDF,
Whisper CPU inference) cannot be forcibly interrupted mid-C-call in Python
threads; we mitigate resource leaks using bounded worker pools, cooperative
`cancel_event` signaling where supported, and native HTTP socket timeouts on
external SDK clients (ChatGroq, ChatGoogleGenerativeAI, TavilyClient).
"""

import asyncio
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeoutError
from dataclasses import dataclass
import inspect
import os
import threading
import time
from typing import Any, Callable, Optional

from logging_config import get_logger
from resilience.exceptions import OperationTimeoutError
from security.audit_logger import redact_sensitive_text


logger = get_logger("resilience.timeout")


def _read_float_env(name: str, default: float, minimum: float = 0.01) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return max(minimum, float(raw.strip()))
    except ValueError:
        return default


@dataclass
class TimeoutConfig:
    """Centralized configurable timeout defaults (in seconds)."""
    llm_timeout_seconds: float = 30.0
    mcp_tool_timeout_seconds: float = 15.0
    web_search_timeout_seconds: float = 15.0
    rag_timeout_seconds: float = 10.0
    pdf_processing_timeout_seconds: float = 20.0
    audio_transcription_timeout_seconds: float = 30.0
    tts_timeout_seconds: float = 20.0
    graph_timeout_seconds: float = 90.0

    @classmethod
    def from_env(cls) -> "TimeoutConfig":
        return cls(
            llm_timeout_seconds=_read_float_env("LLM_TIMEOUT_SECONDS", 30.0),
            mcp_tool_timeout_seconds=_read_float_env("MCP_TOOL_TIMEOUT_SECONDS", 15.0),
            web_search_timeout_seconds=_read_float_env("WEB_SEARCH_TIMEOUT_SECONDS", 15.0),
            rag_timeout_seconds=_read_float_env("RAG_TIMEOUT_SECONDS", 10.0),
            pdf_processing_timeout_seconds=_read_float_env("PDF_PROCESSING_TIMEOUT_SECONDS", 20.0),
            audio_transcription_timeout_seconds=_read_float_env("AUDIO_TRANSCRIPTION_TIMEOUT_SECONDS", 30.0),
            tts_timeout_seconds=_read_float_env("TTS_TIMEOUT_SECONDS", 20.0),
            graph_timeout_seconds=_read_float_env("GRAPH_TIMEOUT_SECONDS", 90.0),
        )


def get_timeout_config() -> TimeoutConfig:
    return TimeoutConfig.from_env()


def compute_graph_deadline(
    max_tool_iterations: int = 5,
    config: Optional[TimeoutConfig] = None,
) -> float:
    """
    Compute the total LangGraph execution deadline accounting for router + specialist
    LLM calls and tool execution hops. Respects explicit GRAPH_TIMEOUT_SECONDS overrides.
    """
    cfg = config or get_timeout_config()
    explicit_graph_env = os.getenv("GRAPH_TIMEOUT_SECONDS")
    if explicit_graph_env is not None and explicit_graph_env.strip():
        return cfg.graph_timeout_seconds

    iters = max(0, int(max_tool_iterations))
    # Router call (1 LLM) + initial specialist call + each tool/followup hop
    hop_budget = (
        cfg.llm_timeout_seconds
        + (iters + 1) * cfg.llm_timeout_seconds
        + iters * cfg.mcp_tool_timeout_seconds
    )
    # Use at least configured default floor while scaling sensibly with iteration allowance
    return round(min(max(cfg.graph_timeout_seconds, hop_budget * 0.5), 300.0), 2)


# Bounded executor for synchronous timeout isolation without unbounded thread growth
_SYNC_TIMEOUT_EXECUTOR = ThreadPoolExecutor(
    max_workers=int(os.getenv("RESILIENCE_SYNC_WORKERS", "8")),
    thread_name_prefix="agentforge-timeout",
)


def _record_timeout_telemetry(operation_name: str, timeout_seconds: float, elapsed_ms: float) -> None:
    logger.warning(
        f"Operation '{operation_name}' exceeded timeout ({timeout_seconds}s).",
        extra={
            "failure_category": "operation_timeout",
            "duration_ms": round(elapsed_ms, 2),
            "timeout_seconds": timeout_seconds,
        },
    )
    try:
        from observability.tracing import get_current_trace_context

        ctx = get_current_trace_context()
        if ctx is not None:
            ctx.record_error(
                "operation_timeout",
                f"{operation_name} timed out after {timeout_seconds}s",
            )
    except Exception:
        pass


async def run_async_with_timeout(
    coro_or_factory: Any,
    timeout_seconds: float,
    *,
    operation_name: str = "async_operation",
) -> Any:
    """
    Execute an awaitable under a strict cooperative `asyncio.wait_for` deadline.
    Cancels the underlying coroutine on timeout and raises OperationTimeoutError.
    """
    start = time.perf_counter()
    coro = coro_or_factory() if callable(coro_or_factory) else coro_or_factory
    try:
        return await asyncio.wait_for(coro, timeout=timeout_seconds)
    except asyncio.TimeoutError as exc:
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        _record_timeout_telemetry(operation_name, timeout_seconds, elapsed_ms)
        raise OperationTimeoutError(
            f"Operation '{operation_name}' timed out after {timeout_seconds}s.",
            operation=operation_name,
            timeout_seconds=timeout_seconds,
        ) from exc


def run_sync_with_timeout(
    fn: Callable[..., Any],
    timeout_seconds: float,
    *args: Any,
    operation_name: str = "sync_operation",
    **kwargs: Any,
) -> Any:
    """
    Execute a synchronous callable in a bounded worker pool with a deadline.
    Passes `cancel_event` if the callable accepts it for cooperative exit.
    """
    start = time.perf_counter()
    cancel_event = threading.Event()
    call_kwargs = dict(kwargs)
    try:
        sig = inspect.signature(fn)
        if "cancel_event" in sig.parameters:
            call_kwargs["cancel_event"] = cancel_event
    except (ValueError, TypeError):
        pass

    # Propagate active contextvars (e.g., RequestTraceContext) into worker thread
    import contextvars
    ctx = contextvars.copy_context()
    future = _SYNC_TIMEOUT_EXECUTOR.submit(ctx.run, fn, *args, **call_kwargs)
    try:
        return future.result(timeout=timeout_seconds)
    except FutureTimeoutError as exc:
        cancel_event.set()
        future.cancel()
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        _record_timeout_telemetry(operation_name, timeout_seconds, elapsed_ms)
        raise OperationTimeoutError(
            f"Operation '{operation_name}' timed out after {timeout_seconds}s.",
            operation=operation_name,
            timeout_seconds=timeout_seconds,
        ) from exc
    except Exception:
        raise
