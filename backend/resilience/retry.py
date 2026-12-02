"""
AgentForge AI - Tenacity-Backed Retry Policies
Provides exponential backoff with randomized jitter, HTTP Retry-After support,
strict retryable vs. non-retryable classification, and telemetry recording.
"""

import asyncio
from dataclasses import dataclass
import os
import random
import time
from typing import Any, Callable, Optional

from tenacity import (
    AsyncRetrying,
    RetryCallState,
    Retrying,
    retry_if_exception,
    stop_after_attempt,
)
from tenacity.wait import wait_base

from logging_config import get_logger
from resilience.exceptions import (
    classify_failure_category,
    extract_retry_after_seconds,
    is_retryable_exception,
)
from security.audit_logger import redact_sensitive_text


logger = get_logger("resilience.retry")


def _read_int_env(name: str, default: int, minimum: int = 1) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return max(minimum, int(raw.strip()))
    except ValueError:
        return default


def _read_float_env(name: str, default: float, minimum: float = 0.0) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return max(minimum, float(raw.strip()))
    except ValueError:
        return default


@dataclass
class RetryConfig:
    """Centralized retry policy settings configurable via env or overrides."""
    max_attempts: int = 3
    base_delay_seconds: float = 0.5
    max_delay_seconds: float = 8.0
    jitter_seconds: float = 0.25

    @classmethod
    def from_env(cls) -> "RetryConfig":
        return cls(
            max_attempts=_read_int_env("RETRY_MAX_ATTEMPTS", 3, minimum=1),
            base_delay_seconds=_read_float_env("RETRY_BASE_DELAY_SECONDS", 0.5, minimum=0.0),
            max_delay_seconds=_read_float_env("RETRY_MAX_DELAY_SECONDS", 8.0, minimum=0.01),
            jitter_seconds=_read_float_env("RETRY_JITTER_SECONDS", 0.25, minimum=0.0),
        )


def get_retry_config() -> RetryConfig:
    return RetryConfig.from_env()


class RetryAfterOrExponentialJitterWait(wait_base):
    """
    Tenacity wait strategy combining exponential backoff + randomized jitter,
    while honoring server-supplied HTTP Retry-After headers when larger.
    """

    def __init__(self, *, base: float = 0.5, max_wait: float = 8.0, jitter: float = 0.25):
        self.base = max(0.0, float(base))
        self.max_wait = max(0.0, float(max_wait))
        self.jitter = max(0.0, float(jitter))

    def __call__(self, retry_state: RetryCallState) -> float:
        exponent = max(0, retry_state.attempt_number - 1)
        exp_delay = min(self.max_wait, self.base * (2 ** exponent))
        jitter_add = random.uniform(0.0, self.jitter) if self.jitter > 0 else 0.0
        computed = min(self.max_wait + self.jitter, exp_delay + jitter_add)

        if retry_state.outcome and retry_state.outcome.failed:
            exc = retry_state.outcome.exception()
            if exc is not None:
                retry_after = extract_retry_after_seconds(exc)
                if retry_after is not None:
                    return max(computed, retry_after)
        return computed


def _emit_retry_attempt_telemetry(
    *,
    operation_name: str,
    provider: Optional[str],
    retry_state: RetryCallState,
) -> None:
    attempt_num = retry_state.attempt_number
    delay = getattr(retry_state.next_action, "sleep", 0.0) if retry_state.next_action else 0.0
    exc = retry_state.outcome.exception() if retry_state.outcome else None
    category = classify_failure_category(exc) if exc else "transient_error"

    logger.warning(
        f"Retrying '{operation_name}' (attempt {attempt_num}) after {category} in {delay:.2f}s.",
        extra={
            "provider": provider,
            "retry_attempt": attempt_num,
            "failure_category": category,
            "duration_ms": round(delay * 1000.0, 2),
        },
    )
    try:
        from observability.tracing import get_current_trace_context

        ctx = get_current_trace_context()
        if ctx is not None:
            ctx.record_retry_event(
                operation=operation_name,
                provider=provider,
                attempt=attempt_num,
                failure_category=category,
                status="retrying",
                delay_seconds=round(delay, 3),
            )
    except Exception:
        pass


def _emit_retry_outcome_telemetry(
    *,
    operation_name: str,
    provider: Optional[str],
    attempts_used: int,
    succeeded: bool,
    total_duration_ms: float,
    exc: Optional[BaseException] = None,
) -> None:
    if attempts_used <= 1 and succeeded:
        return

    status = "retry_succeeded" if succeeded else "retry_exhausted"
    category = classify_failure_category(exc) if exc else None

    if succeeded:
        logger.info(
            f"Operation '{operation_name}' recovered after {attempts_used} attempts.",
            extra={
                "provider": provider,
                "retry_attempt": attempts_used,
                "duration_ms": round(total_duration_ms, 2),
            },
        )
    elif exc is not None and is_retryable_exception(exc):
        logger.error(
            f"Operation '{operation_name}' exhausted {attempts_used} retry attempts: {redact_sensitive_text(exc)}",
            extra={
                "provider": provider,
                "retry_attempt": attempts_used,
                "failure_category": category,
                "duration_ms": round(total_duration_ms, 2),
            },
        )

    try:
        from observability.tracing import get_current_trace_context

        ctx = get_current_trace_context()
        if ctx is not None:
            ctx.record_retry_event(
                operation=operation_name,
                provider=provider,
                attempt=attempts_used,
                failure_category=category,
                status=status,
                duration_ms=round(total_duration_ms, 2),
            )
    except Exception:
        pass


def execute_with_retry(
    fn: Callable[..., Any],
    *args: Any,
    operation_name: str = "operation",
    provider: Optional[str] = None,
    config: Optional[RetryConfig] = None,
    **kwargs: Any,
) -> Any:
    """Execute a synchronous callable with Tenacity retry, backoff, jitter, and telemetry."""
    cfg = config or get_retry_config()
    wait_strategy = RetryAfterOrExponentialJitterWait(
        base=cfg.base_delay_seconds,
        max_wait=cfg.max_delay_seconds,
        jitter=cfg.jitter_seconds,
    )

    attempts = 0
    start = time.perf_counter()

    def _before_sleep(retry_state: RetryCallState) -> None:
        _emit_retry_attempt_telemetry(
            operation_name=operation_name,
            provider=provider,
            retry_state=retry_state,
        )

    try:
        for attempt in Retrying(
            stop=stop_after_attempt(cfg.max_attempts),
            wait=wait_strategy,
            retry=retry_if_exception(is_retryable_exception),
            before_sleep=_before_sleep,
            reraise=True,
        ):
            with attempt:
                attempts += 1
                result = fn(*args, **kwargs)
        _emit_retry_outcome_telemetry(
            operation_name=operation_name,
            provider=provider,
            attempts_used=attempts,
            succeeded=True,
            total_duration_ms=(time.perf_counter() - start) * 1000.0,
        )
        return result
    except Exception as exc:
        _emit_retry_outcome_telemetry(
            operation_name=operation_name,
            provider=provider,
            attempts_used=attempts,
            succeeded=False,
            total_duration_ms=(time.perf_counter() - start) * 1000.0,
            exc=exc,
        )
        raise


async def aexecute_with_retry(
    fn: Callable[..., Any],
    *args: Any,
    operation_name: str = "async_operation",
    provider: Optional[str] = None,
    config: Optional[RetryConfig] = None,
    **kwargs: Any,
) -> Any:
    """Execute an async callable (or coroutine-returning fn) with Tenacity retry and telemetry."""
    cfg = config or get_retry_config()
    wait_strategy = RetryAfterOrExponentialJitterWait(
        base=cfg.base_delay_seconds,
        max_wait=cfg.max_delay_seconds,
        jitter=cfg.jitter_seconds,
    )

    attempts = 0
    start = time.perf_counter()

    def _before_sleep(retry_state: RetryCallState) -> None:
        _emit_retry_attempt_telemetry(
            operation_name=operation_name,
            provider=provider,
            retry_state=retry_state,
        )

    try:
        async for attempt in AsyncRetrying(
            stop=stop_after_attempt(cfg.max_attempts),
            wait=wait_strategy,
            retry=retry_if_exception(is_retryable_exception),
            before_sleep=_before_sleep,
            reraise=True,
        ):
            with attempt:
                attempts += 1
                out = fn(*args, **kwargs)
                result = await out if asyncio.iscoroutine(out) else out
        _emit_retry_outcome_telemetry(
            operation_name=operation_name,
            provider=provider,
            attempts_used=attempts,
            succeeded=True,
            total_duration_ms=(time.perf_counter() - start) * 1000.0,
        )
        return result
    except Exception as exc:
        _emit_retry_outcome_telemetry(
            operation_name=operation_name,
            provider=provider,
            attempts_used=attempts,
            succeeded=False,
            total_duration_ms=(time.perf_counter() - start) * 1000.0,
            exc=exc,
        )
        raise
