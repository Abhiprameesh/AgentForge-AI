"""
AgentForge AI - Thread-Safe Circuit Breaker & Service Registry
Prevents cascading failures against unstable external dependencies (Groq, Gemini,
Tavily, remote MCP, Edge-TTS) with CLOSED / OPEN / HALF_OPEN states.
"""

import asyncio
from dataclasses import dataclass
from enum import Enum
import os
import threading
import time
from typing import Any, Callable, Dict, Optional

from logging_config import get_logger
from resilience.exceptions import CircuitBreakerOpenError, is_retryable_exception


logger = get_logger("resilience.circuit_breaker")


class CircuitState(str, Enum):
    CLOSED = "CLOSED"
    OPEN = "OPEN"
    HALF_OPEN = "HALF_OPEN"


def _read_int_env(name: str, default: int, minimum: int = 1) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return max(minimum, int(raw.strip()))
    except ValueError:
        return default


def _read_float_env(name: str, default: float, minimum: float = 0.01) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return max(minimum, float(raw.strip()))
    except ValueError:
        return default


@dataclass
class CircuitBreakerConfig:
    failure_threshold: int = 3
    recovery_timeout_seconds: float = 30.0
    half_open_max_calls: int = 1

    @classmethod
    def from_env(cls) -> "CircuitBreakerConfig":
        return cls(
            failure_threshold=_read_int_env("CB_FAILURE_THRESHOLD", 3, minimum=1),
            recovery_timeout_seconds=_read_float_env("CB_RECOVERY_TIMEOUT_SECONDS", 30.0, minimum=0.01),
            half_open_max_calls=_read_int_env("CB_HALF_OPEN_MAX_CALLS", 1, minimum=1),
        )


class CircuitBreaker:
    """
    Thread-safe circuit breaker supporting sync and async service calls.
    Only transient/upstream failures count toward opening the breaker;
    validation or permission denials never trip an upstream service breaker.
    """

    def __init__(
        self,
        service_name: str,
        *,
        failure_threshold: Optional[int] = None,
        recovery_timeout_seconds: Optional[float] = None,
        half_open_max_calls: Optional[int] = None,
        clock: Optional[Callable[[], float]] = None,
    ):
        defaults = CircuitBreakerConfig.from_env()
        self.service_name = service_name
        self.failure_threshold = failure_threshold if failure_threshold is not None else defaults.failure_threshold
        self.recovery_timeout_seconds = (
            recovery_timeout_seconds if recovery_timeout_seconds is not None else defaults.recovery_timeout_seconds
        )
        self.half_open_max_calls = (
            half_open_max_calls if half_open_max_calls is not None else defaults.half_open_max_calls
        )
        self._clock: Callable[[], float] = clock or time.monotonic

        self._lock = threading.RLock()
        self._state: CircuitState = CircuitState.CLOSED
        self._failure_count: int = 0
        self._opened_at: Optional[float] = None
        self._half_open_in_flight: int = 0

    @property
    def state(self) -> CircuitState:
        with self._lock:
            self._maybe_transition_to_half_open()
            return self._state

    def _emit_transition(self, old_state: CircuitState, new_state: CircuitState, reason: str) -> None:
        if old_state == new_state:
            return
        logger.warning(
            f"Circuit breaker '{self.service_name}' transitioned {old_state.value} -> {new_state.value} ({reason}).",
            extra={
                "provider": self.service_name,
                "breaker_state": new_state.value,
                "from_state": old_state.value,
                "to_state": new_state.value,
                "failure_category": "circuit_breaker_transition",
            },
        )
        try:
            from observability.tracing import get_current_trace_context

            ctx = get_current_trace_context()
            if ctx is not None:
                ctx.record_circuit_breaker_event(
                    service=self.service_name,
                    from_state=old_state.value,
                    to_state=new_state.value,
                    reason=reason,
                )
        except Exception:
            pass

    def _maybe_transition_to_half_open(self) -> None:
        if self._state == CircuitState.OPEN and self._opened_at is not None:
            elapsed = self._clock() - self._opened_at
            if elapsed >= self.recovery_timeout_seconds:
                old = self._state
                self._state = CircuitState.HALF_OPEN
                self._half_open_in_flight = 0
                self._emit_transition(old, self._state, "recovery_timeout_elapsed")

    def before_call(self) -> bool:
        """
        Check permission to execute a call. Returns True if caller holds a HALF_OPEN slot.
        Raises CircuitBreakerOpenError if OPEN or HALF_OPEN probe capacity is saturated.
        """
        with self._lock:
            self._maybe_transition_to_half_open()

            if self._state == CircuitState.OPEN:
                elapsed = self._clock() - (self._opened_at or self._clock())
                retry_after = max(0.0, round(self.recovery_timeout_seconds - elapsed, 2))
                raise CircuitBreakerOpenError(self.service_name, retry_after_seconds=retry_after)

            if self._state == CircuitState.HALF_OPEN:
                if self._half_open_in_flight >= self.half_open_max_calls:
                    raise CircuitBreakerOpenError(self.service_name, retry_after_seconds=1.0)
                self._half_open_in_flight += 1
                return True

            return False

    def record_success(self, was_half_open: bool = False) -> None:
        with self._lock:
            if was_half_open:
                self._half_open_in_flight = max(0, self._half_open_in_flight - 1)
            old = self._state
            self._failure_count = 0
            self._opened_at = None
            self._state = CircuitState.CLOSED
            if old != CircuitState.CLOSED:
                self._emit_transition(old, CircuitState.CLOSED, "probe_succeeded")

    def record_failure(self, exc: BaseException, was_half_open: bool = False) -> None:
        with self._lock:
            if was_half_open:
                self._half_open_in_flight = max(0, self._half_open_in_flight - 1)

            # Non-retryable validation/security/4xx client errors do not indicate service outage
            if not is_retryable_exception(exc):
                return

            if self._state == CircuitState.HALF_OPEN:
                old = self._state
                self._state = CircuitState.OPEN
                self._opened_at = self._clock()
                self._emit_transition(old, CircuitState.OPEN, "half_open_probe_failed")
                return

            self._failure_count += 1
            if self._state == CircuitState.CLOSED and self._failure_count >= self.failure_threshold:
                old = self._state
                self._state = CircuitState.OPEN
                self._opened_at = self._clock()
                self._emit_transition(old, CircuitState.OPEN, f"failure_threshold_reached:{self._failure_count}")

    def reset(self) -> None:
        with self._lock:
            self._state = CircuitState.CLOSED
            self._failure_count = 0
            self._opened_at = None
            self._half_open_in_flight = 0

    def call(self, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        """Synchronously guard a function call with this circuit breaker."""
        is_half_open = self.before_call()
        try:
            res = fn(*args, **kwargs)
            self.record_success(was_half_open=is_half_open)
            return res
        except Exception as exc:
            self.record_failure(exc, was_half_open=is_half_open)
            raise

    async def acall(self, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        """Asynchronously guard a coroutine or async function with this circuit breaker."""
        is_half_open = self.before_call()
        try:
            out = fn(*args, **kwargs)
            res = await out if asyncio.iscoroutine(out) else out
            self.record_success(was_half_open=is_half_open)
            return res
        except Exception as exc:
            self.record_failure(exc, was_half_open=is_half_open)
            raise


class CircuitBreakerRegistry:
    """Thread-safe registry maintaining separate breaker instances per external service."""

    def __init__(self):
        self._lock = threading.Lock()
        self._breakers: Dict[str, CircuitBreaker] = {}

    def get(self, service_name: str) -> CircuitBreaker:
        key = service_name.strip().lower()
        with self._lock:
            if key not in self._breakers:
                self._breakers[key] = CircuitBreaker(key)
            return self._breakers[key]

    def reset_all(self) -> None:
        with self._lock:
            for breaker in self._breakers.values():
                breaker.reset()

    def clear(self) -> None:
        with self._lock:
            self._breakers.clear()

    def snapshot(self) -> Dict[str, str]:
        with self._lock:
            return {name: b.state.value for name, b in self._breakers.items()}


circuit_breaker_registry = CircuitBreakerRegistry()
