"""
AgentForge AI - In-Process Configurable Rate Limiter
Enforces per-tool, per-agent, per-session, and repeated-loop limits.

LIMITATION NOTICE:
Rate limit counters are stored in process memory (`threading.Lock` + `deque`).
This protects a single-instance FastAPI/Uvicorn deployment, does not persist
across server restarts, and does not share state across multiple worker
processes or horizontally scaled instances.
"""

from collections import defaultdict, deque
from dataclasses import dataclass
import hashlib
import json
import os
import threading
import time
from typing import Any, Deque, Dict, Optional


DEFAULT_PER_TOOL_LIMITS: Dict[str, int] = {
    "web_search": 5,
    "query_research_papers": 10,
    "get_current_time": 15,
    "motivational_quote": 10,
    "resume_tip": 10,
    "generate_ml_interview_question": 10,
}


def _read_int_env(name: str, default: int, minimum: int = 1) -> int:
    """Safely parse positive integer environment variable with bounds fallback."""
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        val = int(raw.strip())
        return max(minimum, val)
    except ValueError:
        return default


@dataclass
class RateLimitResult:
    """Result returned by RateLimiter.check_and_consume."""
    allowed: bool
    limit_type: str = "none"
    limit: int = 0
    current_count: int = 0
    retry_after_seconds: float = 0.0
    message: str = "Allowed"


class RateLimiter:
    """
    Thread-safe sliding-window rate limiter supporting:
    1. Per-tool limits
    2. Per-agent limits
    3. Per-session limits
    4. Repeated identical tool-call loop protection
    """

    def __init__(
        self,
        window_seconds: Optional[int] = None,
        default_tool_limit: Optional[int] = None,
        agent_limit: Optional[int] = None,
        session_limit: Optional[int] = None,
        max_identical_calls: Optional[int] = None,
        per_tool_limits: Optional[Dict[str, int]] = None,
    ):
        self._lock = threading.Lock()
        self._tool_buckets: Dict[str, Deque[float]] = defaultdict(deque)
        self._agent_buckets: Dict[str, Deque[float]] = defaultdict(deque)
        self._session_buckets: Dict[str, Deque[float]] = defaultdict(deque)
        self._identical_buckets: Dict[str, Deque[float]] = defaultdict(deque)

        self.configure(
            window_seconds=window_seconds,
            default_tool_limit=default_tool_limit,
            agent_limit=agent_limit,
            session_limit=session_limit,
            max_identical_calls=max_identical_calls,
            per_tool_limits=per_tool_limits,
        )

    def configure(
        self,
        window_seconds: Optional[int] = None,
        default_tool_limit: Optional[int] = None,
        agent_limit: Optional[int] = None,
        session_limit: Optional[int] = None,
        max_identical_calls: Optional[int] = None,
        per_tool_limits: Optional[Dict[str, int]] = None,
    ) -> None:
        """Load limits from explicit overrides or environment variables."""
        with self._lock:
            self.window_seconds = (
                max(1, int(window_seconds))
                if window_seconds is not None
                else _read_int_env("RATE_LIMIT_WINDOW_SECONDS", 60)
            )
            self.default_tool_limit = (
                max(1, int(default_tool_limit))
                if default_tool_limit is not None
                else _read_int_env("RATE_LIMIT_DEFAULT_TOOL_MAX", 15)
            )
            self.agent_limit = (
                max(1, int(agent_limit))
                if agent_limit is not None
                else _read_int_env("RATE_LIMIT_AGENT_MAX", 20)
            )
            self.session_limit = (
                max(1, int(session_limit))
                if session_limit is not None
                else _read_int_env("RATE_LIMIT_SESSION_MAX", 25)
            )
            self.max_identical_calls = (
                max(1, int(max_identical_calls))
                if max_identical_calls is not None
                else _read_int_env("RATE_LIMIT_MAX_IDENTICAL_CALLS", 3)
            )

            resolved_tool_limits: Dict[str, int] = {}
            for tool_name, base_limit in DEFAULT_PER_TOOL_LIMITS.items():
                env_key = f"RATE_LIMIT_TOOL_{tool_name.upper()}"
                resolved_tool_limits[tool_name] = _read_int_env(env_key, base_limit)

            if per_tool_limits:
                for k, v in per_tool_limits.items():
                    resolved_tool_limits[k] = max(1, int(v))

            self.per_tool_limits = resolved_tool_limits

    def reset(self) -> None:
        """Reset all in-memory sliding window buckets."""
        with self._lock:
            self._tool_buckets.clear()
            self._agent_buckets.clear()
            self._session_buckets.clear()
            self._identical_buckets.clear()

    def _prune(self, bucket: Deque[float], now: float) -> None:
        cutoff = now - self.window_seconds
        while bucket and bucket[0] <= cutoff:
            bucket.popleft()

    @staticmethod
    def _hash_call(session_id: str, agent_name: str, tool_name: str, args: Dict[str, Any]) -> str:
        canonical_args = json.dumps(args or {}, sort_keys=True, default=str)
        raw = f"{session_id}:{agent_name}:{tool_name}:{canonical_args}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def check_and_consume(
        self,
        *,
        tool_name: str,
        agent_name: str,
        session_id: str = "default",
        arguments: Optional[Dict[str, Any]] = None,
    ) -> RateLimitResult:
        """
        Atomically check all rate-limit dimensions (identical loop, tool, agent, session).
        Consumes one token across all buckets only if every check passes.
        """
        now = time.monotonic()
        sess = (session_id or "default").strip() or "default"
        agent = (agent_name or "unknown").strip().lower() or "unknown"
        tool = (tool_name or "unknown").strip() or "unknown"
        tool_key = f"{sess}:{tool}"
        agent_key = f"{sess}:{agent}"
        identical_key = self._hash_call(sess, agent, tool, arguments or {})

        with self._lock:
            tool_limit = self.per_tool_limits.get(tool, self.default_tool_limit)

            checks = [
                ("identical_call_loop", identical_key, self._identical_buckets, self.max_identical_calls),
                ("per_tool", tool_key, self._tool_buckets, tool_limit),
                ("per_agent", agent_key, self._agent_buckets, self.agent_limit),
                ("per_session", sess, self._session_buckets, self.session_limit),
            ]

            for limit_type, key, bucket_map, limit_val in checks:
                bucket = bucket_map[key]
                self._prune(bucket, now)
                if len(bucket) >= limit_val:
                    oldest = bucket[0]
                    retry_after = max(0.1, round((oldest + self.window_seconds) - now, 2))
                    return RateLimitResult(
                        allowed=False,
                        limit_type=limit_type,
                        limit=limit_val,
                        current_count=len(bucket),
                        retry_after_seconds=retry_after,
                        message=(
                            f"Rate limit exceeded ({limit_type}): max {limit_val} "
                            f"calls per {self.window_seconds}s. Retry after {retry_after}s."
                        ),
                    )

            # All checks passed: record timestamp atomically
            for _, key, bucket_map, _ in checks:
                bucket_map[key].append(now)

            return RateLimitResult(
                allowed=True,
                limit_type="none",
                limit=tool_limit,
                current_count=len(self._tool_buckets[tool_key]),
                retry_after_seconds=0.0,
                message="Allowed",
            )


# Global singleton rate limiter
rate_limiter = RateLimiter()
