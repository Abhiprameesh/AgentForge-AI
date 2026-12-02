"""
AgentForge AI - Centralized Langfuse Client & Privacy Masking Configuration
Uses Langfuse Python SDK (v5.x OpenTelemetry-native API) with strict fail-open
behavior and privacy-first metadata-only defaults.
"""

from dataclasses import dataclass
import logging
import os
import sys
import threading
from typing import Any, Dict, Optional, Set
from urllib.parse import urlparse

from security.audit_logger import redact_sensitive_text


logger = logging.getLogger("agentforge.observability.langfuse")
if not logger.handlers:
    _handler = logging.StreamHandler(sys.stderr)
    _handler.setFormatter(logging.Formatter("[%(asctime)s] [%(levelname)s] [Langfuse] %(message)s"))
    logger.addHandler(_handler)
logger.setLevel(logging.INFO)


# Keys that must NEVER be exported to external telemetry under any configuration
ALWAYS_REDACTED_KEYS: Set[str] = {
    "resume_text",
    "raw_pdf",
    "audio_data",
    "audio_response",
    "audio_response_b64",
    "api_key",
    "secret",
    "secret_key",
    "public_key",
    "password",
    "token",
    "authorization",
    "profile_data",
    "user_profile",
    "reasoning",
    "reasoning_content",
    "thinking",
    "thought",
    "chain_of_thought",
    "action_arguments",
    "action_arguments_json",
}

# Content keys masked when LANGFUSE_CAPTURE_CONTENT=false (default metadata-only mode)
CONTENT_MASKED_KEYS: Set[str] = {
    "user_prompt",
    "user_input",
    "prompt",
    "prompts",
    "messages",
    "content",
    "text",
    "response",
    "generations",
    "chunks",
    "results",
}

# Structural/operational keys preserved in metadata-only mode
SAFE_PRESERVED_KEYS: Set[str] = {
    "status",
    "selected_agent",
    "agent_name",
    "tool_name",
    "request_id",
    "session_id",
    "count",
    "duration_ms",
    "failure_category",
    "timezone",
    "category",
    "topic",
    "difficulty",
    "max_results",
    "top_k",
    "max_tool_iterations",
    "tool_iterations",
    "untrusted_content",
    "truncated",
    "model",
    "model_name",
    "prompt_tokens",
    "completion_tokens",
    "total_tokens",
    "tokens_available",
    "estimated_cost_usd",
    "cost_source",
    "execution_status",
    "doc_type",
    "environment",
    "app_version",
    "unauthenticated_client_session",
    "completion_status",
    "task_type",
    "completeness_score",
    "relevance_score",
    "correctness_score",
    "groundedness_score",
    "tool_execution_score",
    "overall_score",
    "score_label",
    "correctness_verified",
    "refinement_attempts",
    "refinement_attempt",
    "refinement_improved",
    "evaluator_model",
    "evaluation_duration_ms",
    "evaluator_status",
    "missing_requirements",
    "identified_issues",
    "evaluation_summary",
    "evaluation",
    "approval_id",
    "thread_id",
    "action_name",
    "risk_level",
    "decision",
    "execution_id",
    "event_type",
    "approval_events",
}


def _parse_bool_env(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    val = raw.strip().lower()
    if val in ("false", "0", "no", "off"):
        return False
    if val in ("true", "1", "yes", "on"):
        return True
    return default


@dataclass
class LangfuseConfig:
    """Validated Langfuse runtime configuration."""
    public_key: str
    secret_key: str
    base_url: str
    enabled: bool
    capture_content: bool
    environment: str
    release: str
    is_cloud: bool
    credentials_present: bool
    validation_error: Optional[str] = None

    @classmethod
    def from_env(cls) -> "LangfuseConfig":
        public_key = os.getenv("LANGFUSE_PUBLIC_KEY", "").strip()
        secret_key = os.getenv("LANGFUSE_SECRET_KEY", "").strip()
        base_url = (
            os.getenv("LANGFUSE_BASE_URL")
            or os.getenv("LANGFUSE_HOST")
            or "https://cloud.langfuse.com"
        ).strip().rstrip("/")
        enabled = _parse_bool_env("LANGFUSE_ENABLED", True)
        capture_content = _parse_bool_env("LANGFUSE_CAPTURE_CONTENT", False)
        environment = os.getenv("LANGFUSE_ENVIRONMENT", os.getenv("AGENTFORGE_ENV", "development")).strip() or "development"
        release = os.getenv("LANGFUSE_RELEASE", os.getenv("AGENTFORGE_VERSION", "3.0.0")).strip() or "3.0.0"

        parsed = urlparse(base_url)
        validation_error: Optional[str] = None
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            validation_error = f"Invalid LANGFUSE_BASE_URL scheme or host: '{redact_sensitive_text(base_url)}'"

        is_cloud = "cloud.langfuse.com" in (parsed.hostname or "").lower()
        credentials_present = bool(public_key and secret_key)

        return cls(
            public_key=public_key,
            secret_key=secret_key,
            base_url=base_url,
            enabled=enabled,
            capture_content=capture_content,
            environment=environment,
            release=release,
            is_cloud=is_cloud,
            credentials_present=credentials_present,
            validation_error=validation_error,
        )


def sanitize_telemetry_data(data: Any, *, capture_content: bool = False, _depth: int = 0) -> Any:
    """
    Recursively redact secrets, strip resume/audio/PII payloads, and enforce
    metadata-only masking unless capture_content=True.
    """
    if _depth > 8:
        return "[TRUNCATED_DEPTH]"

    if data is None or isinstance(data, (bool, int, float)):
        return data

    if isinstance(data, str):
        redacted = redact_sensitive_text(data)
        if not capture_content:
            return f"[CONTENT_REDACTED_METADATA_ONLY len={len(data)}]"
        if len(redacted) > 1000:
            return redacted[:997] + "..."
        return redacted

    if isinstance(data, list):
        if not capture_content and len(data) > 0:
            # Summarize lists of messages/chunks without exporting raw text
            sample_item = data[0]
            if isinstance(sample_item, (str, dict)) and _depth >= 1:
                return [sanitize_telemetry_data(item, capture_content=capture_content, _depth=_depth + 1) for item in data[:10]]
        return [sanitize_telemetry_data(item, capture_content=capture_content, _depth=_depth + 1) for item in data[:20]]

    if isinstance(data, dict):
        sanitized: Dict[str, Any] = {}
        for k, v in data.items():
            key_str = str(k)
            key_lower = key_str.lower()

            if key_lower in ALWAYS_REDACTED_KEYS:
                sanitized[key_str] = "[REDACTED_SENSITIVE_FIELD]"
                continue

            if key_lower in SAFE_PRESERVED_KEYS:
                if isinstance(v, str):
                    sanitized[key_str] = redact_sensitive_text(v)[:200]
                elif isinstance(v, (int, float, bool)) or v is None:
                    sanitized[key_str] = v
                else:
                    sanitized[key_str] = sanitize_telemetry_data(v, capture_content=True, _depth=_depth + 1)
                continue

            if not capture_content and key_lower in CONTENT_MASKED_KEYS:
                if isinstance(v, str):
                    sanitized[key_str] = f"[CONTENT_REDACTED_METADATA_ONLY len={len(v)}]"
                elif isinstance(v, list):
                    sanitized[key_str] = f"[LIST_REDACTED_METADATA_ONLY count={len(v)}]"
                elif isinstance(v, dict):
                    sanitized[key_str] = sanitize_telemetry_data(v, capture_content=False, _depth=_depth + 1)
                else:
                    sanitized[key_str] = "[CONTENT_REDACTED_METADATA_ONLY]"
                continue

            # For error strings, redact secrets but preserve error message structure
            if key_lower in ("error", "status_message", "failure_category") and isinstance(v, str):
                sanitized[key_str] = redact_sensitive_text(v)[:300]
                continue

            sanitized[key_str] = sanitize_telemetry_data(v, capture_content=capture_content, _depth=_depth + 1)
        return sanitized

    # Fallback for custom objects (e.g. LangChain messages)
    if hasattr(data, "content"):
        raw_content = getattr(data, "content", "")
        if not capture_content:
            return f"[MESSAGE_REDACTED_METADATA_ONLY len={len(str(raw_content))}]"
        return redact_sensitive_text(str(raw_content))[:500]

    text_repr = redact_sensitive_text(str(data))
    return f"[OBJECT_REDACTED len={len(text_repr)}]" if not capture_content else text_repr[:500]


class LangfuseManager:
    """
    Singleton lifecycle manager for the Langfuse SDK client.
    Ensures zero duplicate clients, fail-open degradation on missing credentials
    or connection failures, and clean flush/shutdown hooks.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._client: Optional[Any] = None
        self._initialized: bool = False
        self._config: LangfuseConfig = LangfuseConfig.from_env()

    @property
    def config(self) -> LangfuseConfig:
        return self._config

    @property
    def is_active(self) -> bool:
        return self._initialized and self._client is not None and self._config.enabled

    def _build_mask_fn(self, capture_content: bool):
        def _mask(*, data: Any, **kwargs: Any) -> Any:
            try:
                return sanitize_telemetry_data(data, capture_content=capture_content)
            except Exception:
                return "[MASKING_FALLBACK]"

        return _mask

    def initialize(self, force_reinit: bool = False) -> Optional[Any]:
        """Initialize or return the singleton Langfuse client. Never raises."""
        with self._lock:
            if self._initialized and not force_reinit:
                return self._client

            if force_reinit and self._client is not None:
                try:
                    self._client.shutdown()
                except Exception:
                    pass
                self._client = None

            self._config = LangfuseConfig.from_env()
            self._initialized = True

            if not self._config.enabled:
                logger.info("Langfuse tracing is disabled via LANGFUSE_ENABLED=false.")
                self._client = None
                return None

            if not self._config.credentials_present:
                logger.info("Langfuse credentials not configured; tracing running in fail-open no-op mode.")
                self._client = None
                return None

            if self._config.validation_error:
                logger.warning(f"Langfuse configuration invalid ({self._config.validation_error}); tracing disabled.")
                self._client = None
                return None

            try:
                from langfuse import Langfuse

                self._client = Langfuse(
                    public_key=self._config.public_key,
                    secret_key=self._config.secret_key,
                    base_url=self._config.base_url,
                    tracing_enabled=True,
                    environment=self._config.environment,
                    release=self._config.release,
                    mask=self._build_mask_fn(self._config.capture_content),
                )
                logger.info(
                    f"Langfuse client initialized (base_url={self._config.base_url}, "
                    f"env={self._config.environment}, capture_content={self._config.capture_content})."
                )
                return self._client
            except Exception as e:
                logger.warning(f"Langfuse initialization failed (fail-open): {redact_sensitive_text(e)}")
                self._client = None
                return None

    def get_client(self) -> Optional[Any]:
        """Return initialized Langfuse client or None if disabled/unavailable."""
        if not self._initialized:
            return self.initialize()
        return self._client if self._config.enabled else None

    def create_callback_handler(self, trace_context: Optional[Dict[str, Any]] = None) -> Optional[Any]:
        """Create a Langfuse LangChain CallbackHandler if tracing is active. Fail-open."""
        client = self.get_client()
        if client is None:
            return None
        try:
            from langfuse.langchain import CallbackHandler
            return CallbackHandler(
                public_key=self._config.public_key,
                trace_context=trace_context,
            )
        except Exception as e:
            logger.warning(f"Failed to create Langfuse CallbackHandler (fail-open): {redact_sensitive_text(e)}")
            return None

    def flush(self) -> None:
        """Flush buffered spans/events safely without raising."""
        client = self._client
        if client is None:
            return
        try:
            client.flush()
        except Exception as e:
            logger.warning(f"Langfuse flush failed (ignored): {redact_sensitive_text(e)}")

    def shutdown(self) -> None:
        """Flush and shutdown the Langfuse client cleanly on app termination."""
        with self._lock:
            client = self._client
            self._client = None
            self._initialized = False
        if client is not None:
            try:
                client.flush()
                client.shutdown()
                logger.info("Langfuse client flushed and shut down cleanly.")
            except Exception as e:
                logger.warning(f"Langfuse shutdown warning: {redact_sensitive_text(e)}")


# Global singleton manager
langfuse_manager = LangfuseManager()
