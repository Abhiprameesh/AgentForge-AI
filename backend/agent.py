"""
AgentForge AI - Resilient Multi-Provider LLM Layer
Configures ChatGroq (primary) and ChatGoogleGenerativeAI (fallback) with
SDK internal retries disabled (`max_retries=0`) to prevent nested retries,
enforcing centralized Tenacity retries, per-provider timeouts, independent
circuit breakers, and loop-free fallback tracking.
"""

import os
import sys
from typing import Any, Dict, List, Optional, Set

from dotenv import load_dotenv
from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import Runnable, RunnableConfig
from langchain_core.utils.function_calling import convert_to_openai_tool
from pydantic import Field

from logging_config import get_logger
from observability.tracing import get_current_trace_context
from resilience.circuit_breaker import circuit_breaker_registry
from resilience.exceptions import (
    CircuitBreakerOpenError,
    NonRetryableError,
    OperationTimeoutError,
    ProviderFallbackExhaustedError,
    RetryableError,
    classify_failure_category,
    is_retryable_exception,
)
from resilience.retry import RetryConfig, aexecute_with_retry, execute_with_retry, get_retry_config
from resilience.timeout import get_timeout_config, run_async_with_timeout, run_sync_with_timeout
from security.audit_logger import redact_sensitive_text

# Keep existing tool references for backward compatibility
from tools import (
    analyze_resume,
    generate_ml_interview_question,
    get_current_time,
    motivational_quote,
    resume_tip,
    web_search,
)

load_dotenv(os.path.join(os.path.dirname(__file__), ".env"))
load_dotenv()

logger = get_logger("agent")

tools = [
    get_current_time,
    motivational_quote,
    resume_tip,
    generate_ml_interview_question,
    web_search,
    analyze_resume,
]


class SafeChatGoogleGenerativeAI:
    """Wrapper normalizing Gemini list-typed content blocks into plain strings."""

    def __init__(self, inner_model: Any):
        self._inner = inner_model

    def _normalize(self, res: Any) -> Any:
        if hasattr(res, "content") and isinstance(res.content, list):
            text_parts = [
                part["text"] if isinstance(part, dict) and "text" in part else str(part)
                for part in res.content
            ]
            res.content = "".join(text_parts)
        return res

    def invoke(self, *args, **kwargs):
        return self._normalize(self._inner.invoke(*args, **kwargs))

    async def ainvoke(self, *args, **kwargs):
        if hasattr(self._inner, "ainvoke"):
            return self._normalize(await self._inner.ainvoke(*args, **kwargs))
        return self._normalize(self._inner.invoke(*args, **kwargs))

    def bind_tools(self, tool_list: List[Any], **kwargs) -> "SafeChatGoogleGenerativeAI":
        if hasattr(self._inner, "bind_tools"):
            return SafeChatGoogleGenerativeAI(self._inner.bind_tools(tool_list, **kwargs))
        return self


class LocalOllamaChatModel(BaseChatModel):
    """
    Zero-cost local Ollama chat model adapter (`http://127.0.0.1:11434/api/chat`).
    Inherits LangChain `BaseChatModel` so LangGraph telemetry callbacks, message
    history, and native tool calling (when supported by the Ollama model) work seamlessly.
    """

    model: str = "mistral:latest"
    base_url: str = "http://127.0.0.1:11434"
    temperature: float = 0.0
    timeout_seconds: float = 120.0
    seed: Optional[int] = 42
    supports_tools: bool = False
    bound_tools_schema: List[Dict[str, Any]] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "local_ollama"

    @property
    def _identifying_params(self) -> Dict[str, Any]:
        return {
            "model": self.model,
            "base_url": self.base_url,
            "temperature": self.temperature,
            "seed": self.seed,
            "supports_tools": self.supports_tools,
        }

    @staticmethod
    def _serialize_messages(messages: List[BaseMessage]) -> List[Dict[str, Any]]:
        serialized: List[Dict[str, Any]] = []
        for idx, m in enumerate(messages):
            msg_type = getattr(m, "type", "")
            cls_name = m.__class__.__name__
            if msg_type == "system" or cls_name == "SystemMessage":
                role = "system"
            elif msg_type == "ai" or cls_name == "AIMessage":
                role = "assistant"
            elif msg_type == "tool" or cls_name == "ToolMessage":
                role = "tool"
            else:
                role = "user"

            entry: Dict[str, Any] = {
                "role": role,
                "content": str(getattr(m, "content", "") or ""),
            }
            tc_list = getattr(m, "tool_calls", None)
            if role == "assistant" and isinstance(tc_list, list) and tc_list:
                entry["tool_calls"] = [
                    {
                        "type": "function",
                        "function": {
                            "name": str(tc.get("name") or ""),
                            "arguments": dict(tc.get("args") or {}) if isinstance(tc.get("args"), dict) else {},
                        },
                    }
                    for tc in tc_list
                    if isinstance(tc, dict) and tc.get("name")
                ]
            if role == "tool" and getattr(m, "name", None):
                entry["name"] = str(m.name)
            serialized.append(entry)
        return serialized

    def bind_tools(self, tools: List[Any], **kwargs: Any) -> "LocalOllamaChatModel":
        if not self.supports_tools or not tools:
            return self
        schemas = [convert_to_openai_tool(t) for t in tools]
        return self.model_copy(update={"bound_tools_schema": schemas})

    def _generate(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> ChatResult:
        import json as _json
        import requests as _requests
        import uuid as _uuid

        options: Dict[str, Any] = {"temperature": float(self.temperature)}
        if self.seed is not None:
            options["seed"] = int(self.seed)
        if stop:
            options["stop"] = list(stop)

        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": self._serialize_messages(messages),
            "stream": False,
            "options": options,
        }
        if self.supports_tools and self.bound_tools_schema:
            payload["tools"] = self.bound_tools_schema

        url = f"{self.base_url.rstrip('/')}/api/chat"
        resp = _requests.post(url, json=payload, timeout=float(self.timeout_seconds))
        if resp.status_code >= 500:
            raise RetryableError(
                f"Ollama HTTP {resp.status_code}: {redact_sensitive_text(resp.text)[:300]}",
                provider="ollama",
                status_code=resp.status_code,
            )
        if resp.status_code >= 400:
            raise NonRetryableError(
                f"Ollama HTTP {resp.status_code}: {redact_sensitive_text(resp.text)[:300]}",
                provider="ollama",
                status_code=resp.status_code,
                failure_category=f"ollama_http_{resp.status_code}",
            )

        data = resp.json()
        msg_obj = data.get("message") or {}
        content_text = str(msg_obj.get("content") or "")

        parsed_tool_calls: List[Dict[str, Any]] = []
        raw_tcs = msg_obj.get("tool_calls") or []
        if isinstance(raw_tcs, list):
            for tc in raw_tcs:
                if not isinstance(tc, dict):
                    continue
                fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
                t_name = str(fn.get("name") or "").strip()
                if not t_name:
                    continue
                raw_args = fn.get("arguments")
                if isinstance(raw_args, str):
                    try:
                        raw_args = _json.loads(raw_args)
                    except Exception:
                        raw_args = {}
                parsed_tool_calls.append(
                    {
                        "id": str(tc.get("id") or f"call_{_uuid.uuid4().hex[:12]}"),
                        "name": t_name,
                        "args": dict(raw_args) if isinstance(raw_args, dict) else {},
                        "type": "tool_call",
                    }
                )

        in_tok = data.get("prompt_eval_count")
        out_tok = data.get("eval_count")
        usage_meta = None
        if isinstance(in_tok, int) and isinstance(out_tok, int):
            usage_meta = {
                "input_tokens": in_tok,
                "output_tokens": out_tok,
                "total_tokens": in_tok + out_tok,
            }

        ai_msg = AIMessage(
            content=content_text,
            tool_calls=parsed_tool_calls,
            usage_metadata=usage_meta,
            response_metadata={
                "model_name": str(data.get("model") or self.model),
                "done_reason": data.get("done_reason"),
                "total_duration_ns": data.get("total_duration"),
                "eval_duration_ns": data.get("eval_duration"),
            },
        )
        llm_out: Dict[str, Any] = {"model_name": str(data.get("model") or self.model)}
        if usage_meta:
            llm_out["token_usage"] = {
                "prompt_tokens": usage_meta["input_tokens"],
                "completion_tokens": usage_meta["output_tokens"],
                "total_tokens": usage_meta["total_tokens"],
            }
        return ChatResult(generations=[ChatGeneration(message=ai_msg)], llm_output=llm_out)


def create_ollama_chat_model(
    *,
    model_name: str,
    base_url: Optional[str] = None,
    temperature: float = 0.0,
    timeout_seconds: float = 120.0,
    seed: Optional[int] = 42,
    supports_tools: bool = False,
    retry_config: Optional[RetryConfig] = None,
) -> "ResilientChatModel":
    """
    Create a local-only ResilientChatModel backed strictly by Ollama (no cloud fallback).
    """
    resolved_url = (base_url or os.getenv("OLLAMA_BASE_URL") or "http://127.0.0.1:11434").strip()
    inner = LocalOllamaChatModel(
        model=model_name,
        base_url=resolved_url,
        temperature=float(temperature),
        timeout_seconds=float(timeout_seconds),
        seed=seed,
        supports_tools=bool(supports_tools),
    )
    return ResilientChatModel(
        primary_provider="ollama",
        primary_model=inner,
        fallback_provider=None,
        fallback_model=None,
        retry_config=retry_config or get_retry_config(),
        timeout_seconds=float(timeout_seconds),
    )


class ResilientChatModel(Runnable):
    """
    LangChain Runnable coordinating primary LLM + optional fallback LLM with
    centralized retries, per-attempt timeouts, independent circuit breakers,
    and strict loop-free fallback.
    """

    def __init__(
        self,
        *,
        primary_provider: str,
        primary_model: Any,
        fallback_provider: Optional[str] = None,
        fallback_model: Optional[Any] = None,
        retry_config: Optional[RetryConfig] = None,
        timeout_seconds: Optional[float] = None,
    ):
        self.primary_provider = primary_provider
        self.primary_model = primary_model
        self.fallback_provider = fallback_provider
        self.fallback_model = fallback_model
        self._retry_config = retry_config
        self._timeout_seconds = timeout_seconds

    def _resolve_timeout(self) -> float:
        if self._timeout_seconds is not None:
            return float(self._timeout_seconds)
        return get_timeout_config().llm_timeout_seconds

    def _resolve_retry_config(self) -> RetryConfig:
        return self._retry_config or get_retry_config()

    @staticmethod
    def _should_trigger_fallback(exc: BaseException) -> bool:
        if isinstance(exc, (CircuitBreakerOpenError, OperationTimeoutError)):
            return True
        return is_retryable_exception(exc)

    def _invoke_single_provider(
        self,
        *,
        provider: str,
        model_obj: Any,
        input_data: Any,
        config: Optional[RunnableConfig],
        kwargs: Dict[str, Any],
    ) -> Any:
        breaker = circuit_breaker_registry.get(provider)
        timeout_sec = self._resolve_timeout()
        retry_cfg = self._resolve_retry_config()

        def _call_once():
            def _do_call():
                if config is not None:
                    return model_obj.invoke(input_data, config=config, **kwargs)
                return model_obj.invoke(input_data, **kwargs)

            return run_sync_with_timeout(
                _do_call,
                timeout_sec,
                operation_name=f"llm:{provider}",
            )

        def _retried():
            return execute_with_retry(
                _call_once,
                operation_name=f"llm:{provider}",
                provider=provider,
                config=retry_cfg,
            )

        return breaker.call(_retried)

    async def _ainvoke_single_provider(
        self,
        *,
        provider: str,
        model_obj: Any,
        input_data: Any,
        config: Optional[RunnableConfig],
        kwargs: Dict[str, Any],
    ) -> Any:
        breaker = circuit_breaker_registry.get(provider)
        timeout_sec = self._resolve_timeout()
        retry_cfg = self._resolve_retry_config()

        async def _call_once():
            if hasattr(model_obj, "ainvoke"):
                coro = (
                    model_obj.ainvoke(input_data, config=config, **kwargs)
                    if config is not None
                    else model_obj.ainvoke(input_data, **kwargs)
                )
                return await run_async_with_timeout(
                    coro,
                    timeout_sec,
                    operation_name=f"llm:{provider}",
                )
            return run_sync_with_timeout(
                lambda: model_obj.invoke(input_data, config=config, **kwargs) if config is not None else model_obj.invoke(input_data, **kwargs),
                timeout_sec,
                operation_name=f"llm:{provider}",
            )

        async def _retried():
            return await aexecute_with_retry(
                _call_once,
                operation_name=f"llm:{provider}",
                provider=provider,
                config=retry_cfg,
            )

        return await breaker.acall(_retried)

    def invoke(self, input: Any, config: Optional[RunnableConfig] = None, **kwargs: Any) -> Any:
        attempted: Set[str] = {self.primary_provider}
        trace_ctx = get_current_trace_context()

        try:
            res = self._invoke_single_provider(
                provider=self.primary_provider,
                model_obj=self.primary_model,
                input_data=input,
                config=config,
                kwargs=kwargs,
            )
            if trace_ctx is not None:
                trace_ctx.active_provider = self.primary_provider
            return res
        except Exception as primary_exc:
            if (
                self.fallback_model is None
                or not self.fallback_provider
                or self.fallback_provider in attempted
                or not self._should_trigger_fallback(primary_exc)
            ):
                raise

            attempted.add(self.fallback_provider)
            reason = classify_failure_category(primary_exc)
            logger.warning(
                f"Falling back from {self.primary_provider} to {self.fallback_provider} ({reason}).",
                extra={
                    "provider": self.primary_provider,
                    "fallback_provider": self.fallback_provider,
                    "failure_category": reason,
                },
            )
            if trace_ctx is not None:
                trace_ctx.record_provider_fallback(
                    from_provider=self.primary_provider,
                    to_provider=self.fallback_provider,
                    reason=reason,
                )

            try:
                res = self._invoke_single_provider(
                    provider=self.fallback_provider,
                    model_obj=self.fallback_model,
                    input_data=input,
                    config=config,
                    kwargs=kwargs,
                )
                if trace_ctx is not None:
                    trace_ctx.active_provider = self.fallback_provider
                return res
            except Exception as fallback_exc:
                raise ProviderFallbackExhaustedError(
                    f"Primary ({self.primary_provider}) and fallback ({self.fallback_provider}) failed: "
                    f"{redact_sensitive_text(fallback_exc)}",
                    provider=self.fallback_provider,
                ) from fallback_exc

    async def ainvoke(self, input: Any, config: Optional[RunnableConfig] = None, **kwargs: Any) -> Any:
        attempted: Set[str] = {self.primary_provider}
        trace_ctx = get_current_trace_context()

        try:
            res = await self._ainvoke_single_provider(
                provider=self.primary_provider,
                model_obj=self.primary_model,
                input_data=input,
                config=config,
                kwargs=kwargs,
            )
            if trace_ctx is not None:
                trace_ctx.active_provider = self.primary_provider
            return res
        except Exception as primary_exc:
            if (
                self.fallback_model is None
                or not self.fallback_provider
                or self.fallback_provider in attempted
                or not self._should_trigger_fallback(primary_exc)
            ):
                raise

            attempted.add(self.fallback_provider)
            reason = classify_failure_category(primary_exc)
            logger.warning(
                f"Falling back from {self.primary_provider} to {self.fallback_provider} ({reason}).",
                extra={
                    "provider": self.primary_provider,
                    "fallback_provider": self.fallback_provider,
                    "failure_category": reason,
                },
            )
            if trace_ctx is not None:
                trace_ctx.record_provider_fallback(
                    from_provider=self.primary_provider,
                    to_provider=self.fallback_provider,
                    reason=reason,
                )

            try:
                res = await self._ainvoke_single_provider(
                    provider=self.fallback_provider,
                    model_obj=self.fallback_model,
                    input_data=input,
                    config=config,
                    kwargs=kwargs,
                )
                if trace_ctx is not None:
                    trace_ctx.active_provider = self.fallback_provider
                return res
            except Exception as fallback_exc:
                raise ProviderFallbackExhaustedError(
                    f"Primary ({self.primary_provider}) and fallback ({self.fallback_provider}) failed: "
                    f"{redact_sensitive_text(fallback_exc)}",
                    provider=self.fallback_provider,
                ) from fallback_exc

    def bind_tools(self, tool_list: List[Any], **kwargs: Any) -> "ResilientChatModel":
        bound_primary = (
            self.primary_model.bind_tools(tool_list, **kwargs)
            if hasattr(self.primary_model, "bind_tools")
            else self.primary_model
        )
        bound_fallback = None
        if self.fallback_model is not None:
            bound_fallback = (
                self.fallback_model.bind_tools(tool_list, **kwargs)
                if hasattr(self.fallback_model, "bind_tools")
                else self.fallback_model
            )
        return ResilientChatModel(
            primary_provider=self.primary_provider,
            primary_model=bound_primary,
            fallback_provider=self.fallback_provider,
            fallback_model=bound_fallback,
            retry_config=self._retry_config,
            timeout_seconds=self._timeout_seconds,
        )


def _build_gemini_model(timeout_sec: float) -> Optional[SafeChatGoogleGenerativeAI]:
    google_key = os.getenv("GOOGLE_API_KEY")
    if not google_key:
        return None
    try:
        from langchain_google_genai import ChatGoogleGenerativeAI

        gemini_model = os.getenv("GEMINI_MODEL", "gemini-3-flash-preview")
        raw_gemini = ChatGoogleGenerativeAI(
            model=gemini_model,
            temperature=0.7,
            max_retries=0,  # Disable internal retries; managed centrally by Tenacity
            timeout=timeout_sec,
        )
        return SafeChatGoogleGenerativeAI(raw_gemini)
    except Exception as exc:
        logger.warning(
            f"Failed to initialize Gemini fallback model: {redact_sensitive_text(exc)}",
            extra={"provider": "gemini", "failure_category": "llm_init_error"},
        )
        return None


def _build_legacy_groq_requests_adapter(api_key: str, model: str, timeout_sec: float) -> Any:
    import requests

    class GroqLLM:
        """Fallback requests-based Groq client compatible with LangGraph & LangChain."""

        def __init__(self, api_key: str, model: str, temperature: float = 0.7):
            self.api_key = api_key
            self.model = model
            self.temperature = temperature
            self.url = "https://api.groq.com/openai/v1/chat/completions"

        def invoke(self, prompt, **kwargs):
            messages = []
            if isinstance(prompt, str):
                messages = [{"role": "user", "content": prompt}]
            elif isinstance(prompt, list):
                for m in prompt:
                    if hasattr(m, "content"):
                        role = "user"
                        msg_type = getattr(m, "type", "")
                        cls_name = m.__class__.__name__
                        if msg_type == "system" or cls_name == "SystemMessage":
                            role = "system"
                        elif msg_type == "ai" or cls_name == "AIMessage":
                            role = "assistant"
                        messages.append({"role": role, "content": str(m.content)})
                    elif isinstance(m, dict):
                        messages.append(m)
                    else:
                        messages.append({"role": "user", "content": str(m)})
            else:
                messages = [{"role": "user", "content": str(prompt)}]

            headers = {
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            }
            payload = {
                "model": self.model,
                "messages": messages,
                "temperature": self.temperature,
            }
            res = requests.post(self.url, headers=headers, json=payload, timeout=timeout_sec)
            if res.status_code != 200:
                raise RuntimeError(f"Groq API Error ({res.status_code}): {redact_sensitive_text(res.text)}")
            text = res.json()["choices"][0]["message"]["content"]
            return AIMessage(content=text)

        def bind_tools(self, tool_list, **kwargs):
            return self

    return GroqLLM(api_key=api_key, model=model, temperature=0.7)


def create_resilient_llm() -> Any:
    timeout_sec = get_timeout_config().llm_timeout_seconds
    groq_api_key = os.getenv("GROQ_API_KEY")
    gemini_fallback = _build_gemini_model(timeout_sec)

    if groq_api_key:
        groq_model = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
        try:
            from langchain_groq import ChatGroq

            # Disable SDK internal retries (`max_retries=0`) to avoid nested retries
            primary = ChatGroq(
                model=groq_model,
                api_key=groq_api_key,
                temperature=0.7,
                max_retries=0,
                request_timeout=timeout_sec,
            )
            logger.info(
                f"Initialized ChatGroq primary model ({groq_model}) with fallback={'gemini' if gemini_fallback else 'none'}.",
                extra={"provider": "groq"},
            )
            return ResilientChatModel(
                primary_provider="groq",
                primary_model=primary,
                fallback_provider="gemini" if gemini_fallback else None,
                fallback_model=gemini_fallback,
            )
        except Exception as e:
            logger.warning(
                f"Failed to initialize ChatGroq ({redact_sensitive_text(e)}). Using requests adapter.",
                extra={"provider": "groq", "failure_category": "llm_init_error"},
            )
            adapter = _build_legacy_groq_requests_adapter(groq_api_key, groq_model, timeout_sec)
            return ResilientChatModel(
                primary_provider="groq",
                primary_model=adapter,
                fallback_provider="gemini" if gemini_fallback else None,
                fallback_model=gemini_fallback,
            )

    if gemini_fallback is not None:
        logger.info("Initialized Gemini primary model.", extra={"provider": "gemini"})
        return ResilientChatModel(
            primary_provider="gemini",
            primary_model=gemini_fallback,
        )

    # Graceful placeholder model if neither key is set at import time (fails clearly on invoke)
    from langchain_google_genai import ChatGoogleGenerativeAI

    model_name = os.getenv("GEMINI_MODEL", "gemini-3-flash-preview")
    raw_gemini = ChatGoogleGenerativeAI(
        model=model_name,
        temperature=0.7,
        max_retries=0,
        timeout=timeout_sec,
    )
    logger.info(f"Initialized Gemini model ({model_name}).", extra={"provider": "gemini"})
    return ResilientChatModel(
        primary_provider="gemini",
        primary_model=SafeChatGoogleGenerativeAI(raw_gemini),
    )


llm = create_resilient_llm()
