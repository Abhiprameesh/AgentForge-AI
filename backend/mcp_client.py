"""
AgentForge AI - Model Context Protocol (MCP) Client
Connects to the MCP server, discovers tools dynamically, converts them to
LangChain-compatible StructuredTools, manages connection lifecycles, and routes
all tool invocations through the centralized Security PolicyEngine + Resilience layer.
"""

import asyncio
import os
import sys
import time
from typing import Any, Callable, Dict, List, Optional

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field, create_model

from logging_config import get_logger
from observability.tracing import get_current_trace_context
from resilience.circuit_breaker import circuit_breaker_registry
from resilience.exceptions import CircuitBreakerOpenError, OperationTimeoutError, classify_failure_category
from resilience.retry import aexecute_with_retry
from resilience.timeout import get_timeout_config, run_async_with_timeout, run_sync_with_timeout
from security.audit_logger import redact_sensitive_text
from security.request_context import authenticated_user_context
from security.policy_engine import AGENT_TOOL_PERMISSIONS, policy_engine
from security.validators import (
    GenerateMLInterviewQuestionInput,
    GetCurrentTimeInput,
    MotivationalQuoteInput,
    QueryResearchPapersInput,
    ResumeTipInput,
    TOOL_INPUT_SCHEMAS,
    WebSearchInput,
)

logger = get_logger("mcp_client")

# Mapping of agent names to authorized tools (sourced from centralized policy)
AGENT_TOOL_MAPPING: Dict[str, List[str]] = {
    agent: sorted(tools) for agent, tools in AGENT_TOOL_PERMISSIONS.items()
}

TOOL_SCHEMA_REGISTRY = TOOL_INPUT_SCHEMAS


def _json_schema_to_pydantic(model_name: str, schema: Dict[str, Any]):
    """Convert an arbitrary MCP tool JSON Schema to a Pydantic model for remote discovery."""
    if model_name in TOOL_SCHEMA_REGISTRY:
        return TOOL_SCHEMA_REGISTRY[model_name]

    fields = {}
    properties = schema.get("properties", {}) if isinstance(schema, dict) else {}
    required = set(schema.get("required", [])) if isinstance(schema, dict) else set()

    type_map = {
        "string": str,
        "integer": int,
        "boolean": bool,
        "number": float,
        "array": list,
        "object": dict
    }

    for field_name, field_info in properties.items():
        raw_type = field_info.get("type", "string") if isinstance(field_info, dict) else "string"
        py_type = type_map.get(raw_type, str)
        desc = field_info.get("description", "") if isinstance(field_info, dict) else ""

        if field_name in required:
            field_def = Field(..., description=desc)
        else:
            default_val = field_info.get("default", None) if isinstance(field_info, dict) else None
            field_def = Field(default=default_val, description=desc)

        fields[field_name] = (py_type, field_def)

    if not fields:
        return create_model(f"{model_name}_EmptyArgs")

    return create_model(f"{model_name}_Args", **fields)


class MCPClientManager:
    """
    Manages connections to the MCP Server, discovers tools, wraps them as
    LangChain StructuredTools, and enforces security + resilience policies.
    """

    def __init__(self, transport: Optional[str] = None):
        self.transport = (transport or os.getenv("MCP_TRANSPORT", "direct")).lower()
        self.server_url = os.getenv("MCP_SERVER_URL", "")
        self.tools: List[StructuredTool] = []
        self._tool_specs: List[Dict[str, Any]] = []
        self._raw_executors: Dict[str, Callable[..., Any]] = {}
        self._async_raw_executors: Dict[str, Callable[..., Any]] = {}
        self._session = None
        self._exit_stack = None
        self._is_initialized = False

    async def initialize(self) -> List[StructuredTool]:
        """Initialize connection to MCP server with retry on remote transports and direct fallback."""
        if self._is_initialized and self.tools:
            return self.tools

        logger.info(f"Initializing MCP client using transport: {self.transport}")

        try:
            if self.transport == "direct":
                self._initialize_direct()
            elif self.transport == "stdio":
                await aexecute_with_retry(
                    self._initialize_stdio,
                    operation_name="mcp_stdio_connect",
                    provider="mcp_remote",
                )
            elif self.transport == "sse":
                breaker = circuit_breaker_registry.get("mcp_remote")
                await breaker.acall(
                    lambda: aexecute_with_retry(
                        self._initialize_sse,
                        operation_name="mcp_sse_connect",
                        provider="mcp_remote",
                    )
                )
            else:
                logger.warning(f"Unknown transport '{self.transport}', falling back to direct")
                self._initialize_direct()

            self._is_initialized = True
            logger.info(
                f"MCP client initialized successfully with {len(self.tools)} tools: "
                f"{[t.name for t in self.tools]}"
            )
            return self.tools

        except Exception as e:
            logger.error(
                f"Failed to initialize MCP client via {self.transport}: {redact_sensitive_text(e)}",
                extra={"failure_category": "mcp_connection_error"},
            )
            trace_ctx = get_current_trace_context()
            if trace_ctx is not None:
                trace_ctx.record_error("mcp_connection_error", e)
            if self.transport != "direct":
                logger.info("Attempting fallback to direct in-process MCP server...")
                try:
                    self._initialize_direct()
                    self._is_initialized = True
                    logger.info(f"Direct fallback succeeded: {len(self.tools)} tools loaded")
                    return self.tools
                except Exception as ex:
                    logger.error(
                        f"Direct fallback also failed: {redact_sensitive_text(ex)}",
                        extra={"failure_category": "mcp_connection_error"},
                    )

            self.tools = []
            return []

    def _build_structured_tool(
        self,
        *,
        name: str,
        description: str,
        args_schema: Any,
        agent_name: str = "",
    ) -> StructuredTool:
        """Create a policy-enforced StructuredTool bound optionally to a specialist agent."""
        raw_sync = self._raw_executors.get(name)
        raw_async = self._async_raw_executors.get(name)

        if raw_async is not None:
            async def _arun(**kwargs) -> str:
                import json
                res = await policy_engine.aexecute_tool(
                    agent_name=agent_name,
                    tool_name=name,
                    arguments=kwargs,
                    executor=raw_async,
                )
                return json.dumps(res, indent=2)

            def _run(**kwargs) -> str:
                return asyncio.run(_arun(**kwargs))

            return StructuredTool.from_function(
                func=_run,
                coroutine=_arun,
                name=name,
                description=description.strip(),
                args_schema=args_schema,
            )

        def _run_sync(**kwargs) -> str:
            import json
            res = policy_engine.execute_tool(
                agent_name=agent_name,
                tool_name=name,
                arguments=kwargs,
                executor=raw_sync,
            )
            return json.dumps(res, indent=2)

        return StructuredTool.from_function(
            func=_run_sync,
            name=name,
            description=description.strip(),
            args_schema=args_schema,
        )

    def _initialize_direct(self):
        """In-process connection to FastMCP server without subprocess overhead."""
        import mcp_server

        tool_defs = [
            ("web_search", mcp_server.web_search, "Search the live web for up-to-date AI/ML research, industry news, frameworks, or technical documentation using Tavily."),
            ("get_current_time", mcp_server.get_current_time, "Retrieve the current system date and time, day of the week, and ISO-8601 timestamp."),
            ("motivational_quote", mcp_server.motivational_quote, "Retrieve an inspiring, motivational quote focused on AI/ML learning, resilience, and software engineering."),
            ("resume_tip", mcp_server.resume_tip, "Get actionable resume and ATS optimization advice tailored for AI/ML and software engineering job applications."),
            ("generate_ml_interview_question", mcp_server.generate_ml_interview_question, "Generate a realistic Machine Learning or AI interview question with difficulty rating and assessment criteria."),
            ("query_research_papers", mcp_server.query_research_papers, "Query indexed academic research papers in the local ChromaDB vector store for relevant passage citations.")
        ]

        self._raw_executors.clear()
        self._async_raw_executors.clear()
        self._tool_specs.clear()
        converted_tools = []

        for name, func, default_desc in tool_defs:
            args_schema = TOOL_SCHEMA_REGISTRY.get(name) or _json_schema_to_pydantic(name, {})
            self._raw_executors[name] = func
            self._tool_specs.append({
                "name": name,
                "description": default_desc,
                "args_schema": args_schema,
            })
            converted_tools.append(
                self._build_structured_tool(
                    name=name,
                    description=default_desc,
                    args_schema=args_schema,
                    agent_name="",
                )
            )

        self.tools = converted_tools
        self._is_initialized = True

    def _register_remote_tools(self, discovered_tools: Any, session: Any) -> List[StructuredTool]:
        """Register tools discovered over stdio or SSE MCP ClientSession with remote retry/circuit breaker."""
        import json

        self._raw_executors.clear()
        self._async_raw_executors.clear()
        self._tool_specs.clear()
        converted_tools = []
        breaker = circuit_breaker_registry.get("mcp_remote")

        for t in discovered_tools:
            name = t.name
            desc = t.description or f"Execute {name}"
            schema = t.inputSchema if hasattr(t, "inputSchema") else {"type": "object", "properties": {}}
            args_schema = TOOL_SCHEMA_REGISTRY.get(name) or _json_schema_to_pydantic(name, schema)

            def make_remote_exec(t_name: str, sess: Any):
                async def _remote_call(**kwargs) -> Dict[str, Any]:
                    res = await sess.call_tool(t_name, arguments=kwargs)
                    output_parts = [c.text for c in res.content if hasattr(c, "text")]
                    joined = "\n".join(output_parts) if output_parts else str(res)
                    try:
                        parsed = json.loads(joined)
                        return parsed if isinstance(parsed, dict) else {"status": "success", "data": parsed}
                    except Exception:
                        return {"status": "success", "message": joined}

                async def _remote_exec(**kwargs) -> Dict[str, Any]:
                    return await breaker.acall(
                        lambda: aexecute_with_retry(
                            _remote_call,
                            operation_name=f"mcp_remote:{t_name}",
                            provider="mcp_remote",
                            **kwargs,
                        )
                    )

                return _remote_exec

            async_exec = make_remote_exec(name, session)
            self._async_raw_executors[name] = async_exec
            self._raw_executors[name] = lambda _fn=async_exec, **kw: asyncio.run(_fn(**kw))
            self._tool_specs.append({
                "name": name,
                "description": desc,
                "args_schema": args_schema,
            })
            converted_tools.append(
                self._build_structured_tool(
                    name=name,
                    description=desc,
                    args_schema=args_schema,
                    agent_name="",
                )
            )

        return converted_tools

    async def _initialize_stdio(self):
        """Out-of-process stdio connection using official MCP ClientSession."""
        from contextlib import AsyncExitStack
        from mcp.client.session import ClientSession
        from mcp.client.stdio import StdioServerParameters, stdio_client

        server_script = os.path.join(os.path.dirname(__file__), "mcp_server.py")
        server_params = StdioServerParameters(
            command=sys.executable,
            args=["-u", server_script],
            env=dict(os.environ)
        )

        exit_stack = AsyncExitStack()
        read_stream, write_stream = await exit_stack.enter_async_context(stdio_client(server_params))
        session = await exit_stack.enter_async_context(ClientSession(read_stream, write_stream))
        await session.initialize()

        self._session = session
        self._exit_stack = exit_stack

        discovered = await session.list_tools()
        self.tools = self._register_remote_tools(discovered.tools, session)

    async def _initialize_sse(self):
        """Connect via Server-Sent Events (SSE) / Streamable HTTP."""
        if not self.server_url:
            raise ValueError("MCP_SERVER_URL must be set when using 'sse' transport")

        from contextlib import AsyncExitStack
        from mcp.client.session import ClientSession
        from mcp.client.sse import sse_client

        exit_stack = AsyncExitStack()
        read_stream, write_stream = await exit_stack.enter_async_context(sse_client(self.server_url))
        session = await exit_stack.enter_async_context(ClientSession(read_stream, write_stream))
        await session.initialize()

        self._session = session
        self._exit_stack = exit_stack

        discovered = await session.list_tools()
        self.tools = self._register_remote_tools(discovered.tools, session)

    def get_tools(self) -> List[StructuredTool]:
        """Return all discovered LangChain-compatible tools."""
        return self.tools

    def get_tools_for_agent(self, agent_name: str) -> List[StructuredTool]:
        """
        Filter discovered tools down to only those authorized for the given agent,
        and bind the agent identity into each tool's policy-enforced runner.
        """
        normalized_agent = str(agent_name or "").strip().lower()
        allowed_names = set(policy_engine.get_allowed_tools_for_agent(normalized_agent))
        if not allowed_names:
            return []

        if not self._tool_specs and self.tools:
            return [t for t in self.tools if t.name in allowed_names]

        return [
            self._build_structured_tool(
                name=spec["name"],
                description=spec["description"],
                args_schema=spec["args_schema"],
                agent_name=normalized_agent,
            )
            for spec in self._tool_specs
            if spec["name"] in allowed_names
        ]

    def call_tool_secure(
        self,
        *,
        agent_name: str,
        tool_name: str,
        arguments: Optional[Dict[str, Any]] = None,
        session_id: str = "default",
        request_id: str = "unknown",
        user_id: Optional[str] = None,
        timeout_seconds: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Execute an MCP tool exclusively through the centralized PolicyEngine
        with configurable timeout and Langfuse tool-level observation.
        Security denials, invalid inputs, and rate limits NEVER retry.
        """
        if not self._raw_executors:
            self._initialize_direct()

        raw_executor = self._raw_executors.get(tool_name)
        eff_timeout = timeout_seconds if timeout_seconds is not None else get_timeout_config().mcp_tool_timeout_seconds
        trace_ctx = get_current_trace_context()
        start = time.perf_counter()

        def _guarded_executor(**valid_args):
            def _execute_with_identity(**args):
                with authenticated_user_context(user_id):
                    return raw_executor(**args)

            return run_sync_with_timeout(
                _execute_with_identity,
                eff_timeout,
                operation_name=f"mcp_tool:{tool_name or 'unknown'}",
                **valid_args,
            )

        executor_to_run = _guarded_executor if raw_executor is not None else None

        def _invoke():
            try:
                return policy_engine.execute_tool(
                    agent_name=agent_name,
                    tool_name=tool_name,
                    arguments=arguments,
                    executor=executor_to_run,
                    session_id=session_id,
                    request_id=request_id,
                )
            except (OperationTimeoutError, CircuitBreakerOpenError) as res_err:
                return {
                    "status": "error",
                    "error": redact_sensitive_text(res_err),
                    "failure_category": res_err.failure_category,
                }

        if trace_ctx is None:
            return _invoke()

        with trace_ctx.observe(
            f"mcp_tool:{tool_name or 'unknown'}",
            as_type="tool",
            metadata={
                "tool_name": tool_name or "unknown",
                "requesting_agent": agent_name or "unknown",
                "request_id": request_id,
                "user_id": user_id,
            },
        ) as span:
            res = _invoke()
            duration_ms = round((time.perf_counter() - start) * 1000.0, 2)
            success = res.get("status") in ("success", "unavailable")
            failure_cat = res.get("failure_category") or (None if success else "tool_execution_error")
            trace_ctx.record_tool_execution(
                tool_name=tool_name or "unknown",
                agent_name=agent_name or "unknown",
                duration_ms=duration_ms,
                success=success,
                failure_category=failure_cat,
            )
            if span is not None:
                try:
                    update_kwargs: Dict[str, Any] = {
                        "metadata": {
                            "tool_name": tool_name or "unknown",
                            "requesting_agent": agent_name or "unknown",
                            "status": res.get("status"),
                            "duration_ms": duration_ms,
                            "failure_category": failure_cat,
                        }
                    }
                    if not success:
                        update_kwargs["level"] = "ERROR"
                        update_kwargs["status_message"] = redact_sensitive_text(res.get("error", "Tool error"))[:300]
                    span.update(**update_kwargs)
                except Exception:
                    pass
            return res

    async def acall_tool_secure(
        self,
        *,
        agent_name: str,
        tool_name: str,
        arguments: Optional[Dict[str, Any]] = None,
        session_id: str = "default",
        request_id: str = "unknown",
        timeout_seconds: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Async variant of policy-enforced MCP tool execution with cooperative timeout and telemetry."""
        if not self._raw_executors and not self._async_raw_executors:
            self._initialize_direct()

        raw_executor = self._async_raw_executors.get(tool_name) or self._raw_executors.get(tool_name)
        eff_timeout = timeout_seconds if timeout_seconds is not None else get_timeout_config().mcp_tool_timeout_seconds
        trace_ctx = get_current_trace_context()
        start = time.perf_counter()

        async def _guarded_async_executor(**valid_args):
            if asyncio.iscoroutinefunction(raw_executor):
                return await run_async_with_timeout(
                    raw_executor(**valid_args),
                    eff_timeout,
                    operation_name=f"mcp_tool:{tool_name or 'unknown'}",
                )
            return run_sync_with_timeout(
                raw_executor,
                eff_timeout,
                operation_name=f"mcp_tool:{tool_name or 'unknown'}",
                **valid_args,
            )

        executor_to_run = _guarded_async_executor if raw_executor is not None else None

        async def _invoke():
            try:
                return await policy_engine.aexecute_tool(
                    agent_name=agent_name,
                    tool_name=tool_name,
                    arguments=arguments,
                    executor=executor_to_run,
                    session_id=session_id,
                    request_id=request_id,
                )
            except (OperationTimeoutError, CircuitBreakerOpenError) as res_err:
                return {
                    "status": "error",
                    "error": redact_sensitive_text(res_err),
                    "failure_category": res_err.failure_category,
                }

        if trace_ctx is None:
            return await _invoke()

        with trace_ctx.observe(
            f"mcp_tool:{tool_name or 'unknown'}",
            as_type="tool",
            metadata={
                "tool_name": tool_name or "unknown",
                "requesting_agent": agent_name or "unknown",
                "request_id": request_id,
            },
        ) as span:
            res = await _invoke()
            duration_ms = round((time.perf_counter() - start) * 1000.0, 2)
            success = res.get("status") in ("success", "unavailable")
            failure_cat = res.get("failure_category") or (None if success else "tool_execution_error")
            trace_ctx.record_tool_execution(
                tool_name=tool_name or "unknown",
                agent_name=agent_name or "unknown",
                duration_ms=duration_ms,
                success=success,
                failure_category=failure_cat,
            )
            if span is not None:
                try:
                    update_kwargs: Dict[str, Any] = {
                        "metadata": {
                            "tool_name": tool_name or "unknown",
                            "requesting_agent": agent_name or "unknown",
                            "status": res.get("status"),
                            "duration_ms": duration_ms,
                            "failure_category": failure_cat,
                        }
                    }
                    if not success:
                        update_kwargs["level"] = "ERROR"
                        update_kwargs["status_message"] = redact_sensitive_text(res.get("error", "Tool error"))[:300]
                    span.update(**update_kwargs)
                except Exception:
                    pass
            return res

    async def close(self):
        """Cleanly close MCP client session and transport."""
        if self._exit_stack:
            try:
                await self._exit_stack.aclose()
                logger.info("MCP client session closed cleanly.")
            except Exception as e:
                logger.warning(
                    f"Error while closing MCP client session: {redact_sensitive_text(e)}",
                    extra={"failure_category": "mcp_close_error"},
                )
            finally:
                self._exit_stack = None
                self._session = None
                self._is_initialized = False


# Global singleton client manager
mcp_client_manager = MCPClientManager()
