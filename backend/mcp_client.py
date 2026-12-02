"""
AgentForge AI - Model Context Protocol (MCP) Client
Connects to the MCP server, discovers tools dynamically, converts them to
LangChain-compatible StructuredTools, manages connection lifecycles, and routes
all tool invocations through the centralized Security PolicyEngine.
"""

import asyncio
import logging
import os
import sys
from typing import Any, Callable, Dict, List, Optional

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field, create_model

from security.audit_logger import redact_sensitive_text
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

# Setup logger
logger = logging.getLogger("agentforge.mcp_client")
if not logger.handlers:
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(logging.Formatter("[%(asctime)s] [%(levelname)s] [MCP-Client] %(message)s"))
    logger.addHandler(handler)
logger.setLevel(logging.INFO)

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
    LangChain StructuredTools, and enforces security policy checks on every call.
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
        """Initialize connection to MCP server and discover tools."""
        if self._is_initialized and self.tools:
            return self.tools

        logger.info(f"Initializing MCP client using transport: {self.transport}")

        try:
            if self.transport == "direct":
                self._initialize_direct()
            elif self.transport == "stdio":
                await self._initialize_stdio()
            elif self.transport == "sse":
                await self._initialize_sse()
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
            logger.error(f"Failed to initialize MCP client via {self.transport}: {redact_sensitive_text(e)}")
            if self.transport != "direct":
                logger.info("Attempting fallback to direct in-process MCP server...")
                try:
                    self._initialize_direct()
                    self._is_initialized = True
                    logger.info(f"Direct fallback succeeded: {len(self.tools)} tools loaded")
                    return self.tools
                except Exception as ex:
                    logger.error(f"Direct fallback also failed: {redact_sensitive_text(ex)}")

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
            # Unscoped tools carry empty agent_name and are denied unless executed with an authorized agent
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
        """Register tools discovered over stdio or SSE MCP ClientSession."""
        import json

        self._raw_executors.clear()
        self._async_raw_executors.clear()
        self._tool_specs.clear()
        converted_tools = []

        for t in discovered_tools:
            name = t.name
            desc = t.description or f"Execute {name}"
            schema = t.inputSchema if hasattr(t, "inputSchema") else {"type": "object", "properties": {}}
            args_schema = TOOL_SCHEMA_REGISTRY.get(name) or _json_schema_to_pydantic(name, schema)

            def make_remote_exec(t_name: str, sess: Any):
                async def _remote_exec(**kwargs) -> Dict[str, Any]:
                    res = await sess.call_tool(t_name, arguments=kwargs)
                    output_parts = [c.text for c in res.content if hasattr(c, "text")]
                    joined = "\n".join(output_parts) if output_parts else str(res)
                    try:
                        parsed = json.loads(joined)
                        return parsed if isinstance(parsed, dict) else {"status": "success", "data": parsed}
                    except Exception:
                        return {"status": "success", "message": joined}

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
    ) -> Dict[str, Any]:
        """
        Execute an MCP tool exclusively through the centralized PolicyEngine.
        Denied, invalid, or rate-limited calls never reach the raw tool executor.
        """
        if not self._raw_executors:
            self._initialize_direct()

        raw_executor = self._raw_executors.get(tool_name)
        return policy_engine.execute_tool(
            agent_name=agent_name,
            tool_name=tool_name,
            arguments=arguments,
            executor=raw_executor,
            session_id=session_id,
            request_id=request_id,
        )

    async def acall_tool_secure(
        self,
        *,
        agent_name: str,
        tool_name: str,
        arguments: Optional[Dict[str, Any]] = None,
        session_id: str = "default",
        request_id: str = "unknown",
    ) -> Dict[str, Any]:
        """Async variant of policy-enforced MCP tool execution."""
        if not self._raw_executors and not self._async_raw_executors:
            self._initialize_direct()

        raw_executor = self._async_raw_executors.get(tool_name) or self._raw_executors.get(tool_name)
        return await policy_engine.aexecute_tool(
            agent_name=agent_name,
            tool_name=tool_name,
            arguments=arguments,
            executor=raw_executor,
            session_id=session_id,
            request_id=request_id,
        )

    async def close(self):
        """Cleanly close MCP client session and transport."""
        if self._exit_stack:
            try:
                await self._exit_stack.aclose()
                logger.info("MCP client session closed cleanly.")
            except Exception as e:
                logger.warning(f"Error while closing MCP client session: {redact_sensitive_text(e)}")
            finally:
                self._exit_stack = None
                self._session = None
                self._is_initialized = False


# Global singleton client manager
mcp_client_manager = MCPClientManager()
