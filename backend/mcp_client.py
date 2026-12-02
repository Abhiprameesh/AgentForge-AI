"""
AgentForge AI - Model Context Protocol (MCP) Client
Connects to the MCP server, discovers tools dynamically, converts them to
LangChain-compatible StructuredTools, and manages connection lifecycles.
"""

import os
import sys
import json
import logging
from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field, create_model
from langchain_core.tools import StructuredTool

# Setup logger
logger = logging.getLogger("agentforge.mcp_client")
if not logger.handlers:
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(logging.Formatter("[%(asctime)s] [%(levelname)s] [MCP-Client] %(message)s"))
    logger.addHandler(handler)
logger.setLevel(logging.INFO)

# Mapping of agent names to relevant tools
AGENT_TOOL_MAPPING = {
    "career": [
        "web_search",
        "get_current_time",
        "motivational_quote",
        "generate_ml_interview_question",
        "resume_tip"
    ],
    "research": [
        "query_research_papers",
        "web_search",
        "get_current_time"
    ],
    "interview": [
        "generate_ml_interview_question",
        "get_current_time",
        "motivational_quote"
    ],
    "resume": [
        "resume_tip",
        "web_search"
    ]
}


# Explicit, structured Pydantic models for the 6 MCP tools
class WebSearchInput(BaseModel):
    query: str = Field(description="Search query to lookup on the live web")
    max_results: int = Field(default=3, description="Maximum number of search results to retrieve (1-5)")


class GetCurrentTimeInput(BaseModel):
    timezone: str = Field(default="local", description="Timezone name or 'local'")


class MotivationalQuoteInput(BaseModel):
    category: str = Field(default="general", description="Category of quote: 'general', 'learning', or 'career'")


class ResumeTipInput(BaseModel):
    category: str = Field(default="general", description="Topic of tip: 'general', 'ats', or 'projects'")


class GenerateMLInterviewQuestionInput(BaseModel):
    topic: str = Field(default="general", description="ML topic: 'general', 'transformers', or 'rag'")
    difficulty: str = Field(default="medium", description="Difficulty level: 'easy', 'medium', or 'hard'")


class QueryResearchPapersInput(BaseModel):
    query: str = Field(description="Semantic query to search indexed research paper passages")
    top_k: int = Field(default=3, description="Number of passages to retrieve (1-5)")


TOOL_SCHEMA_REGISTRY = {
    "web_search": WebSearchInput,
    "get_current_time": GetCurrentTimeInput,
    "motivational_quote": MotivationalQuoteInput,
    "resume_tip": ResumeTipInput,
    "generate_ml_interview_question": GenerateMLInterviewQuestionInput,
    "query_research_papers": QueryResearchPapersInput
}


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
    Manages connections to the MCP Server, discovers tools, and wraps them
    as LangChain StructuredTools for LangGraph agent consumption.
    """

    def __init__(self, transport: Optional[str] = None):
        self.transport = transport or os.getenv("MCP_TRANSPORT", "direct").lower()
        self.server_url = os.getenv("MCP_SERVER_URL", "")
        self.tools: List[StructuredTool] = []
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
            logger.info(f"MCP client initialized successfully with {len(self.tools)} tools: {[t.name for t in self.tools]}")
            return self.tools

        except Exception as e:
            logger.error(f"Failed to initialize MCP client via {self.transport}: {e}")
            if self.transport != "direct":
                logger.info("Attempting fallback to direct in-process MCP server...")
                try:
                    self._initialize_direct()
                    self._is_initialized = True
                    logger.info(f"Direct fallback succeeded: {len(self.tools)} tools loaded")
                    return self.tools
                except Exception as ex:
                    logger.error(f"Direct fallback also failed: {ex}")

            self.tools = []
            return []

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

        converted_tools = []
        for name, func, default_desc in tool_defs:
            desc = default_desc
            args_schema = TOOL_SCHEMA_REGISTRY.get(name) or _json_schema_to_pydantic(name, {})

            def make_wrapper(t_func, t_name):
                def _run(**kwargs) -> str:
                    try:
                        res = t_func(**kwargs)
                        return json.dumps(res, indent=2) if isinstance(res, (dict, list)) else str(res)
                    except Exception as err:
                        return json.dumps({"status": "error", "error": f"Tool '{t_name}' execution error: {str(err)}"})
                return _run

            runner = make_wrapper(func, name)
            st_tool = StructuredTool.from_function(
                func=runner,
                name=name,
                description=desc.strip(),
                args_schema=args_schema
            )
            converted_tools.append(st_tool)

        self.tools = converted_tools

    async def _initialize_stdio(self):
        """Out-of-process stdio connection using official MCP ClientSession."""
        from mcp.client.stdio import StdioServerParameters, stdio_client
        from mcp.client.session import ClientSession
        from contextlib import AsyncExitStack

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
        converted_tools = []

        for t in discovered.tools:
            name = t.name
            desc = t.description or f"Execute {name}"
            schema = t.inputSchema if hasattr(t, "inputSchema") else {"type": "object", "properties": {}}
            args_schema = TOOL_SCHEMA_REGISTRY.get(name) or _json_schema_to_pydantic(name, schema)

            def make_stdio_tool(t_name, sess):
                async def _arun(**kwargs) -> str:
                    try:
                        res = await sess.call_tool(t_name, arguments=kwargs)
                        output_parts = [c.text for c in res.content if hasattr(c, "text")]
                        return "\n".join(output_parts) if output_parts else str(res)
                    except Exception as err:
                        return json.dumps({"status": "error", "error": f"Tool '{t_name}' execution error: {str(err)}"})

                def _run(**kwargs) -> str:
                    import asyncio
                    return asyncio.run(_arun(**kwargs))

                return _run, _arun

            sync_run, async_run = make_stdio_tool(name, session)

            st_tool = StructuredTool.from_function(
                func=sync_run,
                coroutine=async_run,
                name=name,
                description=desc.strip(),
                args_schema=args_schema
            )
            converted_tools.append(st_tool)

        self.tools = converted_tools

    async def _initialize_sse(self):
        """Connect via Server-Sent Events (SSE) / Streamable HTTP."""
        if not self.server_url:
            raise ValueError("MCP_SERVER_URL must be set when using 'sse' transport")

        from mcp.client.sse import sse_client
        from mcp.client.session import ClientSession
        from contextlib import AsyncExitStack

        exit_stack = AsyncExitStack()
        read_stream, write_stream = await exit_stack.enter_async_context(sse_client(self.server_url))
        session = await exit_stack.enter_async_context(ClientSession(read_stream, write_stream))
        await session.initialize()

        self._session = session
        self._exit_stack = exit_stack

        discovered = await session.list_tools()
        converted_tools = []
        for t in discovered.tools:
            name = t.name
            desc = t.description or f"Execute {name}"
            schema = t.inputSchema if hasattr(t, "inputSchema") else {"type": "object", "properties": {}}
            args_schema = TOOL_SCHEMA_REGISTRY.get(name) or _json_schema_to_pydantic(name, schema)

            async def _arun(**kwargs) -> str:
                res = await self._session.call_tool(name, arguments=kwargs)
                output_parts = [c.text for c in res.content if hasattr(c, "text")]
                return "\n".join(output_parts) if output_parts else str(res)

            def _run(**kwargs) -> str:
                import asyncio
                return asyncio.run(_arun(**kwargs))

            st_tool = StructuredTool.from_function(
                func=_run,
                coroutine=_arun,
                name=name,
                description=desc.strip(),
                args_schema=args_schema
            )
            converted_tools.append(st_tool)

        self.tools = converted_tools

    def get_tools(self) -> List[StructuredTool]:
        """Return all discovered LangChain-compatible tools."""
        return self.tools

    def get_tools_for_agent(self, agent_name: str) -> List[StructuredTool]:
        """Filter discovered tools down to only those relevant for the given agent."""
        allowed_names = set(AGENT_TOOL_MAPPING.get(agent_name.lower(), []))
        return [t for t in self.tools if t.name in allowed_names]

    async def close(self):
        """Cleanly close MCP client session and transport."""
        if self._exit_stack:
            try:
                await self._exit_stack.aclose()
                logger.info("MCP client session closed cleanly.")
            except Exception as e:
                logger.warning(f"Error while closing MCP client session: {e}")
            finally:
                self._exit_stack = None
                self._session = None
                self._is_initialized = False


# Global singleton client manager
mcp_client_manager = MCPClientManager()
