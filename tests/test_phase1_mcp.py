"""
Phase 1 Verification Tests: MCP Server, Client, and Autonomous Tool Calling
Tests cover all 15 criteria mandated by the Phase 1 Reliability Upgrade.
"""

import os
import sys
import json
import pytest
from typing import Dict, Any

# Prevent network hangs in tests when loading SentenceTransformer
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

# Ensure backend directory is on sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "backend")))

import mcp_server
import mcp_client
from mcp_client import mcp_client_manager
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
from langgraph.graph import END


class TestMCPServerAndTools:
    """Tests 1-5: MCP Server, Discovery, Execution, and Validation"""

    def test_01_mcp_server_initialization(self):
        """Verify MCP server is created and has tools registered."""
        assert mcp_server.mcp is not None
        expected_tools = {
            "web_search",
            "get_current_time",
            "motivational_quote",
            "resume_tip",
            "generate_ml_interview_question",
            "query_research_papers"
        }
        actual_tools = set(mcp_server.TOOL_MAP.keys())
        assert expected_tools.issubset(actual_tools), f"Missing tools: {expected_tools - actual_tools}"

    def test_02_mcp_client_direct_discovery(self):
        """Verify MCP client discovers tools and wraps them as LangChain tools."""
        mcp_client_manager._initialize_direct()
        tools = mcp_client_manager.get_tools()
        assert len(tools) == 6
        tool_names = [t.name for t in tools]
        assert "web_search" in tool_names
        assert "get_current_time" in tool_names
        assert "motivational_quote" in tool_names
        assert "resume_tip" in tool_names
        assert "generate_ml_interview_question" in tool_names
        assert "query_research_papers" in tool_names

    def test_03_agent_tool_partitioning(self):
        """Verify tools are partitioned cleanly per specialist agent."""
        career_tools = [t.name for t in mcp_client_manager.get_tools_for_agent("career")]
        interview_tools = [t.name for t in mcp_client_manager.get_tools_for_agent("interview")]
        research_tools = [t.name for t in mcp_client_manager.get_tools_for_agent("research")]
        resume_tools = [t.name for t in mcp_client_manager.get_tools_for_agent("resume")]

        assert "motivational_quote" in career_tools
        assert "generate_ml_interview_question" in interview_tools
        assert "query_research_papers" in research_tools
        assert "resume_tip" in resume_tools
        assert "generate_ml_interview_question" not in resume_tools

    def test_04_execute_all_mcp_tools(self, monkeypatch):
        """Verify MCP tools, using the free offline fallback for web search."""
        # 1. get_current_time
        res_time = mcp_server.get_current_time(timezone="UTC")
        assert res_time["status"] == "success"
        assert "UTC" in res_time["timezone"]
        assert "current_time" in res_time

        # 2. motivational_quote
        res_quote = mcp_server.motivational_quote(category="learning")
        assert res_quote["status"] == "success"
        assert "quote" in res_quote
        assert res_quote["category"] == "learning"

        # 3. resume_tip
        res_tip = mcp_server.resume_tip(category="ats")
        assert res_tip["status"] == "success"
        assert "tip" in res_tip
        assert res_tip["category"] == "ats"

        # 4. generate_ml_interview_question
        res_iq = mcp_server.generate_ml_interview_question(topic="transformers", difficulty="medium")
        assert res_iq["status"] == "success"
        assert "question" in res_iq
        assert res_iq["topic"] == "transformers"

        # 5. query_research_papers
        import research_agent
        from security.request_context import authenticated_user_context
        monkeypatch.setattr(
            research_agent,
            "retrieve_research_context_status",
            lambda query, n_results, user_id: {"status": "success", "chunks": [], "error": None},
        )
        with authenticated_user_context("7c48b93f-4502-4bc1-8cf4-8f77b813342e"):
            res_rag = mcp_server.query_research_papers(query="attention mechanism", top_k=2)
        assert res_rag["status"] == "success"
        assert "chunks" in res_rag

        # 6. web_search: keep the regression suite strictly offline and quota-free.
        monkeypatch.setattr(mcp_server, "_get_tavily_client", lambda: None)
        res_ws = mcp_server.web_search(query="Python AgentForge AI", max_results=2)
        assert "status" in res_ws

    def test_05_input_validation_and_rejection(self):
        """Verify invalid tool inputs are handled cleanly with structured error responses."""
        # Empty web search query
        res_ws = mcp_server.web_search(query="", max_results=3)
        assert res_ws["status"] == "error"
        assert "empty" in res_ws["error"].lower()

        # Empty research query
        res_rq = mcp_server.query_research_papers(query="", top_k=2)
        assert res_rq["status"] == "error"
        assert "empty" in res_rq["error"].lower()

        # Default fallback for unknown category
        res_tip = mcp_server.resume_tip(category="nonexistent_xyz")
        assert res_tip["status"] == "success"
        assert "tip" in res_tip


class TestLLMToolBindingAndLangGraph:
    """Tests 6-10: Tool binding, LangGraph loop, iterations, and error handling"""

    def test_06_llm_tool_binding(self):
        """Verify model supports .bind_tools(tools) and exposes tool schemas."""
        from agent import llm
        tools = mcp_client_manager.get_tools()
        assert hasattr(llm, "bind_tools"), "LLM must support bind_tools"
        bound = llm.bind_tools(tools)
        assert bound is not None

    def test_07_langgraph_conditional_routing(self):
        """Verify should_continue_or_tool correctly detects tool calls vs completion."""
        from workflow import should_continue_or_tool

        # Case A: Message has tool calls -> route to 'tools'
        state_with_tool = {
            "messages": [
                HumanMessage(content="What time is it?"),
                AIMessage(
                    content="",
                    tool_calls=[{"name": "get_current_time", "args": {"timezone": "UTC"}, "id": "1", "type": "tool_call"}]
                )
            ],
            "tool_iterations": 0,
            "max_tool_iterations": 5
        }
        assert should_continue_or_tool(state_with_tool) == "tools"

        # Case B: Message has no tool calls -> route to END
        state_done = {
            "messages": [
                HumanMessage(content="Hello"),
                AIMessage(content="Hello! How can I help you today?")
            ],
            "tool_iterations": 0,
            "max_tool_iterations": 5
        }
        assert should_continue_or_tool(state_done) == END

    def test_08_route_back_to_specialist_agent(self):
        """Verify route_back_to_agent returns to the correct active specialist agent."""
        from workflow import route_back_to_agent

        assert route_back_to_agent({"selected_agent": "career"}) == "career"
        assert route_back_to_agent({"selected_agent": "interview"}) == "interview"
        assert route_back_to_agent({"selected_agent": "research"}) == "research"
        assert route_back_to_agent({"selected_agent": "resume"}) == "resume"

    def test_09_max_iteration_limit_stops_infinite_loop(self):
        """Verify should_continue_or_tool stops and routes to END when max iterations reached."""
        from workflow import should_continue_or_tool

        state_at_limit = {
            "messages": [
                AIMessage(
                    content="",
                    tool_calls=[{"name": "web_search", "args": {"query": "AI"}, "id": "2", "type": "tool_call"}]
                )
            ],
            "tool_iterations": 5,
            "max_tool_iterations": 5
        }
        # Must terminate at END instead of looping further
        assert should_continue_or_tool(state_at_limit) == END

    def test_10_tool_error_resilience(self):
        """Verify that execute_tool handles unknown tools and bad inputs gracefully without unhandled exceptions."""
        res_unknown = mcp_server.execute_tool("unknown_tool_xyz", {})
        assert res_unknown["status"] == "error"
        assert "Unknown tool" in res_unknown["error"]

        res_known = mcp_server.execute_tool("get_current_time", {"timezone": "local"})
        assert res_known["status"] == "success"


class TestPreservedExistingCapabilities:
    """Tests 11-15: Preserving Resume Analysis, RAG, Memory, and Edge-TTS Voice"""

    def test_11_resume_analysis_preserved(self):
        """Verify analyze_resume tool remains intact and runnable."""
        from tools import analyze_resume
        # Calling analyze_resume with nonexistent path returns error string gracefully
        result = analyze_resume.invoke({"document_id": "9b91d7a0-1038-499e-a73f-a858ea5a3564"})
        assert "Error" in result or "not found" in result.lower() or "failed" in result.lower()

    def test_12_rag_pipeline_preserved(self):
        """Verify retrieve_research_context function is preserved and functional."""
        from research_agent import retrieve_research_context
        res = retrieve_research_context(
            "deep learning", user_id="cdd30fd4-52e2-4657-a142-2668c8f85a85"
        )
        assert isinstance(res, list)

    def test_13_memory_persistence_preserved(self, tmp_path):
        """Verify profile memory and agent memory functions remain operational."""
        from profile_memory import UserProfileStore
        from agent_memory import retrieve_agent_memory

        # This test owns its profile root and never touches user_profile.json.
        store = UserProfileStore(tmp_path / "profiles")
        user_id = "e3e5fca1-773e-4df7-a48a-f0c6864dfd64"
        test_profile = {"career_interest": "MLOps", "skills": ["Docker", "Kubernetes"]}
        store.save(user_id, test_profile)
        loaded = store.load(user_id)
        assert loaded.get("career_interest") == "MLOps"
        assert "Docker" in loaded.get("skills", [])

        # No embeddings are downloaded in the offline test environment.
        mem = retrieve_agent_memory("career", "internship advice", user_id=user_id)
        assert isinstance(mem, list)

    def test_14_fastapi_lifespan_integration(self, monkeypatch):
        """Verify FastAPI app is configured with lifespan and routes exist."""
        import whisper
        monkeypatch.setattr(whisper, "load_model", lambda *args, **kwargs: None)
        from main import app
        assert app.router.lifespan_context is not None
        routes = [route.path for route in app.routes]
        assert "/chat" in routes
        assert "/reset-memory" in routes

    @pytest.mark.asyncio
    async def test_15_async_mcp_client_lifecycle(self):
        """Verify MCP client manager initialize and close lifecycle methods work cleanly."""
        await mcp_client_manager.initialize()
        assert len(mcp_client_manager.get_tools()) == 6
        await mcp_client_manager.close()
