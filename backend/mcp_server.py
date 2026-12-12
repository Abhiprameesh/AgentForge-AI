"""
AgentForge AI - Model Context Protocol (MCP) Server
Exposes curated, safe, and structured utility tools via the official MCP SDK.
"""

import datetime
import os
import sys
from typing import Any, Dict
import zoneinfo
from dotenv import load_dotenv

# Ensure backend directory is in python path
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

load_dotenv(os.path.join(current_dir, ".env"))
load_dotenv()

from logging_config import get_logger
from resilience.circuit_breaker import circuit_breaker_registry
from resilience.exceptions import CircuitBreakerOpenError, OperationTimeoutError, classify_failure_category
from resilience.retry import execute_with_retry
from resilience.timeout import get_timeout_config, run_sync_with_timeout
from security.audit_logger import redact_sensitive_text
from security.validators import (
    _UNTRUSTED_DATA_NOTICE,
    sanitize_untrusted_text,
    validate_external_url,
    validate_tool_input,
)

logger = get_logger("mcp_server")

# Official MCP SDK import with compatibility fallback across mcp versions
try:
    from mcp.server.mcpserver import MCPServer as FastMCP
except (ImportError, ModuleNotFoundError):
    from mcp.server.fastmcp import FastMCP

# Initialize FastMCP Server instance
mcp = FastMCP("AgentForge-Tools")


def _get_tavily_client():
    """Lazy-loaded Tavily client initialization."""
    api_key = os.getenv("TAVILY_API_KEY")
    if not api_key:
        return None
    try:
        from tavily import TavilyClient
        return TavilyClient(api_key=api_key)
    except Exception as e:
        logger.warning(
            f"Failed to initialize TavilyClient: {redact_sensitive_text(e)}",
            extra={"tool_name": "web_search", "failure_category": "tavily_init_error"},
        )
        return None


# 1. WEB SEARCH TOOL
@mcp.tool(
    name="web_search",
    description="Search the live web for up-to-date AI/ML research, industry news, frameworks, or technical documentation using Tavily."
)
def web_search(query: str, max_results: int = 3) -> Dict[str, Any]:
    """Execute live web search with validation, circuit breaker, Tenacity retries, timeout, and sanitization."""
    valid, validated, err_msg = validate_tool_input("web_search", {"query": query, "max_results": max_results})
    if not valid:
        return {
            "status": "error",
            "error": err_msg or "Invalid web search parameters.",
            "results": [],
            "untrusted_content": True,
            "security_note": _UNTRUSTED_DATA_NOTICE,
        }

    clean_query = validated["query"]
    safe_max = validated["max_results"]

    tavily = _get_tavily_client()
    if not tavily:
        return {
            "status": "unavailable",
            "message": "Tavily web search is not configured or TAVILY_API_KEY is missing.",
            "results": [],
            "untrusted_content": True,
            "security_note": _UNTRUSTED_DATA_NOTICE,
        }

    breaker = circuit_breaker_registry.get("tavily")
    timeout_sec = get_timeout_config().web_search_timeout_seconds

    def _search_once():
        return run_sync_with_timeout(
            lambda: tavily.search(
                query=clean_query,
                search_depth="basic",
                max_results=safe_max,
            ),
            timeout_sec,
            operation_name="tavily_web_search",
        )

    try:
        response = breaker.call(
            lambda: execute_with_retry(
                _search_once,
                operation_name="tavily_web_search",
                provider="tavily",
            )
        )
        if not isinstance(response, dict):
            return {
                "status": "error",
                "error": "Malformed response received from search provider.",
                "results": [],
                "untrusted_content": True,
                "security_note": _UNTRUSTED_DATA_NOTICE,
            }

        formatted_results = []
        raw_results = response.get("results", [])
        if not isinstance(raw_results, list):
            raw_results = []

        for r in raw_results[:safe_max]:
            if not isinstance(r, dict):
                continue
            url = str(r.get("url", ""))
            if url:
                url_ok, _ = validate_external_url(url)
                if not url_ok:
                    continue
            formatted_results.append({
                "title": sanitize_untrusted_text(r.get("title", "Untitled"), max_chars=300),
                "url": url[:2048],
                "content": sanitize_untrusted_text(r.get("content", ""), max_chars=2000),
            })

        return {
            "status": "success",
            "query": clean_query,
            "count": len(formatted_results),
            "results": formatted_results,
            "untrusted_content": True,
            "security_note": _UNTRUSTED_DATA_NOTICE,
        }
    except (CircuitBreakerOpenError, OperationTimeoutError) as res_err:
        return {
            "status": "error",
            "error": redact_sensitive_text(res_err),
            "results": [],
            "untrusted_content": True,
            "security_note": _UNTRUSTED_DATA_NOTICE,
        }
    except Exception as e:
        return {
            "status": "error",
            "error": f"Search execution failed ({classify_failure_category(e)}): {redact_sensitive_text(e)}",
            "results": [],
            "untrusted_content": True,
            "security_note": _UNTRUSTED_DATA_NOTICE,
        }


# 2. CURRENT TIME TOOL
@mcp.tool(
    name="get_current_time",
    description="Retrieve the current system date and time, day of the week, and ISO-8601 timestamp."
)
def get_current_time(timezone: str = "local") -> Dict[str, Any]:
    """Return structured date and time information for 'local', 'UTC', or valid IANA timezones."""
    valid, validated, err_msg = validate_tool_input("get_current_time", {"timezone": timezone})
    if not valid:
        return {
            "status": "error",
            "error": err_msg or "Invalid timezone parameter.",
        }

    tz_name = validated["timezone"]
    try:
        if tz_name == "local":
            now = datetime.datetime.now().astimezone()
        elif tz_name == "UTC":
            now = datetime.datetime.now(datetime.timezone.utc)
        else:
            now = datetime.datetime.now(zoneinfo.ZoneInfo(tz_name))

        return {
            "status": "success",
            "current_time": now.strftime("%Y-%m-%d %H:%M:%S"),
            "iso": now.isoformat(),
            "day_of_week": now.strftime("%A"),
            "timezone": tz_name,
        }
    except Exception as e:
        return {
            "status": "error",
            "error": f"Failed to resolve timezone '{tz_name}': {redact_sensitive_text(e)}",
        }


# 3. MOTIVATIONAL QUOTE TOOL
@mcp.tool(
    name="motivational_quote",
    description="Retrieve an inspiring, motivational quote focused on AI/ML learning, resilience, and software engineering."
)
def motivational_quote(category: str = "general") -> Dict[str, Any]:
    """Return a curated quote for engineering and career learning."""
    quotes = {
        "general": {
            "quote": "Success comes from consistency, deep focus, and continuous iteration.",
            "author": "Engineering Principles"
        },
        "learning": {
            "quote": "The capacity to learn is a gift; the ability to learn is a skill; the willingness to learn is a choice.",
            "author": "Brian Herbert"
        },
        "career": {
            "quote": "Don't wish it were easier, wish you were better. Set the standard in whatever you build.",
            "author": "Jim Rohn"
        }
    }
    safe_cat = str(category or "general").strip().lower()
    selected = quotes.get(safe_cat, quotes["general"])
    return {
        "status": "success",
        "category": safe_cat if safe_cat in quotes else str(category),
        "quote": selected["quote"],
        "author": selected["author"],
    }


# 4. RESUME TIP TOOL
@mcp.tool(
    name="resume_tip",
    description="Get actionable resume and ATS optimization advice tailored for AI/ML and software engineering job applications."
)
def resume_tip(category: str = "general") -> Dict[str, Any]:
    """Return targeted ATS optimization advice."""
    tips = {
        "general": {
            "tip": "Use strong action verbs followed by the Google X-Y-Z formula: Accomplished [X] as measured by [Y], by doing [Z].",
            "example": "Reduced vector query latency by 45% (Y) by implementing an in-memory caching layer with MD5 checksums (Z)."
        },
        "ats": {
            "tip": "Ensure exact keyword matches for target technologies in both your Skills and Experience sections to pass automated parsing filters.",
            "example": "If the job specifies 'PyTorch' and 'LangGraph', use those exact casing terms rather than ambiguous abbreviations."
        },
        "projects": {
            "tip": "Highlight production impact, architecture choices, and benchmarked metrics over tutorial code.",
            "example": "Detail how agents communicate, concurrency management, and latency benchmarks."
        }
    }
    safe_cat = str(category or "general").strip().lower()
    selected = tips.get(safe_cat, tips["general"])
    return {
        "status": "success",
        "category": safe_cat if safe_cat in tips else str(category),
        "tip": selected["tip"],
        "example": selected["example"],
    }


# 5. ML INTERVIEW QUESTION TOOL
@mcp.tool(
    name="generate_ml_interview_question",
    description="Generate a realistic Machine Learning or AI interview question with difficulty rating and assessment criteria."
)
def generate_ml_interview_question(topic: str = "general", difficulty: str = "medium") -> Dict[str, Any]:
    """Return an interview question and evaluation hint."""
    questions = {
        "general": {
            "question": "Can you explain the trade-off between Bias and Variance, and how regularization affects each?",
            "concept": "Overfitting vs Underfitting, L1/L2 penalties",
            "hint": "High bias leads to underfitting; high variance leads to overfitting. Regularization constrains model complexity."
        },
        "transformers": {
            "question": "Why is Multi-Head Self-Attention preferred over single-head attention in the Transformer architecture?",
            "concept": "Subspace representation, diverse attention perspectives",
            "hint": "Multiple heads allow the model to jointly attend to information from different representation subspaces at different positions."
        },
        "rag": {
            "question": "What is the difference between dense retrieval and sparse retrieval in RAG systems, and when would you use a hybrid approach?",
            "concept": "Vector embeddings (cosine) vs BM25 keyword matching",
            "hint": "Dense captures semantic meaning; sparse captures exact keyword and acronym matches. Hybrid balances both."
        }
    }
    safe_topic = str(topic or "general").strip().lower()
    safe_diff = str(difficulty or "medium").strip().lower()
    selected = questions.get(safe_topic, questions["general"])
    return {
        "status": "success",
        "topic": safe_topic if safe_topic in questions else str(topic),
        "difficulty": safe_diff,
        "question": selected["question"],
        "concept": selected["concept"],
        "hint": selected["hint"],
    }


# 6. QUERY RESEARCH PAPERS TOOL
@mcp.tool(
    name="query_research_papers",
    description="Query indexed academic research papers in the local ChromaDB vector store for relevant passage citations."
)
def query_research_papers(query: str, top_k: int = 3) -> Dict[str, Any]:
    """Query research_db vector store safely, distinguishing retrieval failure from empty matches."""
    valid, validated, err_msg = validate_tool_input("query_research_papers", {"query": query, "top_k": top_k})
    if not valid:
        return {
            "status": "error",
            "error": err_msg or "Query parameter is invalid.",
            "chunks": [],
            "untrusted_content": True,
            "security_note": _UNTRUSTED_DATA_NOTICE,
        }

    clean_query = validated["query"]
    safe_k = validated["top_k"]

    try:
        from research_agent import retrieve_research_context_status
        from security.request_context import get_authenticated_user_id
        user_id = get_authenticated_user_id()
        if not user_id:
            return {
                "status": "error",
                "error": "Verified user context is required for private research retrieval.",
                "chunks": [],
                "untrusted_content": True,
                "security_note": _UNTRUSTED_DATA_NOTICE,
            }
        outcome = retrieve_research_context_status(clean_query, n_results=safe_k, user_id=user_id)
        if outcome["status"] in ("error", "unavailable"):
            return {
                "status": "error",
                "error": f"Research paper retrieval is currently unavailable: {redact_sensitive_text(outcome.get('error') or 'RAG unavailable')}",
                "chunks": [],
                "untrusted_content": True,
                "security_note": _UNTRUSTED_DATA_NOTICE,
            }

        chunks = outcome["chunks"]
        return {
            "status": "success",
            "query": clean_query,
            "count": len(chunks),
            "chunks": chunks,
            "untrusted_content": True,
            "security_note": _UNTRUSTED_DATA_NOTICE,
        }
    except Exception as e:
        return {
            "status": "error",
            "error": f"Failed to retrieve research context: {redact_sensitive_text(e)}",
            "chunks": [],
            "untrusted_content": True,
            "security_note": _UNTRUSTED_DATA_NOTICE,
        }


# Global tool mapping for direct inspection and execution
TOOL_MAP = {
    "web_search": web_search,
    "get_current_time": get_current_time,
    "motivational_quote": motivational_quote,
    "resume_tip": resume_tip,
    "generate_ml_interview_question": generate_ml_interview_question,
    "query_research_papers": query_research_papers
}


def execute_tool(name: str, arguments: Dict[str, Any] = None) -> Dict[str, Any]:
    """Execute a registered MCP tool by name safely and return structured result dict."""
    tool_func = TOOL_MAP.get(name)
    if not tool_func:
        return {
            "status": "error",
            "error": f"Unknown tool '{redact_sensitive_text(name)}'."
        }
    args = arguments or {}
    try:
        return tool_func(**args)
    except Exception as e:
        return {
            "status": "error",
            "error": f"Tool execution failed: {redact_sensitive_text(e)}"
        }


if __name__ == "__main__":
    import asyncio
    logger.info("AgentForge MCP Server running on stdio")
    try:
        if hasattr(mcp, "run_stdio_async"):
            asyncio.run(mcp.run_stdio_async())
        else:
            mcp.run()
    except KeyboardInterrupt:
        pass
