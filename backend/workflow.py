from typing import TypedDict, Annotated, List, Any
import sys

from langgraph.graph import (
    StateGraph,
    END
)
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage

from agent import llm
from mcp_client import mcp_client_manager

# AGENTS & TOOLS
from agents.router_agent import (
    router_agent
)
from agent_memory import (
    store_agent_memory,
    retrieve_agent_memory
)
from research_agent import (
    retrieve_research_context
)

# Ensure MCP tools are ready
if not mcp_client_manager.tools:
    mcp_client_manager._initialize_direct()


# STATE
class AgentState(TypedDict, total=False):
    user_input: str          # Clean user message (for routing and memory retrieval)
    user_prompt: str         # Full context with profile and past memories for LLM
    resume_text: str
    response: str

    selected_agent: str
    retrieved_memories: list
    retrieved_chunks: list

    # Tool calling support
    messages: Annotated[list, add_messages]
    tool_iterations: int
    max_tool_iterations: int


# ROUTER NODE
def router_node(state: AgentState):
    # Route based on the clean user message to prevent profile keywords from biasing the decision
    clean_query = state.get("user_input") or state.get("user_prompt", "")
    selected_agent = router_agent(clean_query)
    return {
        "selected_agent": selected_agent
    }


# RESUME NODE
def resume_node(state: AgentState):
    user_input = state.get("user_input", "")
    prompt = state.get("user_prompt") or user_input
    messages = state.get("messages", [])
    resume_text = state.get("resume_text", "")
    agent_tools = mcp_client_manager.get_tools_for_agent("resume")
    bound_llm = llm.bind_tools(agent_tools) if (agent_tools and hasattr(llm, "bind_tools")) else llm

    tool_iters = state.get("tool_iterations", 0)
    max_tool_iters = state.get("max_tool_iterations", 5)

    if not messages:
        # Initial invocation
        memories = retrieve_agent_memory("resume", user_input)
        memory_context = "\n".join(memories) if memories else "No previous memories."
        resume_context = (
            f"Uploaded Resume Text:\n{resume_text}\n"
            if resume_text
            else "No resume uploaded yet. Ask the user to upload their resume in the sidebar."
        )

        full_prompt = f"""You are a Premium AI Resume Coach and ATS Expert.

Resume Context:
{resume_context}

Previous Conversation Memories:
{memory_context}

User Request:
{prompt}

Responsibilities:
- Analyze the uploaded resume text for ATS keyword alignment, phrasing, and formatting.
- Give clear, bulleted improvement suggestions with specific, actionable examples.
- Map their skills to AI/ML job roles and recommend relevant study topics or project enhancements.
- Answer specific resume questions or critique their profile sections.

Use previous memories if relevant.
Give practical, highly personalized career and resume advice.
"""
        initial_msg = HumanMessage(content=full_prompt)
        ai_msg = bound_llm.invoke([initial_msg])
        has_tools = bool(getattr(ai_msg, "tool_calls", None))

        response_text = ""
        if not has_tools:
            response_text = str(ai_msg.content or "")
            store_agent_memory("resume", f"User:\n{user_input}\n\nAI:\n{response_text}")

        return {
            "messages": [initial_msg, ai_msg],
            "response": response_text,
            "tool_iterations": 0,
            "selected_agent": "resume",
            "retrieved_memories": memories,
            "retrieved_chunks": []
        }
    else:
        # Follow-up invocation in tool execution loop
        tool_iters += 1
        if tool_iters >= max_tool_iters:
            summary_msg = HumanMessage(content="You have reached the tool execution limit. Provide your final advice to the user based on the outputs above.")
            ai_msg = llm.invoke(list(messages) + [summary_msg])
            response_text = str(ai_msg.content or "")
            store_agent_memory("resume", f"User:\n{user_input}\n\nAI:\n{response_text}")
            return {
                "messages": [ai_msg],
                "response": response_text,
                "tool_iterations": tool_iters,
                "selected_agent": "resume"
            }

        ai_msg = bound_llm.invoke(messages)
        has_tools = bool(getattr(ai_msg, "tool_calls", None))

        response_text = ""
        if not has_tools:
            response_text = str(ai_msg.content or "")
            store_agent_memory("resume", f"User:\n{user_input}\n\nAI:\n{response_text}")

        return {
            "messages": [ai_msg],
            "response": response_text,
            "tool_iterations": tool_iters,
            "selected_agent": "resume"
        }


# RESEARCH NODE
def research_node(state: AgentState):
    user_input = state.get("user_input", "")
    prompt = state.get("user_prompt") or user_input
    messages = state.get("messages", [])
    agent_tools = mcp_client_manager.get_tools_for_agent("research")
    bound_llm = llm.bind_tools(agent_tools) if (agent_tools and hasattr(llm, "bind_tools")) else llm

    tool_iters = state.get("tool_iterations", 0)
    max_tool_iters = state.get("max_tool_iterations", 5)

    if not messages:
        # Retrieve memories and RAG research chunks on initial turn
        memories = retrieve_agent_memory("research", user_input)
        memory_context = "\n".join(memories) if memories else "No previous memories."

        retrieved_chunks = []
        try:
            retrieved_chunks = retrieve_research_context(user_input)
            research_context = "\n".join(retrieved_chunks) if retrieved_chunks else "No research papers uploaded or matched."
        except Exception:
            research_context = "No research papers uploaded or matched."

        full_prompt = f"""You are an AI Research Assistant.

Previous Research Memories:
{memory_context}

Research Paper Context:
{research_context}

User Request:
{prompt}

Responsibilities:
- Answer academic and technical questions using the retrieved paper context when available.
- Formulate hypotheses, explain methodology, and suggest ML architectures.
- Cite specific sections or findings from the paper context if relevant.
- If the question cannot be answered from the research context, use web search tool or your ML knowledge.

Respond thoroughly, accurately, and professionally.
"""
        initial_msg = HumanMessage(content=full_prompt)
        ai_msg = bound_llm.invoke([initial_msg])
        has_tools = bool(getattr(ai_msg, "tool_calls", None))

        response_text = ""
        if not has_tools:
            response_text = str(ai_msg.content or "")
            store_agent_memory("research", f"User:\n{user_input}\n\nAI:\n{response_text}")

        return {
            "messages": [initial_msg, ai_msg],
            "response": response_text,
            "tool_iterations": 0,
            "selected_agent": "research",
            "retrieved_memories": memories,
            "retrieved_chunks": retrieved_chunks
        }
    else:
        tool_iters += 1
        if tool_iters >= max_tool_iters:
            summary_msg = HumanMessage(content="You have reached the tool execution limit. Provide your final research answer based on the retrieved information.")
            ai_msg = llm.invoke(list(messages) + [summary_msg])
            response_text = str(ai_msg.content or "")
            store_agent_memory("research", f"User:\n{user_input}\n\nAI:\n{response_text}")
            return {
                "messages": [ai_msg],
                "response": response_text,
                "tool_iterations": tool_iters,
                "selected_agent": "research"
            }

        ai_msg = bound_llm.invoke(messages)
        has_tools = bool(getattr(ai_msg, "tool_calls", None))

        response_text = ""
        if not has_tools:
            response_text = str(ai_msg.content or "")
            store_agent_memory("research", f"User:\n{user_input}\n\nAI:\n{response_text}")

        return {
            "messages": [ai_msg],
            "response": response_text,
            "tool_iterations": tool_iters,
            "selected_agent": "research"
        }


# INTERVIEW NODE
def interview_node(state: AgentState):
    user_input = state.get("user_input", "")
    prompt = state.get("user_prompt") or user_input
    messages = state.get("messages", [])
    agent_tools = mcp_client_manager.get_tools_for_agent("interview")
    bound_llm = llm.bind_tools(agent_tools) if (agent_tools and hasattr(llm, "bind_tools")) else llm

    tool_iters = state.get("tool_iterations", 0)
    max_tool_iters = state.get("max_tool_iterations", 5)

    if not messages:
        memories = retrieve_agent_memory("interview", user_input)
        memory_context = "\n".join(memories) if memories else "No previous memories."

        full_prompt = f"""You are an Expert Technical Interviewer.

Previous Interview Memories:
{memory_context}

User Request / Answer:
{prompt}

Responsibilities:
- Conduct a mock interview based on the user's resume and career interests.
- Ask one question at a time.
- Evaluate the user's answer constructively and give brief feedback before asking the next question.
- Be professional but encouraging.
- Keep your responses concise since they will be spoken out loud via text-to-speech.

Respond directly to the user as if you are speaking to them in an interview.
"""
        initial_msg = HumanMessage(content=full_prompt)
        ai_msg = bound_llm.invoke([initial_msg])
        has_tools = bool(getattr(ai_msg, "tool_calls", None))

        response_text = ""
        if not has_tools:
            response_text = str(ai_msg.content or "")
            store_agent_memory("interview", f"User:\n{user_input}\n\nAI:\n{response_text}")

        return {
            "messages": [initial_msg, ai_msg],
            "response": response_text,
            "tool_iterations": 0,
            "selected_agent": "interview",
            "retrieved_memories": memories,
            "retrieved_chunks": []
        }
    else:
        tool_iters += 1
        if tool_iters >= max_tool_iters:
            summary_msg = HumanMessage(content="You have reached the tool execution limit. Provide your interview evaluation and next step concisely.")
            ai_msg = llm.invoke(list(messages) + [summary_msg])
            response_text = str(ai_msg.content or "")
            store_agent_memory("interview", f"User:\n{user_input}\n\nAI:\n{response_text}")
            return {
                "messages": [ai_msg],
                "response": response_text,
                "tool_iterations": tool_iters,
                "selected_agent": "interview"
            }

        ai_msg = bound_llm.invoke(messages)
        has_tools = bool(getattr(ai_msg, "tool_calls", None))

        response_text = ""
        if not has_tools:
            response_text = str(ai_msg.content or "")
            store_agent_memory("interview", f"User:\n{user_input}\n\nAI:\n{response_text}")

        return {
            "messages": [ai_msg],
            "response": response_text,
            "tool_iterations": tool_iters,
            "selected_agent": "interview"
        }


# CAREER NODE
def career_node(state: AgentState):
    user_input = state.get("user_input", "")
    prompt = state.get("user_prompt") or user_input
    messages = state.get("messages", [])
    agent_tools = mcp_client_manager.get_tools_for_agent("career")
    bound_llm = llm.bind_tools(agent_tools) if (agent_tools and hasattr(llm, "bind_tools")) else llm

    tool_iters = state.get("tool_iterations", 0)
    max_tool_iters = state.get("max_tool_iterations", 5)

    if not messages:
        memories = retrieve_agent_memory("career", user_input)
        memory_context = "\n".join(memories) if memories else "No previous memories."

        full_prompt = f"""You are an AI Career Mentor.

Previous Career Memories:
{memory_context}

User Request:
{prompt}

Responsibilities:
- AI/ML career guidance
- internship advice
- roadmap creation
- learning strategies
- project guidance

Use previous memories if relevant.
Give practical personalized advice.
"""
        initial_msg = HumanMessage(content=full_prompt)
        ai_msg = bound_llm.invoke([initial_msg])
        has_tools = bool(getattr(ai_msg, "tool_calls", None))

        response_text = ""
        if not has_tools:
            response_text = str(ai_msg.content or "")
            store_agent_memory("career", f"User:\n{user_input}\n\nAI:\n{response_text}")

        return {
            "messages": [initial_msg, ai_msg],
            "response": response_text,
            "tool_iterations": 0,
            "selected_agent": "career",
            "retrieved_memories": memories,
            "retrieved_chunks": []
        }
    else:
        tool_iters += 1
        if tool_iters >= max_tool_iters:
            summary_msg = HumanMessage(content="You have reached the tool execution limit. Provide your career guidance advice based on all outputs above.")
            ai_msg = llm.invoke(list(messages) + [summary_msg])
            response_text = str(ai_msg.content or "")
            store_agent_memory("career", f"User:\n{user_input}\n\nAI:\n{response_text}")
            return {
                "messages": [ai_msg],
                "response": response_text,
                "tool_iterations": tool_iters,
                "selected_agent": "career"
            }

        ai_msg = bound_llm.invoke(messages)
        has_tools = bool(getattr(ai_msg, "tool_calls", None))

        response_text = ""
        if not has_tools:
            response_text = str(ai_msg.content or "")
            store_agent_memory("career", f"User:\n{user_input}\n\nAI:\n{response_text}")

        return {
            "messages": [ai_msg],
            "response": response_text,
            "tool_iterations": tool_iters,
            "selected_agent": "career"
        }


# CONDITIONAL ROUTING FUNCTIONS
def route_agent(state: AgentState):
    agent = state.get("selected_agent", "career")
    if "resume" in agent:
        return "resume"
    elif "research" in agent:
        return "research"
    elif "interview" in agent:
        return "interview"
    else:
        return "career"


def should_continue_or_tool(state: AgentState):
    """
    Evaluates whether the specialist agent produced tool calls that need execution.
    If tool_calls is present and iterations < max_tool_iterations -> 'tools'.
    Otherwise -> END.
    """
    messages = state.get("messages", [])
    if not messages:
        return END

    last_message = messages[-1]
    has_tool_calls = bool(getattr(last_message, "tool_calls", None))
    tool_iterations = state.get("tool_iterations", 0)
    max_tool_iterations = state.get("max_tool_iterations", 5)

    if has_tool_calls and tool_iterations < max_tool_iterations:
        return "tools"
    return END


def route_back_to_agent(state: AgentState):
    """
    Routes back from ToolNode to the originating specialist agent.
    """
    return route_agent(state)


# BUILD GRAPH
graph = StateGraph(AgentState)

# ADD NODES
graph.add_node("router", router_node)
graph.add_node("resume", resume_node)
graph.add_node("research", research_node)
graph.add_node("interview", interview_node)
graph.add_node("career", career_node)

# ToolNode with all registered MCP tools
all_tools = mcp_client_manager.get_tools()
tool_node = ToolNode(all_tools)
graph.add_node("tools", tool_node)

# ENTRY POINT
graph.set_entry_point("router")

# ROUTER CONDITIONAL EDGE
graph.add_conditional_edges(
    "router",
    route_agent,
    {
        "resume": "resume",
        "research": "research",
        "interview": "interview",
        "career": "career"
    }
)

# SPECIALIST AGENT CONDITIONAL EDGES (Tool loop or END)
for agent_id in ["resume", "research", "interview", "career"]:
    graph.add_conditional_edges(
        agent_id,
        should_continue_or_tool,
        {
            "tools": "tools",
            END: END
        }
    )

# TOOL NODE CONDITIONAL EDGE (Route results back to calling specialist)
graph.add_conditional_edges(
    "tools",
    route_back_to_agent,
    {
        "resume": "resume",
        "research": "research",
        "interview": "interview",
        "career": "career"
    }
)

# COMPILE WORKFLOW
app_workflow = graph.compile()
