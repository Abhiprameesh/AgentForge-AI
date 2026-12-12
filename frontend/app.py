import streamlit as st
import requests
import os
import sys
from datetime import datetime
import base64
from typing import Any, Optional
from audio_recorder_streamlit import audio_recorder

_FRONTEND_DIR = os.path.dirname(os.path.abspath(__file__))
_BACKEND_DIR = os.path.abspath(os.path.join(_FRONTEND_DIR, "..", "backend"))
for _p in (_FRONTEND_DIR, _BACKEND_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from hitl_ui import render_hitl_panel
from benchmark_ui import render_benchmark_dashboard
from security.demo_auth import get_demo_personas, is_demo_login_available, issue_local_demo_session


def _reset_user_scoped_ui_state(session_state: Any = None) -> None:
    """Clear client conversation/UI cache when switching or signing out of an account."""
    target = session_state if session_state is not None else st.session_state
    target["messages"] = []
    target["selected_agent"] = "None"
    target["retrieved_chunks"] = []
    target["session_id"] = None
    target["observability"] = {}
    target["evaluation"] = {}
    target["pending_approvals"] = []
    target["submitted_approvals"] = []
    target["last_approval_result"] = {}


def _clear_demo_session_state(session_state: Any = None) -> None:
    """Clear both local demo credentials and cached user-specific UI state."""
    target = session_state if session_state is not None else st.session_state
    target.pop("demo_bearer_token", None)
    target.pop("demo_account_label", None)
    target.pop("demo_user_id_prefix", None)
    _reset_user_scoped_ui_state(target)


def _proxy_bearer_header() -> dict[str, str]:
    """Read a bearer credential supplied by a trusted external auth proxy."""
    try:
        raw = st.context.headers.get("Authorization", "")
    except Exception:
        raw = ""
    scheme, separator, token = str(raw).partition(" ")
    if separator and scheme.lower() == "bearer" and token.strip():
        return {"Authorization": f"Bearer {token.strip()}"}
    return {}


def _verified_bearer_header(
    session_state: Any = None,
    *,
    proxy_headers: Optional[dict[str, str]] = None,
    demo_enabled: Optional[bool] = None,
) -> dict[str, str]:
    """Return proxy Bearer header, or an active server-signed local demo Bearer token."""
    proxy = proxy_headers if proxy_headers is not None else _proxy_bearer_header()
    if proxy:
        return proxy
    target = session_state if session_state is not None else st.session_state
    demo_tok = str(target.get("demo_bearer_token") or "").strip()
    enabled = is_demo_login_available() if demo_enabled is None else bool(demo_enabled)
    if demo_tok and enabled:
        return {"Authorization": f"Bearer {demo_tok}"}
    return {}


def render_demo_auth_panel(
    st_module: Any,
    session_state: Any,
    *,
    proxy_headers: Optional[dict[str, str]] = None,
    demo_enabled: Optional[bool] = None,
    issue_fn: Any = issue_local_demo_session,
) -> None:
    """Render environment-gated local demo login controls in Streamlit sidebar."""
    active_proxy = proxy_headers if proxy_headers is not None else _proxy_bearer_header()
    if active_proxy:
        st_module.caption("🔐 Authenticated via hosting OIDC proxy.")
        return

    enabled = is_demo_login_available() if demo_enabled is None else bool(demo_enabled)
    if not enabled:
        _clear_demo_session_state(session_state)
        st_module.caption(
            "🔒 OIDC Bearer token required. Set `AGENTFORGE_ENV=development` and "
            "`AGENTFORGE_DEV_AUTH_ENABLED=true` for local demo sign-in."
        )
        return

    personas = get_demo_personas()
    persona_keys = list(personas.keys())
    st_module.subheader("🔐 Local Demo Account")
    selected = st_module.selectbox(
        "Demo Identity",
        persona_keys,
        format_func=lambda k: personas.get(k, k),
        key="demo_persona_selector",
    )

    col_login, col_logout = st_module.columns(2)
    with col_login:
        if st_module.button("Sign In", use_container_width=True, key="demo_sign_in_btn"):
            try:
                tok, user, label = issue_fn(selected)
                _reset_user_scoped_ui_state(session_state)
                session_state["demo_bearer_token"] = tok
                session_state["demo_account_label"] = label
                session_state["demo_user_id_prefix"] = user.user_id[:8]
                st_module.rerun()
            except Exception:
                _clear_demo_session_state(session_state)
                st_module.error("Unable to start local demo session. Verify backend development auth settings.")
    with col_logout:
        if st_module.button("Sign Out", use_container_width=True, key="demo_sign_out_btn"):
            _clear_demo_session_state(session_state)
            st_module.rerun()

    active_label = session_state.get("demo_account_label")
    active_prefix = session_state.get("demo_user_id_prefix")
    if session_state.get("demo_bearer_token") and active_label:
        st_module.caption(f"Signed in as **{active_label}** (`{active_prefix}...`)")
    else:
        st_module.caption("Not signed in. Choose **Demo User A** or **Demo User B** to start.")

# PAGE CONFIG
st.set_page_config(
    page_title="AgentForge AI",
    layout="wide",
    initial_sidebar_state="expanded"
)

# CUSTOM CSS
st.markdown("""
<style>

    .stChatInputContainer {
        padding-bottom: 20px;
    }

    .agent-box {
        padding: 10px;
        border-radius: 10px;
        background-color: #1e1e1e;
        margin-bottom: 10px;
    }

</style>
""", unsafe_allow_html=True)

# SESSION STATE
if "messages" not in st.session_state:
    st.session_state.messages = []

if "selected_agent" not in st.session_state:
    st.session_state.selected_agent = "None"

if "retrieved_chunks" not in st.session_state:
    st.session_state.retrieved_chunks = []

if "session_id" not in st.session_state:
    # Set only from the backend response after it establishes ownership.
    st.session_state.session_id = None

if "observability" not in st.session_state:
    st.session_state.observability = {}

if "evaluation" not in st.session_state:
    st.session_state.evaluation = {}

if "pending_approvals" not in st.session_state:
    st.session_state.pending_approvals = []

if "submitted_approvals" not in st.session_state:
    st.session_state.submitted_approvals = []

if "last_approval_result" not in st.session_state:
    st.session_state.last_approval_result = {}

# SIDEBAR
with st.sidebar:

    render_demo_auth_panel(st, st.session_state)
    st.divider()

    st.title("📂 Document Upload")

    doc_type = st.radio(
        "Select Document Type",
        ["Resume", "Research Paper"],
        help="""
        Resume:
        Career guidance + ATS analysis

        Research Paper:
        Research summarization + RAG
        """
    )

    uploaded_file = st.file_uploader(
        f"Upload your {doc_type} (PDF)",
        type=["pdf"]
    )

    if uploaded_file is not None:
        file_size_kb = len(uploaded_file.getvalue()) // 1024
        st.success(f"📎 Attached: **{uploaded_file.name}** ({file_size_kb} KB)")

    st.divider()

    st.subheader("🧠 Agent Observability")

    obs = st.session_state.get("observability") or {}

    st.write("Selected Agent:", st.session_state.selected_agent)
    st.write("Execution Status:", obs.get("execution_status", "N/A"))
    st.write("Request ID:", obs.get("request_id", "N/A"))

    total_ms = obs.get("total_duration_ms")
    if isinstance(total_ms, (int, float)):
        st.write("Total Execution Time:", f"{total_ms:.0f} ms")
    else:
        st.write("Total Execution Time:", "N/A")

    st.write("LLM Call Count:", obs.get("llm_call_count", 0))
    st.write("Tool Call Count:", obs.get("tool_call_count", 0))

    if obs.get("tokens_available") and obs.get("total_tokens") is not None:
        st.write("Total Token Usage:", f"{obs['total_tokens']} tokens")
    else:
        st.write("Total Token Usage:", "Unavailable")

    trace_url = obs.get("trace_url")
    if trace_url:
        st.markdown(f"[🔗 View Langfuse Trace]({trace_url})")

    eval_data = obs.get("evaluation") or st.session_state.get("evaluation") or {}
    st.divider()
    st.subheader("📊 Task Evaluation")
    if eval_data:
        def _fmt_score(val):
            return f"{float(val):.2f}" if isinstance(val, (int, float)) else "N/A"

        st.write("Evaluation Status:", eval_data.get("evaluator_status", "N/A"))
        st.write("Final Completion Status:", eval_data.get("completion_status", "N/A"))
        st.write("Overall Score (Evaluator Estimate):", _fmt_score(eval_data.get("overall_score")))
        st.write("Task Completeness:", _fmt_score(eval_data.get("completeness_score")))
        st.write("Relevance Score:", _fmt_score(eval_data.get("relevance_score")))
        st.write("Groundedness Score:", _fmt_score(eval_data.get("groundedness_score")))
        if eval_data.get("correctness_score") is not None:
            basis_tag = (
                "Verified via evidence/tools"
                if eval_data.get("correctness_verified")
                else "Unverified evaluator estimate"
            )
            st.write("Correctness Assessment:", f"{_fmt_score(eval_data.get('correctness_score'))} ({basis_tag})")
        else:
            st.write("Correctness Assessment:", "Not Independently Established")
        attempts_val = eval_data.get("refinement_attempts")
        if attempts_val is None:
            attempts_val = eval_data.get("refinement_attempt", 0)
        st.write("Refinement Attempts:", attempts_val)
        missing_reqs = eval_data.get("missing_requirements") or []
        if missing_reqs:
            st.write("Missing Requirements:")
            for req in missing_reqs:
                st.caption(f"• {req}")
        else:
            st.write("Missing Requirements:", "None")
    else:
        st.caption("No evaluation run recorded yet.")

    st.write(
        "Retrieved Research Chunks:",
        len(st.session_state.retrieved_chunks)
    )

    if st.session_state.retrieved_chunks:

        with st.expander("View Retrieved Chunks"):

            for idx, chunk in enumerate(
                st.session_state.retrieved_chunks
            ):

                st.markdown(
                    f"""
                    <div class="agent-box">
                    <b>Chunk {idx+1}</b><br>
                    {chunk[:500]}...
                    </div>
                    """,
                    unsafe_allow_html=True
                )

    st.divider()

    render_hitl_panel(
        st,
        st.session_state,
        auth_token=_verified_bearer_header().get("Authorization", "").removeprefix("Bearer ") or None,
    )

    st.divider()

    col1, col2 = st.columns(2)
    with col1:
        if st.button("🗑️ Clear Chat", use_container_width=True):
            st.session_state.messages = []
            st.session_state.selected_agent = "None"
            st.session_state.retrieved_chunks = []
            st.session_state.observability = {}
            st.session_state.evaluation = {}
            st.rerun()

    with col2:
        if st.button("🧹 Reset Memory", use_container_width=True):
            try:
                reset_resp = requests.post(
                    "http://127.0.0.1:8000/reset-memory",
                    headers=_verified_bearer_header(),
                    timeout=10,
                )
                reset_data = reset_resp.json()
                if reset_resp.status_code >= 400:
                    if reset_resp.status_code == 401:
                        _clear_demo_session_state(st.session_state)
                    st.toast(f"⚠️ {reset_data.get('detail', 'Authentication required to reset memory.')}")
                elif reset_data.get("status") == "PENDING_APPROVAL":
                    ap_item = reset_data.get("approval") or {
                        "approval_id": reset_data.get("approval_id"),
                        "thread_id": reset_data.get("thread_id"),
                        "action_name": reset_data.get("action_name", "reset_all_memory"),
                        "action_description": reset_data.get("action_description", "Reset all persistent memory."),
                        "status": "PENDING",
                    }
                    st.session_state.pending_approvals = [ap_item]
                    st.session_state.last_approval_result = {
                        "status": "PENDING_APPROVAL",
                        "message": "Confirm memory reset in the Human-in-the-Loop Approvals panel.",
                    }
                    st.toast("🛡️ Approval required before wiping persistent memory.")
                else:
                    st.session_state.messages = []
                    st.session_state.selected_agent = "None"
                    st.session_state.retrieved_chunks = []
                    st.session_state.observability = {}
                    st.session_state.evaluation = {}
                    st.toast("✅ All vector memories & profiles reset!")
            except Exception:
                st.toast("⚠️ Could not reach backend to reset memory.")
            st.rerun()

# MAIN AREA
st.title("🤖 AgentForge AI")

chat_tab, benchmark_tab = st.tabs(["💬 Chat Assistant", "📈 Benchmarks"])

with benchmark_tab:
    render_benchmark_dashboard(st)

with chat_tab:
    st.markdown("""
Multi-Agent AI Career & Research Assistant

Features:
- Resume Analysis
- Research Paper RAG
- Career Guidance
- AI Interview Preparation
- Long-Term Memory
- Multi-Agent Routing
""")

    # DISPLAY CHAT HISTORY
    for message in st.session_state.messages:

        with st.chat_message(message["role"]):

            st.markdown(message["content"])
            
            if "chunks" in message and message["chunks"]:
                with st.expander("📚 Source Citations"):
                    for idx, chunk in enumerate(message["chunks"]):
                        st.markdown(f"**Source {idx+1}**\n\n{chunk}")
                        
            if "audio_response_b64" in message:
                audio_bytes = base64.b64decode(message["audio_response_b64"])
                # Don't autoplay history
                st.audio(audio_bytes, format="audio/mp3")
                
            if "timestamp" in message:
                st.caption(f"_{message['timestamp']}_")

    # CHAT INPUT
    user_input = st.chat_input(
        "Ask something..."
    )

    # AUDIO INPUT
    st.markdown("Or speak your message:")
    audio_bytes = audio_recorder(text="Record", icon_size="2x")

    # USER MESSAGE
    if user_input or audio_bytes:

        current_time = datetime.now().strftime("%I:%M %p")
        
        audio_data_b64 = None
        if audio_bytes:
            audio_data_b64 = base64.b64encode(audio_bytes).decode("utf-8")
            if not user_input:
                user_input = "🎤 *Voice Message*"

        st.session_state.messages.append(
            {
                "role": "user",
                "content": user_input,
                "timestamp": current_time
            }
        )

        with st.chat_message("user"):

            st.markdown(user_input)
            st.caption(f"_{current_time}_")

        payload = {
            "message": user_input,
            "doc_type": doc_type,
            "audio_data": audio_data_b64,
        }
        if st.session_state.session_id:
            payload["session_id"] = st.session_state.session_id

        upload_error = None
        if uploaded_file is not None:
            raw_bytes = uploaded_file.getbuffer()
            max_bytes = 10 * 1024 * 1024
            if len(raw_bytes) > max_bytes:
                upload_error = "Uploaded PDF exceeds the 10 MB security limit."
            else:
                try:
                    upload_response = requests.post(
                        "http://127.0.0.1:8000/documents",
                        files={"file": (uploaded_file.name, bytes(raw_bytes), "application/pdf")},
                        headers=_verified_bearer_header(),
                        timeout=30,
                    )
                    if upload_response.status_code == 401:
                        _clear_demo_session_state(st.session_state)
                        upload_error = "Authentication required or session expired. Please sign in first."
                    elif upload_response.status_code >= 400:
                        upload_error = "Backend rejected the uploaded document."
                    else:
                        payload["document_id"] = upload_response.json()["document_id"]
                except Exception:
                    upload_error = "Could not securely upload the document to the backend."

        # BACKEND REQUEST
        spinner_msg = "🧠 Research Agent analyzing paper..." if doc_type == "Research Paper" else "📄 Resume Agent reviewing ATS score..."
        with st.spinner(spinner_msg):

            audio_response_b64 = None
            
            try:
                if upload_error:
                    raise RuntimeError(upload_error)

                response = requests.post(
                    "http://127.0.0.1:8000/chat",
                    json=payload,
                    headers=_verified_bearer_header(),
                )

                data = response.json()
                if response.status_code >= 400:
                    if response.status_code == 401:
                        _clear_demo_session_state(st.session_state)
                    detail_msg = data.get("detail") or f"Request rejected (HTTP {response.status_code})."
                    raise RuntimeError(str(detail_msg))
                if data.get("session_id"):
                    st.session_state.session_id = data["session_id"]

                agent_response = data.get(
                    "response",
                    "No response from agent."
                )
                
                audio_response_b64 = data.get("audio_response", None)

                # OBSERVABILITY
                st.session_state.selected_agent = data.get(
                    "selected_agent",
                    "Unknown"
                )

                st.session_state.retrieved_chunks = data.get(
                    "retrieved_chunks",
                    []
                )

                st.session_state.observability = data.get(
                    "observability",
                    {}
                )

                st.session_state.evaluation = data.get(
                    "evaluation",
                    {}
                ) or {}

                if data.get("status") == "PENDING_APPROVAL" and data.get("approval"):
                    existing_ap = [
                        a for a in (st.session_state.get("pending_approvals") or [])
                        if a.get("approval_id") != data["approval"].get("approval_id")
                    ]
                    existing_ap.insert(0, data["approval"])
                    st.session_state.pending_approvals = existing_ap
                    st.session_state.last_approval_result = {
                        "status": "PENDING_APPROVAL",
                        "message": data.get("response", "Pending human approval."),
                    }

                # Update voice message placeholder with real transcribed text
                transcribed_text = data.get("transcribed_text")
                if transcribed_text and st.session_state.messages:
                    for msg in reversed(st.session_state.messages):
                        if msg["role"] == "user" and "🎤" in msg["content"]:
                            msg["content"] = f"🎤 {transcribed_text}"
                            break

            except Exception as e:

                agent_response = f"""
                Error connecting to backend:
                {str(e)}
                """

        # SAVE ASSISTANT MESSAGE
        assistant_time = datetime.now().strftime("%I:%M %p")
        assistant_msg = {
            "role": "assistant",
            "content": agent_response,
            "timestamp": assistant_time
        }
        
        if audio_response_b64:
            assistant_msg["audio_response_b64"] = audio_response_b64
        
        if st.session_state.retrieved_chunks:
            assistant_msg["chunks"] = st.session_state.retrieved_chunks
            
        st.session_state.messages.append(assistant_msg)

        # DISPLAY RESPONSE
        with st.chat_message("assistant"):

            st.markdown(agent_response)
            
            if audio_response_b64:
                audio_bytes = base64.b64decode(audio_response_b64)
                st.audio(audio_bytes, format="audio/mp3", autoplay=True)
            elif "data" in locals() and isinstance(data, dict) and data.get("audio_status") == "failed":
                st.caption("🔇 Voice synthesis temporarily unavailable; text response preserved.")
            
            if st.session_state.retrieved_chunks:
                with st.expander("📚 Source Citations"):
                    for idx, chunk in enumerate(st.session_state.retrieved_chunks):
                        st.markdown(f"**Source {idx+1}**\n\n{chunk}")
                        
            st.caption(f"_{assistant_time}_")
