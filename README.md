# AgentForge-AI

Welcome to **AgentForge-AI**, an intelligent application designed to help users analyze resumes, search for career opportunities, and explore AI research contexts using state-of-the-art Generative AI technologies.

This project is divided into a **FastAPI backend** and a **Streamlit frontend**, utilizing **LangChain**, **LangGraph**, and **ChromaDB** to orchestrate an Agentic AI workflow with vector-based memory capabilities.

<div align="center">

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-005571?style=for-the-badge&logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Groq](https://img.shields.io/badge/Groq-F55036?style=for-the-badge&logo=groq&logoColor=white)
![Google Gemini](https://img.shields.io/badge/Google_Gemini-8E75C2?style=for-the-badge&logo=googlegemini&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-1C3D5A?style=for-the-badge&logo=network&logoColor=white)
![ChromaDB](https://img.shields.io/badge/ChromaDB-0080FF?style=for-the-badge&logo=google-cloud&logoColor=white)

**A Premium, Voice-Enabled Multi-Agent Interview Preparation Suite and Technical Research Copilot for AI & Machine Learning Candidates.**

<br/>

![AgentForge AI Screen](assets/screenshot.png)

</div>

---

## 🎯 Why This Project Matters

Most AI interview platforms rely on static question banks or simple chatbot wrappers. **AgentForge-AI** introduces a fully modular, multi-agent orchestration architecture capable of semantic memory retrieval, real-time vocal interaction, research-aware RAG pipelines, and personalized mock interview orchestration. 

It is designed specifically for **AI/ML candidates** who need to mock-interview on complex technical concepts and state-of-the-art research papers, bridging the gap between raw resume details and practical engineering depth.

---

## ✨ Key Features

*   **Multi-Agent Graph Orchestration:** Specialized agents coordinate dynamically using LangGraph.
*   **Model Context Protocol (MCP) Integration:** Standardized, decoupled tool server using FastMCP and dynamic tool discovery, converting MCP tools into LangChain structured tools.
*   **Autonomous Tool Execution Loop:** LangGraph `ToolNode` and conditional routing allowing LLMs to autonomously request, execute, and synthesize multi-turn tool results with configurable recursion limits.
*   **Dual LLM Provider Support:** Native support for both **Groq** (`openai/gpt-oss-120b`, `llama-3.3-70b-versatile`) with native tool-calling and **Google Gemini** (`gemini-3-flash-preview`, `gemini-3.5-flash`).
*   **Vocal Mock Technical Interviews:** Immersive voice-to-voice interview loops using speech-to-text (**OpenAI Whisper**) and resilient text-to-speech (**Edge-TTS**).
*   **Vector-Based Research Paper RAG:** Deep semantic retrieval over complex research PDFs to ask technical questions and critique methodologies.
*   **Automated Resume ATS Analysis:** Immediate parsing and keyword critique mapping candidate backgrounds directly to target AI job roles.
*   **Stateful Memory Systems:** Multi-layer memory utilizing persistent vector memories (**ChromaDB**), agent-specific isolated memories, and persistent user profiles.

---

## 🛠️ Tech Stack & Technologies Used

AgentForge-AI leverages a modern, async-first AI engineering stack:

### 🖥️ Frontend Client
*   **Streamlit:** Web interface with low-friction, responsive interactive components.
*   **Audio-Recorder-Streamlit:** Browser-based voice recording widget.
*   **Edge-TTS (v7.3.1+):** Real-time spoken dialogue generation via Microsoft neural text-to-speech.

### ⚙️ Backend Web API
*   **FastAPI:** Asynchronous, high-performance web routing framework with lifespan lifecycle hooks.
*   **Uvicorn:** ASGI server for executing the FastAPI application.

### 🔌 Model Context Protocol (MCP) & Autonomous Tools
*   **FastMCP / Python MCP SDK:** Decoupled, standards-compliant tool server exposing validated tools with typed Pydantic schemas.
*   **MCPClientManager:** Dynamic tool discovery client supporting direct in-process, stdio subprocess, and SSE transports.
*   **Policy-Enforced Tool Node:** Custom LangGraph `secure_tool_node` routing all tool invocations through the centralized Security PolicyEngine.

### 🛡️ Security & Guardrail Layer (`backend/security/`)
*   **PolicyEngine (`policy_engine.py`):** Default-deny runtime authorization enforcing agent-to-tool permissions right before execution.
*   **Pydantic v2 Validators (`validators.py`):** Strict input/output schemas (`extra="forbid"`), timezone validation, URL/SSRF checks, output sanitization, and `FilesystemGuard`.
*   **Rate Limiter (`rate_limiter.py`):** Thread-safe, sliding-window per-tool, per-agent, per-session, and loop-detection limits.
*   **Audit Logger (`audit_logger.py`):** Structured JSON security event logging with automatic secret/API-key redaction.

### 📈 Observability & Tracing Layer (`backend/observability/`)
*   **Langfuse SDK v5 (`langfuse_client.py`):** OpenTelemetry-native singleton client supporting Langfuse Cloud and self-hosted deployments with fail-open degradation.
*   **Request & Graph Tracing (`tracing.py`):** One root trace per `/chat` request correlating LangGraph `CallbackHandler` spans, router/specialist latencies, MCP tools, RAG retrieval, token usage, cost provenance, and sanitized errors.
*   **Privacy Masking:** Metadata-only tracing by default (`LANGFUSE_CAPTURE_CONTENT=false`), blocking resume text, PDFs, audio bytes, and API secrets from telemetry exports.

### 🔄 Resilience, Logging & Shared Resources (Phase 4)
*   **Centralized Resilience (`backend/resilience/`):** Tenacity exponential-backoff retries with jitter, strict operation timeouts (`asyncio.wait_for` + deadline budgets), and per-service circuit breakers (`groq`, `gemini`, `tavily`, `mcp_remote`, `edge_tts`).
*   **Automatic LLM Fallback:** `ResilientChatModel` seamlessly fails over from Groq to Gemini on outages, rate limits, timeouts, or open circuits without nested SDK retry multiplication (`max_retries=0`).
*   **Structured JSON Logging (`logging_config.py`) & Shared Embeddings (`embedding_service.py`):** Correlated JSON logs with automatic secret redaction, a single shared `all-MiniLM-L6-v2` instance, and thread-safe atomic persistence locks.

### 🎯 Task Completion Evaluation Layer (Phase 5)
*   **Evaluation Engine (`backend/evaluation/`):** Decomposes requests into mandatory vs. optional requirements (`task_analyzer.py`), enforces programmatic verification (`run_deterministic_checks`), and runs a tool-free structured `LLMJudgeOutput` evaluator.
*   **Agent-Specific Rubrics (`rubrics.py`):** Tailored dimension weights across Career, Research, Resume, and Interview specialists without substituting `0.0` for missing or unestablished scores.
*   **Bounded LangGraph Refinement:** Evaluates every specialist response after `specialist_agent` and triggers at most **one** bounded refinement pass (`EVALUATION_MAX_REFINEMENTS=1`) before graceful completion or controlled termination.

### 🛑 Human-in-the-Loop & Checkpointing Layer (Phase 6)
*   **Persistent WAL SQLite Checkpointing (`checkpointing.py`):** Official `langgraph-checkpoint-sqlite` `SqliteSaver` preserving graph execution state (`interrupt()` / `Command(resume=...)`) durably across backend restarts.
*   **Approval Security Boundary (`backend/approval/`):** Transactional SQLite approval state machine (`PENDING`, `APPROVED`, `REJECTED`, `EXPIRED`, `EXECUTING`, `EXECUTED`, `EXECUTION_FAILED`) with SHA-256 canonical argument-hash anti-tampering, thread binding, atomic CAS race safety, and replay protection.
*   **Interactive Streamlit Approval UI (`frontend/hitl_ui.py`):** Displays pending actions, risk levels, reasons, timestamps, and Approve/Reject controls with duplicate-click protection.

### 🧠 Agentic Orchestration & AI
*   **LangGraph:** Stateful agent orchestration framework for multi-agent loops and conditional routing.
*   **Groq API (Recommended):** Ultra-low latency inference using models such as `openai/gpt-oss-120b` or `llama-3.3-70b-versatile` (14,400 free requests/day).
*   **Google Gemini:** Multi-model support with `gemini-3-flash-preview` and `gemini-3.5-flash` via LangChain Google GenAI.
*   **Sentence-Transformers (`all-MiniLM-L6-v2`):** Dense vector embeddings with offline fallback mechanisms.
*   **OpenAI Whisper:** Speech-to-text transcription engine.
*   **Tavily Search API:** Live search results for candidate career matchmaking.

### 💾 Data & Memory Layer
*   **ChromaDB:** Local vector database for indexing and querying semantic memories and PDF text chunks.
*   **PyPDF:** Resume and research document parsing and raw text extraction.

---

## 📊 Engineering & Performance Highlights

*   **Multi-Provider LLM Flexibility:** Built-in adapter layer that seamlessly switches between **Groq** and **Google Gemini** depending on which API key is configured in `.env`. Includes response normalization to guarantee consistent string output across all graph nodes.
*   **Non-Blocking Async Backend:** Synced CPU-heavy Whisper transcriptions and PDF vector encodings are offloaded to an asynchronous worker thread pool using `asyncio.to_thread`. FastAPI’s main event loop remains unblocked.
*   **Resilient Audio Pipeline:** Upgraded to `edge-tts>=7.3.1` to maintain compatibility with Microsoft's latest WebSocket authentication handshake, with safe try-except boundaries ensuring text responses succeed even if voice synthesis encounters temporary network hiccups.
*   **Robust Vector Memory Management:** Fixed directory fragmentation by anchoring ChromaDB persistence paths to absolute backend locations, and implemented dynamic collection getters (`get_collection()`) to prevent stale memory handles.
*   **Offline Fallback for Embeddings:** Pre-cached SentenceTransformer models with local-only fallback prevent cold-start crashes during Hugging Face Hub connectivity delays or rate limits.
*   **Deterministic Cryptographic Memory IDs:** Swapped Python's non-deterministic built-in `hash()` for stable MD5 hashing (`hashlib.md5`). This prevents memory duplication and database bloat in ChromaDB across server reboots.
*   **Optimized Graph Latency:** Removed redundant planning steps to run a clean conditional-routing architecture.
*   **Smart Profile Ingestion:** Ingested resumes are analyzed dynamically via LLM extraction to populate the candidate's actual skills and career focus, replacing old hardcoded defaults.

---

## 🧩 Core AI Engineering Concepts Demonstrated

*   **Multi-Agent Orchestration & Delegation:** Graph state routing based on intent classification.
*   **Retrieval-Augmented Generation (RAG):** Context injection using local SentenceTransformer embeddings and persistent ChromaDB indexing.
*   **Multi-Layer Memory Systems:** Coexistence of global chat-level vector stores, agent-specific localized contexts, and serialized JSON profiles.
*   **Speech-to-Text & Text-to-Speech Pipelines:** Processing raw voice messages to text and synthesizing human-like audio streams.
*   **Concurrent Thread Offloading:** Designing high-throughput web app backends by isolating computational AI bottlenecks from async networking.

---

## 🧠 System Architecture

The application coordinates frontend inputs, audio processing, routing nodes, and vector memories in a unified pipeline:

```mermaid
graph TD
    subgraph Frontend [Streamlit UI Client]
        A[User Input: Text or Audio] -->|POST /chat| B(FastAPI Backend)
        D[Edge-TTS Voice Player] <---|JSON Response| B
        C[Agent Observability Panel] <---|Selected Agent & Retrieved Chunks| B
    end

    subgraph AudioProcessing [Audio Processor]
        B -->|If Audio| Whisper[OpenAI Whisper Transcriber]
        Whisper -->|Transcribed Text| RouterNode
    end

    subgraph Orchestration [LangGraph Agent Orchestration]
        RouterNode[Router Node: LLM Router] -->|State: selected_agent| RouteDecision{Conditional Routing}
        
        RouteDecision -->|resume| ResumeNode[Resume & Career Mentor Agent]
        RouteDecision -->|research| ResearchNode[Research Paper RAG Agent]
        RouteDecision -->|interview| InterviewNode[Mock Technical Interviewer]
        RouteDecision -->|career| CareerNode[General AI/ML Career Mentor]

        ResumeNode --> ToolCheck{Tool Calls?}
        ResearchNode --> ToolCheck
        InterviewNode --> ToolCheck
        CareerNode --> ToolCheck

        ToolCheck -->|Yes & iters < max| ToolNode[LangGraph ToolNode: FastMCP Tools]
        ToolNode -->|Tool Results ToolMessage| RouteBack{Route Back to Active Agent}
        RouteBack --> ResumeNode
        RouteBack --> ResearchNode
        RouteBack --> InterviewNode
        RouteBack --> CareerNode

        ToolCheck -->|No or iters >= max| EndNode[END: Final Synthesized Response]
    end

    subgraph MCPServer [Model Context Protocol]
        ToolNode <-->|JSON-RPC / Direct Execution| MCPServerInst[FastMCP Server: 6 Standard Tools]
        MCPServerInst --> T1[web_search]
        MCPServerInst --> T2[get_current_time]
        MCPServerInst --> T3[motivational_quote]
        MCPServerInst --> T4[resume_tip]
        MCPServerInst --> T5[generate_ml_interview_question]
        MCPServerInst --> T6[query_research_papers]
    end

    subgraph MemoryLayer [State & Vector Memory Layer]
        ResumeNode -->|Uses| Profile[user_profile.json persistent profile]
        ResearchNode -->|Query| ResearchDB[(ChromaDB: ML Research Papers)]
        InterviewNode -->|Recall| AgentMemory[(ChromaDB: Agent Specific Context)]
        CareerNode -->|Recall| ChatMemory[(ChromaDB: Global Chat Context)]
    end
```

---

## 📂 Project Structure

```text
AgentForge-AI/
│
├── backend/                  # FastAPI Backend Server & MCP Server
│   ├── .env                  # API keys and local configuration
│   ├── .env.example          # Template for environment variables
│   ├── main.py               # FastAPI server entry point & lifespan lifecycle
│   ├── mcp_server.py         # Official FastMCP Server exposing 6 tools
│   ├── mcp_client.py         # Dynamic MCP Client Manager & policy-wrapped tools
│   ├── workflow.py           # LangGraph autonomous tool loop & secure_tool_node
│   ├── agent.py              # Multi-provider LLM client with native tool calling
│   ├── tools.py              # Security-guarded resume PDF extraction tools
│   ├── research_agent.py     # SentenceTransformer + guarded PDF RAG pipeline
│   ├── security/             # Centralized Security & Guardrails Layer (Phase 2)
│   │   ├── __init__.py       # Security package exports
│   │   ├── policy_engine.py  # Default-deny authorization & execution control
│   │   ├── validators.py     # Pydantic I/O schemas, URL & filesystem guards
│   │   ├── rate_limiter.py   # Configurable sliding-window & loop rate limiter
│   │   └── audit_logger.py   # Structured security audit logging & secret redaction
│   ├── observability/        # Langfuse Tracing & Observability Layer (Phase 3)
│   │   ├── __init__.py       # Observability package exports
│   │   ├── langfuse_client.py# Singleton Langfuse v5 client & privacy masking
│   │   └── tracing.py        # Request trace context, token/cost & latency metrics
│   ├── resilience/           # Fault Tolerance & Resilience Layer (Phase 4)
│   │   ├── __init__.py       # Resilience package exports
│   │   ├── exceptions.py     # Transient vs non-retryable failure taxonomy
│   │   ├── retry.py          # Tenacity backoff policies (no security/input retries)
│   │   ├── timeout.py        # Centralized async/sync timeout & deadline utilities
│   │   └── circuit_breaker.py# Thread-safe CLOSED/OPEN/HALF_OPEN breakers
│   ├── evaluation/           # Task Completion Evaluation Layer (Phase 5)
│   │   ├── __init__.py       # Evaluation package exports
│   │   ├── schemas.py        # Bounded Pydantic evaluation schemas & enums
│   │   ├── task_analyzer.py  # Mandatory vs optional requirement decomposition
│   │   ├── rubrics.py        # Agent-specific weighted evaluation rubrics
│   │   ├── metrics.py        # History recorder & dataset benchmark runner
│   │   └── evaluator.py      # Deterministic checks + tool-free LLM-as-a-judge
│   ├── approval/             # HITL Approval Policy & Transactional Store (Phase 6)
│   │   ├── __init__.py       # Approval package exports
│   │   ├── schemas.py        # Strict Pydantic approval schemas & SHA-256 hashing
│   │   ├── exceptions.py     # Typed approval, auth, expiry & tampering exceptions
│   │   ├── approval_policy.py# Policy rules & local-dev vs production auth boundary
│   │   ├── approval_store.py # Transactional WAL SQLite approval persistence
│   │   ├── approval_audit.py # Structured HITL audit events & Langfuse bridge
│   │   └── approval_manager.py# Integrity checks & single-use action executor
│   ├── checkpointing.py      # Persistent WAL SQLite LangGraph SqliteSaver lifecycle
│   ├── logging_config.py     # Structured JSON logger with secret redaction
│   ├── embedding_service.py  # Thread-safe singleton SentenceTransformer loader
│   ├── uploads/              # Designated upload workspace for PDF ingestion
│   ├── memory.py             # Chat history structure
│   ├── profile_memory.py     # Thread-safe atomic candidate profile management
│   ├── vector_memory.py      # Concurrency-safe ChromaDB global memory
│   ├── agent_memory.py       # Shared-embedding ChromaDB agent memory
│   │
│   ├── agents/               # Specialized Graph Agent Personas
│   │   ├── router_agent.py   # State classifier LLM
│   │   ├── resume_agent.py   # Resume critiquing & ATS analysis
│   │   ├── research_agent_node.py # Context-aware RAG synthesizer
│   │   ├── career_agent.py   # AI/ML mentorship advisor
│   │   └── interview_agent.py# Concise speech-enabled interviewer
│   │
│   ├── chroma_db/            # Local vector database for chat memory
│   ├── research_db/          # Local vector database for paper RAG
│   └── agent_memory_db/      # Local vector database for agent memories
│
├── frontend/                 # Streamlit Frontend Client
│   ├── app.py                # Chat interface, observability & audio client
│   └── hitl_ui.py            # Sanitized HITL pending approval UI & controls
│
├── tests/                    # Comprehensive Test Suite
│   ├── evaluation_dataset/         # Reproducible JSON evaluation benchmark cases
│   │   ├── career_tasks.json
│   │   ├── research_tasks.json
│   │   ├── resume_tasks.json
│   │   └── interview_tasks.json
│   ├── test_phase1_mcp.py          # 15 Phase 1 MCP & workflow verification tests
│   ├── test_phase2_security.py     # 21 Phase 2 security & guardrail tests
│   ├── test_phase3_observability.py# 20 Phase 3 Langfuse tracing & privacy tests
│   ├── test_phase4_resilience.py   # 20 Phase 4 resilience & fault-tolerance tests
│   ├── test_phase5_evaluation.py   # 17 Phase 5 evaluation, refinement & benchmark tests
│   └── test_phase6_hitl.py         # Phase 6 HITL, checkpointing & security tests
│
├── requirements.txt          # Python dependencies
└── README.md                 # Project documentation
```

---

## 🚀 Setup Instructions

### 1. Prerequisites
Ensure you have **Python 3.10+** installed on your system. You will need API keys for:
* **LLM Provider (Choose one or both):**
  * **Groq API (`GROQ_API_KEY`)** — *Recommended for speed and 14,400 free requests/day*: [Get a free Groq key](https://console.groq.com/keys)
  * **Google Gemini (`GOOGLE_API_KEY`)**: [Get a Gemini key](https://aistudio.google.com/)
* **Tavily Search (`TAVILY_API_KEY`)**: [Get a Tavily key](https://tavily.com/)

### 2. Installation
```bash
# Clone the repository
git clone https://github.com/Abhiprameesh/AgentForge-AI.git
cd AgentForge-AI

# Create and activate a virtual environment
python -m venv .venv
# On Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# On Windows (CMD):
.venv\Scripts\activate.bat
# On Mac/Linux:
source .venv/bin/activate

# Install required dependencies
pip install -r requirements.txt
```

### 3. Environment Variables
Create a `.env` file in the `backend/` directory (or copy `backend/.env.example`):
```env
# Primary LLM: Groq (Recommended - 14,400 free requests/day)
GROQ_API_KEY=your_groq_api_key

# Alternative LLM: Google Gemini (Active if GROQ_API_KEY is omitted)
# GOOGLE_API_KEY=your_gemini_api_key

# Web Search Provider
TAVILY_API_KEY=your_tavily_api_key
```

### 4. Running the Application

Open two separate terminals and activate the virtual environment in both.

**Terminal 1: Start the FastAPI Backend**
```bash
cd backend
uvicorn main:app --reload
```
*(Wait until you see `Application startup complete.` on `http://127.0.0.1:8000`)*

**Terminal 2: Start the Streamlit Frontend**
```bash
cd frontend
streamlit run app.py
```
*(Automatically opens at `http://localhost:8501`)*

**Terminal 3 (Optional): Run the MCP Server Standalone**
```bash
python backend/mcp_server.py
```
*(Runs the FastMCP tool server over stdio for external MCP clients or inspector)*

### 5. Running Verification Tests
Execute all six verification test suites (unit/integration suites mock external paid APIs such as Groq, Gemini, Tavily, Whisper, Edge-TTS, and Langfuse HTTP ingestion, while Phase 6 tests real WAL SQLite persistence, concurrency, and restart resumption via temporary SQLite databases):
```bash
pytest tests/test_phase6_hitl.py -v
pytest tests/test_phase5_evaluation.py -v
pytest tests/test_phase4_resilience.py -v
pytest tests/test_phase3_observability.py -v
pytest tests/test_phase2_security.py -v
pytest tests/test_phase1_mcp.py -v
```
*(Verifies HITL approvals, durable SQLite checkpointing, task evaluation, bounded refinement, resilience, Langfuse tracing, security guardrails, and MCP workflow functionality)*

---

## 🛡️ Security Architecture & Guardrails (Phase 2)

Every MCP tool invocation and document ingestion path passes through the centralized **`backend/security/`** enforcement layer (`PolicyEngine`), ensuring security decisions are enforced in code rather than relying solely on LLM prompts or tool discovery filtering.

### 1. Execution Flow
1. **Authorization (`PolicyEngine.authorize`):** Default-deny check verifying `(agent_name, tool_name)` against the explicit permission matrix right before execution. Unknown agents and unknown tools are rejected even if manually injected into `AgentState`.
2. **Input Validation (`validate_tool_input`):** Strict Pydantic v2 schemas (`ConfigDict(extra="forbid")`) reject unexpected keys, malformed types (including booleans for integers), invalid IANA timezones, oversized queries (`>500` chars), and unsafe URL schemes (`file://`, `ftp://`, `javascript:`, private/loopback IPs).
3. **Rate Limiting (`RateLimiter.check_and_consume`):** Enforces per-tool, per-agent, per-session, and identical-call loop caps before invoking the tool implementation.
4. **Output Sanitization (`sanitize_and_validate_output`):** Validates returned payloads against tool output schemas, filters unsafe URLs, enforces maximum serialized character caps (`MAX_TOOL_OUTPUT_CHARS`, default `8000`), marks external/RAG results with `untrusted_content: true`, and redacts API keys/tokens (`GROQ_API_KEY`, `TAVILY_API_KEY`, `GOOGLE_API_KEY`, etc.).
5. **Security Audit Logging (`SecurityAuditLogger`):** Emits structured JSON audit records (`timestamp`, `request_id`, `session_id`, `agent_name`, `tool_name`, `authorization_result`, `execution_status`, `failure_category`, `duration_ms`) with sensitive data and resume text redacted.

### 2. Agent-Tool Permission Matrix

| Tool Name | Career Agent | Research Agent | Interview Agent | Resume Agent | Unknown Agent |
|---|:---:|:---:|:---:|:---:|:---:|
| `web_search` | Allowed | Allowed | Denied | Allowed | Denied |
| `get_current_time` | Allowed | Allowed | Allowed | Denied | Denied |
| `motivational_quote` | Allowed | Denied | Allowed | Denied | Denied |
| `resume_tip` | Allowed | Denied | Denied | Allowed | Denied |
| `generate_ml_interview_question` | Allowed | Denied | Allowed | Denied | Denied |
| `query_research_papers` | Denied | Allowed | Denied | Denied | Denied |
| *Unknown / Arbitrary Tools* | Denied | Denied | Denied | Denied | Denied |

### 3. Rate-Limiting Configuration
All rate limits are configurable via environment variables in `backend/.env`:

| Environment Variable | Default | Description |
|---|---|---|
| `RATE_LIMIT_WINDOW_SECONDS` | `60` | Sliding window duration in seconds |
| `RATE_LIMIT_TOOL_WEB_SEARCH` | `5` | Max `web_search` calls per session/window |
| `RATE_LIMIT_TOOL_QUERY_RESEARCH_PAPERS` | `10` | Max `query_research_papers` calls per session/window |
| `RATE_LIMIT_TOOL_GET_CURRENT_TIME` | `15` | Max `get_current_time` calls per session/window |
| `RATE_LIMIT_TOOL_MOTIVATIONAL_QUOTE` | `10` | Max `motivational_quote` calls per session/window |
| `RATE_LIMIT_TOOL_RESUME_TIP` | `10` | Max `resume_tip` calls per session/window |
| `RATE_LIMIT_TOOL_GENERATE_ML_INTERVIEW_QUESTION` | `10` | Max `generate_ml_interview_question` calls per session/window |
| `RATE_LIMIT_AGENT_MAX` | `20` | Max total tool calls per agent per session/window |
| `RATE_LIMIT_SESSION_MAX` | `25` | Max total tool calls per session/window |
| `RATE_LIMIT_MAX_IDENTICAL_CALLS` | `3` | Loop protection: max identical `(tool, args)` calls per window |

### 4. Filesystem Security
*   **Designated Workspace:** Uploaded PDFs are confined strictly to `backend/uploads/` (overridable via `AGENTFORGE_UPLOAD_DIR`).
*   **Containment & Validation:** Enforces canonical path resolution (`os.path.realpath`), explicit `..` traversal rejection, symlink containment checks, `.pdf`-only extension rules, `%PDF-` magic-byte header verification, and a `10 MB` default upload cap (`MAX_UPLOAD_SIZE_MB`).
*   **No MCP Filesystem Exposure:** `analyze_resume` and PDF helpers are never exposed as MCP tools.

### 5. Known Security Limitations
*   **In-Memory Rate Limiting:** Rate-limit buckets are maintained in process memory (`threading.Lock` + `deque`). Counters reset on server restart and are not shared across multiple Uvicorn worker processes or distributed instances.
*   **Prompt-Injection Boundaries:** Web search results and retrieved research paper chunks are sanitized, truncated, and tagged as untrusted reference data (`untrusted_content: true`), but text framing alone does not guarantee complete immunity against sophisticated prompt-injection payloads.
*   **Single-Node Session Identity:** Session identifiers are client-supplied (`session_id`) until full authentication is introduced in a later hardening phase.

---

## 📈 Observability & Langfuse Tracing (Phase 3)

AgentForge-AI integrates **Langfuse (`>=3.0.0`, verified on v5.2.0)** via its OpenTelemetry-native Python SDK and LangChain `CallbackHandler`, providing end-to-end visibility per `/chat` request while remaining strictly fail-open if credentials are absent or Langfuse is unreachable.

### 1. Setup & Environment Configuration
Add the optional Langfuse configuration to `backend/.env`:
```env
# Langfuse Cloud (default) or Self-Hosted URL
LANGFUSE_PUBLIC_KEY=pk-lf-...
LANGFUSE_SECRET_KEY=sk-lf-...
LANGFUSE_BASE_URL=https://cloud.langfuse.com   # Or http://localhost:3000 for self-hosted
LANGFUSE_ENABLED=true                          # Set false to disable all tracing cleanly
LANGFUSE_CAPTURE_CONTENT=false                 # Default metadata-only privacy mode
LANGFUSE_ENVIRONMENT=development               # Target environment tag
LANGFUSE_RELEASE=3.0.0                         # Application release version
```

*   **Langfuse Cloud:** Keep `LANGFUSE_BASE_URL=https://cloud.langfuse.com` (or `https://us.cloud.langfuse.com`) and set your project keys.
*   **Self-Hosted Langfuse:** Point `LANGFUSE_BASE_URL` to your local/private Langfuse deployment (e.g., `http://localhost:3000`).
*   **Optional Cost Rates:** To compute estimated USD cost for models without built-in pricing entries, set `MODEL_INPUT_COST_PER_1M` and `MODEL_OUTPUT_COST_PER_1M`. Without reliable rates or provider-reported cost, `cost_source` is honestly reported as `"unavailable"`.

### 2. Trace Hierarchy
Each incoming `/chat` request generates **one root trace** (`agentforge_chat_request`) carrying `request_id`, `session_id` (tagged as an unauthenticated client session), `environment`, and `app_version`:

```text
agentforge_chat_request  [root span | request_id, session_id, total_duration_ms]
├── whisper_transcription      (span | optional audio input duration_ms)
├── document_ingest            (span | doc_type, filesystem validation status)
└── LangGraph                  (LangChain CallbackHandler root graph chain)
    ├── router_node            (chain | selected_agent, router_duration_ms)
    ├── specialist_agent:<id>  (agent | completion_status, llm_call_count, specialist_duration_ms)
    │   ├── ChatGroq           (generation | model_name, prompt/completion/total tokens, cost)
    │   └── research_rag_retrieval (retriever | chunk_count, rag_duration_ms)
    └── secure_tool_node       (chain)
        └── mcp_tool:<name>    (tool | requesting_agent, status, duration_ms, failure_category)
├── edge_tts_synthesis         (span | optional voice output duration_ms)
```

### 3. Captured Metrics & Token Accounting
*   **Latencies (ms):** `total_duration_ms`, `router_duration_ms`, `specialist_duration_ms`, `llm_durations_ms`, `tool_duration_ms`, `rag_duration_ms`, `transcription_duration_ms`, `tts_duration_ms`.
*   **Token & Cost Provenance:** Extracts `usage_metadata` / `response_metadata.token_usage` from `ChatGroq` and `ChatGoogleGenerativeAI`. If missing, `tokens_available` is `false` and counts remain `null` (never zero-padded). Costs distinguish `"provider_reported"`, `"estimated"`, and `"unavailable"`.
*   **Error Categories:** Captures `llm_api_error`, `mcp_connection_error`, `unauthorized_tool_for_agent`, `input_validation_error`, `rate_limit_*`, `filesystem_security_violation`, `rag_retrieval_error`, `graph_execution_error`, and `tts_synthesis_error`.
*   **Streamlit UI Observability:** Displays `Selected Agent`, `Execution Status`, `Request ID`, `Total Execution Time`, `LLM Call Count`, `Tool Call Count`, `Total Token Usage`, and a clickable Langfuse trace URL when active.

### 4. Privacy Configuration
*   **Metadata-Only Default (`LANGFUSE_CAPTURE_CONTENT=false`):** Prompt/completion bodies, search snippets, and RAG chunks are replaced with length placeholders while preserving operational metrics, agent/tool names, token counts, and durations.
*   **Unconditional Redaction:** `resume_text`, `raw_pdf`, `audio_data`, `user_profile`, chain-of-thought fields (`reasoning_content`, `thinking`), and secret patterns (`gsk_*`, `tvly-*`, `sk-lf-*`, `AIza*`, `Bearer ...`) are always redacted before leaving the application.

### 5. Representative Execution Trace Summary
```json
{
  "request_id": "a94f1c20b38d",
  "session_id": "4e81d902ab10",
  "selected_agent": "research",
  "execution_status": "success",
  "total_duration_ms": 1482.35,
  "router_duration_ms": 210.4,
  "specialist_duration_ms": 1120.15,
  "rag_duration_ms": 48.2,
  "tool_duration_ms": 342.1,
  "llm_durations_ms": [210.4, 524.8, 540.6],
  "llm_call_count": 3,
  "tool_call_count": 1,
  "rag_chunk_count": 3,
  "model_name": "openai/gpt-oss-120b",
  "tokens_available": true,
  "prompt_tokens": 1140,
  "completion_tokens": 285,
  "total_tokens": 1425,
  "estimated_cost_usd": null,
  "cost_source": "unavailable",
  "error_categories": [],
  "tracing_enabled": true,
  "trace_id": "7f3c90e18a2b4c1d9e0f1a2b3c4d5e6f",
  "trace_url": "https://cloud.langfuse.com/trace/7f3c90e18a2b4c1d9e0f1a2b3c4d5e6f"
}
```

### 6. Troubleshooting Observability
*   **No Traces Appearing in Langfuse:** Verify `LANGFUSE_ENABLED=true`, confirm both `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY` match your target project, and check `LANGFUSE_BASE_URL` for self-hosted instances.
*   **Token Usage Shows `Unavailable`:** Some fallback adapters or providers may omit `usage_metadata`. Check that `ChatGroq` (`langchain_groq`) is active rather than the requests fallback adapter.
*   **App Works Without Langfuse:** By design, missing keys or network timeouts fall back to no-op tracing so chat, RAG, MCP tools, and voice synthesis continue unaffected.

---

## 🔄 Resilience & Fault Tolerance (Phase 4)

AgentForge-AI isolates transient external failures from core application availability through centralized retry, timeout, circuit-breaker, fallback, logging, and concurrency modules (`backend/resilience/`, `backend/logging_config.py`, `backend/embedding_service.py`).

### 1. Retry Policies & Non-Retryable Boundaries (`retry.py`, `exceptions.py`)
*   **Tenacity Backoff:** Exponential backoff with jitter controlled by `RETRY_MAX_ATTEMPTS` (`3`), `RETRY_BASE_DELAY_SECONDS` (`0.5`), `RETRY_MAX_DELAY_SECONDS` (`8.0`), and `RETRY_JITTER_SECONDS` (`0.25`).
*   **No Nested Retries:** Both `ChatGroq` and `ChatGoogleGenerativeAI` are explicitly initialized with `max_retries=0` so retries happen solely inside `ResilientChatModel` rather than multiplying SDK retry loops.
*   **Strict Exclusion Rules:** Security authorization denials, Pydantic validation errors, rate-limit denials, filesystem guard violations, `OperationTimeoutError`, and `CircuitBreakerOpenError` fail fast and are **never retried**. Only transient HTTP/429/5xx, network timeout, or ChromaDB lock/IO errors are retried.

### 2. Centralized Timeout Configuration (`timeout.py`)
Every boundary enforces explicit deadlines without leaking orphan tasks:

| Environment Variable | Default (s) | Scope |
|---|---|---|
| `LLM_TIMEOUT_SECONDS` | `30.0` | Primary Groq / Gemini LLM calls |
| `MCP_TOOL_TIMEOUT_SECONDS` | `15.0` | `call_tool_secure` / `acall_tool_secure` wrapper |
| `WEB_SEARCH_TIMEOUT_SECONDS` | `15.0` | Tavily web search execution |
| `RAG_TIMEOUT_SECONDS` | `10.0` | ChromaDB semantic retrieval |
| `PDF_PROCESSING_TIMEOUT_SECONDS` | `20.0` | PDF extraction and vector indexing |
| `AUDIO_TRANSCRIPTION_TIMEOUT_SECONDS` | `30.0` | Whisper speech-to-text |
| `TTS_TIMEOUT_SECONDS` | `20.0` | Edge-TTS voice synthesis |
| `GRAPH_TIMEOUT_SECONDS` | `90.0` | Overall LangGraph execution deadline |

### 3. Circuit Breakers (`circuit_breaker.py`)
*   **Independent Service Breakers:** Dedicated breakers for `groq`, `gemini`, `tavily`, `mcp_remote`, and `edge_tts` with `CLOSED`, `OPEN`, and `HALF_OPEN` states.
*   **Configuration:** `CB_FAILURE_THRESHOLD` (`3`), `CB_RECOVERY_TIMEOUT_SECONDS` (`30.0`), and `CB_HALF_OPEN_MAX_CALLS` (`1`).
*   **Fail-Fast & Recovery:** Consecutive transient failures trip a breaker to `OPEN`; subsequent calls fail fast without hitting the degraded upstream until the recovery window elapses and a `HALF_OPEN` probe succeeds.

### 4. Controlled Fallback Behavior
*   **LLM Provider Failover (`agent.py`):** If Groq hits rate limits, timeouts, transient API failures, or an open circuit breaker, `ResilientChatModel` invokes Gemini cleanly (once, without ping-pong loops). If both providers fail or timeout, `main.py` returns HTTP `503` without sensitive traces.
*   **RAG Degradation (`research_agent.py`, `workflow.py`):** Distinguishes `"ok"`, `"empty"` (no relevant indexed chunks), and `"unavailable"` (`RAGRetrievalError` due to DB failure or timeout) so prompts explicitly inform the agent when the vector store is degraded.
*   **Audio Graceful Degradation (`main.py`, `frontend/app.py`):** Edge-TTS timeouts or service failures return `audio_status="failed"` while preserving the text answer, and Streamlit displays a clear fallback caption.

### 5. Structured JSON Logging & Resource Concurrency
*   **Structured Logging (`logging_config.py`):** Emits single-line JSON records (`timestamp`, `level`, `logger`, `event`, `request_id`, `session_id`, `component`, `operation`, `duration_ms`, `status`, `error_category`, `message`) with automatic redaction of API keys (`gsk_*`, `tvly-*`, `sk-lf-*`, `AIza*`, `Bearer ...`). Controlled by `LOG_LEVEL` and `LOG_FORMAT`.
*   **Shared Embeddings (`embedding_service.py`):** `SharedEmbeddingService` initializes `all-MiniLM-L6-v2` once under a thread lock (`PRELOAD_EMBEDDINGS=true` on startup) instead of loading duplicate model instances in `research_agent.py` and `agent_memory.py`.
*   **Safe Persistence Locks:** `profile_memory.py` uses `_PROFILE_LOCK` plus atomic `tempfile.mkstemp` + `os.replace`, while `vector_memory.py`, `agent_memory.py`, and `research_agent.py` serialize ChromaDB access through `_DB_LOCK`.

### 6. Known Resilience Limitations
*   **Process-Local Circuit Breakers:** Circuit breaker state lives in Python process memory and is not shared across multiple Uvicorn worker processes.
*   **Sync Worker Cancellation:** Python worker threads launched via `asyncio.to_thread` stop awaiting at deadline cleanly, though blocking native C-library calls inside a thread cannot be forcibly terminated mid-syscall.

---

## 🎯 Task Completion Evaluation (Phase 5)

AgentForge-AI evaluates whether a specialist response actually accomplished the user's goal using verifiable execution state (`backend/evaluation/`), optional tool-free LLM-as-a-judge scoring, and at most one bounded refinement pass.

### 1. Evaluation Architecture
1. **Requirement Extraction (`task_analyzer.py`):** Preserves the exact `original_request`, extracts explicit subtasks cleanly, distinguishes `mandatory` vs. `optional` requirements, handles single questions without inventing constraints, and treats ambiguous prompts fairly (`INCONCLUSIVE`).
2. **Deterministic Verification (`evaluator.py`):** Verifies response non-emptiness, requested JSON schema validity, multi-part requirement fulfillment, real `tool_execution_history` outcomes (checking for failed or missing expected tools), inline research citations (`arXiv`, URLs, `Author et al.`) against retrieved RAG chunks / `web_search` outputs, honest disclosure on RAG outages, ATS/upload checks for resumes, and interview question flow.
3. **Independent LLM-as-a-Judge (`evaluator.py`):** Invokes the configured LLM **strictly without agent tools** using a dedicated rubric prompt and bounded timeout (`EVALUATION_TIMEOUT_SECONDS=20`), parsing strict `LLMJudgeOutput` Pydantic schemas with zero exposed chain-of-thought. On judge timeout or malformed output, the evaluator falls back cleanly to deterministic checks (`evaluator_status="evaluator_error"`).

### 2. Evaluation Dimensions & Null Honesty
*   **Dimensions (0.0–1.0):** `completeness_score`, `relevance_score`, `correctness_score`, `groundedness_score`, `tool_execution_score`, and rubric-weighted `overall_score`.
*   **Statuses:** `COMPLETED`, `PARTIALLY_COMPLETED`, `FAILED`, `INCONCLUSIVE`.
*   **Missing Measurements Are Never Zero:** When a dimension does not apply or cannot be established independently (e.g., `groundedness_score` on general advice or `tool_execution_score` when no tools were needed), it stays `null`.
*   **Estimate vs. Verified Correctness:** `score_label` and `correctness_verified` explicitly separate `"evaluator_estimate"` from `"verified_evidence_backed"`.

### 3. Agent-Specific Rubrics (`rubrics.py`)
| Agent | Key Evaluated Criteria |
|---|---|
| `career` | Coverage & actionability (0.35), query alignment (0.30), advice consistency (0.20), tool integration (0.15 when used) |
| `interview` | Technical correctness (0.30), feedback & single-question flow (0.30), role alignment (0.25), interview tool integration (0.15 when used) |
| `research` | RAG & search grounding (0.35), analytical & citation completeness (0.25), methodological accuracy (0.20), alignment (0.15), tool check (0.05) |
| `resume` | Resume content consistency (0.30), ATS & section coverage (0.30), target role alignment (0.25), advice validity (0.15) |

### 4. LangGraph Evaluation Loop & Bounded Refinement (`workflow.py`)
```text
specialist_agent ──▶ evaluation_node ──▶ evaluation_router
      ▲                                       ├── COMPLETED ────────────────▶ END
      └──── NEEDS REFINEMENT (max 1) ─────────┼── FAILED / INCONCLUSIVE ────▶ controlled_termination ──▶ END
```
*   **Bounded Retries:** `EVALUATION_MAX_REFINEMENTS` defaults to `1` to prevent infinite reflection loops.
*   **Original Request & Tool Preservation:** `user_input` and `user_prompt` remain untouched across refinement, and already succeeded tool outputs are reused without redundant re-execution.
*   **Memory Protection:** Unsuccessful drafts and final `FAILED` outputs are never written to `agent_memory` or `chat_memory`.

### 5. Configuration & Dataset Benchmarking
Configure Phase 5 in `backend/.env`:
```env
EVALUATION_ENABLED=true
EVALUATION_LLM_JUDGE_ENABLED=true
EVALUATION_MAX_REFINEMENTS=1
EVALUATION_TIMEOUT_SECONDS=20
EVALUATION_TEMPERATURE=0.0
```
Benchmark cases live in `tests/evaluation_dataset/` (`career_tasks.json`, `research_tasks.json`, `resume_tasks.json`, `interview_tasks.json`) and aggregate metrics (`total_cases`, completion counts, non-null averages, refinement success rate, latency) via `run_benchmark`.

### 6. Representative Evaluation Result
```json
{
  "task_id": "eval_9c41a2b013ef",
  "request_id": "a94f1c20b38d",
  "selected_agent": "research",
  "task_type": "research_synthesis",
  "completion_status": "COMPLETED",
  "completeness_score": 0.93,
  "relevance_score": 0.9,
  "correctness_score": 0.88,
  "groundedness_score": 0.9,
  "tool_execution_score": 1.0,
  "overall_score": 0.905,
  "score_label": "verified_evidence_backed",
  "correctness_verified": true,
  "missing_requirements": [],
  "refinement_required": false,
  "evaluator_status": "completed",
  "refinement_attempt": 0
}
```

### 7. Known Evaluation Limitations
*   **Judge Reliance Without External Ground Truth:** Open-ended advice quality reflects deterministic checks plus an LLM judge estimate, not independent factual truth.
*   **Process-Local History:** `EvaluationMetricsRecorder` stores runtime metrics in process memory and resets on server restart.
*   **Unit Test Mocking:** Automated CI/unit verification mocks external LLM providers rather than benchmarking live production API latency or accuracy.

---

## 🛑 Human-in-the-Loop Approval & Persistent Checkpointing (Phase 6)

AgentForge-AI enforces human approval as a deterministic security and persistence boundary using **LangGraph `interrupt()` / `Command(resume=...)`**, **`langgraph-checkpoint-sqlite` (`SqliteSaver` with WAL mode)**, and the **`backend/approval/`** transactional policy engine.

### 1. HITL Workflow & Interrupt Diagram
```text
/chat or /reset-memory (server-generated thread_id)
        │
        ▼
  entry_router ──(normal query)──▶ router ──▶ specialist_agent
        │                                          │
        │ (consequential intent                    ├─(read-only tool)──▶ secure_tool_node ──▶ specialist_agent
        │  or profile overwrite)                   │
        │                                          └─(gated write tool)─┐
        ▼                                                               ▼
  approval_gate_node ◀──────────────────────────────────────────────────┘
        │
        ├─▶ ApprovalStore.create_or_get_pending_approval (immutable snapshot + SHA-256 hash)
        ├─▶ langgraph.types.interrupt(payload) ──▶ [Saved to SQLite checkpoints.db (WAL)]
        │                                           └── API returns status="PENDING_APPROVAL"
        │
   [User clicks Approve or Reject in Streamlit UI -> POST /approvals/{id}/approve|reject]
        │
        ├─▶ REJECTED / EXPIRED / TAMPERED ──▶ approval_rejected ──▶ END (Zero execution)
        │
        └─▶ APPROVED (Command(resume=...) resumes exact thread_id after restart or pause)
                └──▶ consequential_action_node (atomic lock + SHA-256 verify + single execution)
                        ├── standalone reset ──────────────────────▶ END
                        └── embedded chat action / gated tool ─────▶ router / specialist ──▶ evaluation ──▶ END
```

### 2. Approval Lifecycle
`ACTION_REQUESTED` → `POLICY_CHECK` → `APPROVAL_PENDING` → `USER_DECISION` → `APPROVED` / `REJECTED` / `EXPIRED` → `EXECUTING` → `EXECUTED` / `EXECUTION_FAILED`

### 3. Approval-Required vs. Read-Only Operations
| Operation / Tool | Risk Level | Approval Required | Notes |
|---|---|:---:|---|
| `reset_all_memory` | `CRITICAL` | Yes | Protects `/reset-memory` and chat reset requests before clearing ChromaDB collections, profile, and uploads |
| `modify_user_profile` | `MEDIUM` | Yes | Protects overwriting an existing saved `user_profile.json` during resume updates |
| `overwrite_user_document` / `delete_user_document` | `HIGH` | Yes | Protects workspace document deletion/overwrite in `backend/uploads/` |
| `apply_resume_changes` | `HIGH` | Yes | Reusable gated rule for future persistent resume edit exports |
| Future MCP write tools | Configurable | Yes | Registered via `approval_policy_engine.register_rule(...)` + enforced in `approval_gate_node` |
| `web_search`, `query_research_papers`, `get_current_time`, `motivational_quote`, `resume_tip`, `generate_ml_interview_question`, `analyze_resume` | `LOW` | No | Existing read-only MCP & PDF text extraction tools execute without interruption |

### 4. Security Controls & Persistent Checkpointing
*   **Durable Checkpoints (`checkpointing.py`):** Configured via `LANGGRAPH_CHECKPOINT_DB_PATH` (default `backend/data/checkpoints.db`) using SQLite WAL mode (`PRAGMA journal_mode=WAL`). Resumes paused workflows seamlessly even after backend restart.
*   **Immutable Snapshot & Hash Verification (`schemas.py`, `approval_manager.py`):** Action name and exact arguments are frozen at approval creation with SHA-256 (`compute_argument_hash`), re-verified immediately before execution. Any DB/runtime argument tampering or thread mismatch raises `ApprovalTamperingError` (`403`) and logs `approval_tampering_detected`.
*   **Atomic Concurrency & Replay Guard (`approval_store.py`):** SQLite `BEGIN IMMEDIATE` + compare-and-swap transitions (`PENDING -> APPROVED -> EXECUTING -> EXECUTED`) guarantee strictly single execution under concurrent approval clicks and reject replays/duplicates (`409`).
*   **Local Development vs. Production Auth (`approval_policy.py`):** Never treats client `session_id` or client-supplied `requester_id` as identity proof.
    *   **Local Development (`HITL_LOCAL_DEV_MODE=true`, `HITL_REQUIRE_AUTHENTICATION=false`):** Explicitly runs in unauthenticated local-dev operator mode (`requester_id=null`). Not hardened against multi-user unauthorized callers.
    *   **Production Mode (`HITL_LOCAL_DEV_MODE=false` or `HITL_REQUIRE_AUTHENTICATION=true`):** Requires `HITL_AUTH_TOKEN` (Bearer) or an external `ApprovalPolicyEngine.set_identity_provider(...)`; otherwise sensitive approval decision endpoints fail closed (`503`).

### 5. FastAPI Endpoints & Streamlit Workflow
*   `GET /approvals/pending` — Expires overdue pending requests and returns sanitized `PendingApprovalSummary` objects (without raw sensitive arguments).
*   `GET /approvals/{approval_id}` — Inspect a sanitized approval record (`404` if missing).
*   `POST /approvals/{approval_id}/approve` — Validates auth, status, TTL, thread ID, and SHA-256 hash, marks `APPROVED`, and resumes the exact checkpointed LangGraph thread via `Command(resume=...)`.
*   `POST /approvals/{approval_id}/reject` — Validates auth and state, marks `REJECTED`, and terminates the paused thread cleanly without running the action.
*   **Streamlit UI (`frontend/hitl_ui.py` & `frontend/app.py`):** Renders the **Human-in-the-Loop Approvals** panel in the sidebar with risk level, description, reason, timestamps, sanitized details, and duplicate-click-protected **Approve** / **Reject** buttons.

### 6. Phase 6 Environment Variables
```env
HITL_ENABLED=true
HITL_APPROVAL_TTL_SECONDS=300
HITL_REQUIRE_AUTHENTICATION=false
HITL_LOCAL_DEV_MODE=true
# HITL_AUTH_TOKEN=replace-with-strong-bearer-secret-in-production
# LANGGRAPH_CHECKPOINT_DB_PATH=backend/data/checkpoints.db
# HITL_APPROVAL_DB_PATH=backend/data/approvals.db
HITL_AUDIT_LOG_ENABLED=true
```

### 7. Known Limitations
*   **Local-Dev Unauthenticated Default:** Out-of-the-box local mode runs without user login/OAuth; production deployments MUST enable `HITL_LOCAL_DEV_MODE=false` with `HITL_AUTH_TOKEN` or a real OAuth/JWT identity provider.
*   **Single-Node SQLite Checkpointing:** SQLite WAL handles multi-thread concurrency cleanly on a single node; distributed multi-host deployments would require migrating `CheckpointManager` and `SQLiteApprovalStore` to PostgreSQL.

---

## 📊 Real-World Benchmarking & Performance Evaluation (Milestone 1)

AgentForge-AI includes an isolated benchmarking harness under **`benchmarks/`** (separate from `backend/evaluation/`) to measure real-world specialist performance, reliability, latency, token usage, cost provenance, and ablation impact without leaking private data or altering production state.

### 1. Benchmark Architecture & Dataset (`benchmarks/`)
*   **50 Public/Synthetic Tasks (`benchmarks/datasets/`):**
    *   `career_tasks.json` (15 tasks)
    *   `research_tasks.json` (15 tasks)
    *   `resume_tasks.json` (10 tasks)
    *   `interview_tasks.json` (10 tasks)
    *   All datasets are SHA-256 checksummed (`compute_dataset_checksum`) and contain zero real user resumes or credentials.
*   **Three-Layer Metric Separation (`benchmarks/metrics.py`):**
    1.  **Verified Objective Results:** Deterministic requirement completion, routing accuracy, tool selection & execution rates, avg/P50/P95 latency, LLM/tool call counts, and token/cost totals (`Unavailable` when provider metadata or verified pricing is absent).
    2.  **Automated Evaluation Estimates:** Independent tool-free `BenchmarkJudgeOutput` scores (`benchmarks/evaluators.py`) + Phase 5 runtime scores, clearly marked as non-ground-truth estimates.
    3.  **Human-Reviewed Metrics:** Optional `HumanReviewRecord` coverage & scores kept separate from automated scores.
*   **Controlled Ablation Modes (`benchmarks/runner.py`):** `full`, `no_rag`, `no_eval_refinement`, `no_memory`.
*   **Immutable Artifacts (`benchmarks/results/<run_id>/`):** `results.jsonl`, `summary.json`, `summary.csv`, `cases.csv`, 13-section `report.md`, Pillow PNG charts under `charts/`, and append-only `benchmarks/results/history.jsonl`.
*   **Dedicated Dashboard (`frontend/benchmark_ui.py`):** Rendered in the **📈 Benchmarks** tab of `frontend/app.py` to inspect dataset coverage, discovered model specs (never exposing API keys), run history, and generated reports/charts.

### 2. Strict Zero-Cost Local Ollama Benchmarks
Live benchmark runs use only installed local Ollama models. They run sequentially (`concurrency=1`), do not call Groq, Gemini, OpenAI, or Tavily, and stop with an error if Ollama is unavailable; there is no cloud fallback. If a local judge cannot run, judge metrics remain unavailable and deterministic evaluation is retained. The 50-case dataset and its existing evaluation methodology are unchanged.

Check the local models before running:
```powershell
ollama list
```

Installed models and approximate memory requirements at last inspection:

| Ollama model | Download size | Estimated RAM for inference |
|---|---:|---:|
| `gemma3:4b` | 3.3 GB | ~5.3 GB |
| `mistral:latest` | 4.4 GB | ~6.7 GB |
| `llama3:latest` | 4.7 GB | ~7.1 GB |

The estimates are approximate. During the smoke run, Ollama reported Gemma using 2.9 GB on CPU at a 4,096-token context. System RAM and GPU inventory were unavailable, so compare these requirements with the host before selecting a model.

Start with a small local smoke run:
```powershell
.venv\Scripts\python -m benchmarks.runner --model ollama_gemma3_4b --smoke --limit 3 --concurrency 1
```

The 10-case pilot is prepared in [`benchmarks/configs/local_ollama_pilot.json`](benchmarks/configs/local_ollama_pilot.json) and remains unexecuted pending review. Do not start the 50-case run until the pilot has been reviewed.

#### Recorded local smoke result (2026-12-04)

The 3-case Gemma smoke run completed all workflows with no execution errors. Average latency was 119.3 seconds per case; Ollama reported 9,594 tokens total and external API cost was $0. Deterministic completion was 0.0, routing accuracy was 0.6667, and deterministic requirement coverage was 0.5. The local Ollama judge ran for all three cases and returned a mean quality estimate of 1.0; judge scores are estimates, not verified ground truth. The detailed artifacts are in [`benchmarks/results/run_20261204_065057_ollama_gemma3_4b_full_e2c147/`](benchmarks/results/run_20261204_065057_ollama_gemma3_4b_full_e2c147/).

The regression suite passed with external search disabled: `114 passed`. Use the workspace virtual environment (`.venv\Scripts\python.exe`) on Windows. See [benchmarks/README.md](benchmarks/README.md) for the runner options and dataset methodology.

---

## 💡 Usage Guide

1.  **Define Your Profile:** In the sidebar, select **Resume** and upload a PDF. AgentForge-AI automatically parses your technical experiences, saves your profile, and routes you to the Resume Agent for detailed feedback.
2.  **Research Ingestion:** Select **Research Paper** and upload a deep learning paper. Ask questions like *"Explain how equation 3 in the paper works"* to retrieve semantic context from the ChromaDB vector database.
3.  **Mock Interview Preparation:** Ask the AI *"Let's start a mock interview for a Machine Learning Engineer role"*. Speak your answers aloud via the recording button in the Streamlit UI, and listen to the interviewer's real-time spoken evaluation and follow-up questions.

---

## 🔮 Future Improvements

*   **Streaming Voice Conversations:** Introduce low-latency WebSockets for true real-time, hands-free spoken mock interviews.
*   **Recursive Overlapping Chunking:** Upgrade the RAG pipeline to use recursive sentence-boundary splits with overlap to capture richer semantic segments.
*   **Quantitative Interview Scoring:** Add a post-interview evaluation report card displaying skills scores (ATS matches, coding style, theoretical accuracy) using LLM-as-a-judge.
*   **Multi-Document Synthesis:** Support the simultaneous upload and semantic comparison of multiple AI/ML research papers.
*   **Production Deployment:** Deploy the backend to AWS/GCP and host the frontend on Streamlit Cloud with secure OAuth authentication.

---

## 📜 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
