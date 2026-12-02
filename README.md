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
│   ├── uploads/              # Designated upload workspace for PDF ingestion
│   ├── memory.py             # Chat history structure
│   ├── profile_memory.py     # Persistent candidate profile management
│   ├── vector_memory.py      # ChromaDB global conversation memory
│   ├── agent_memory.py       # ChromaDB agent-specific memory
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
│   └── app.py                # Chat interface & audio recording client
│
├── tests/                    # Comprehensive Test Suite
│   ├── test_phase1_mcp.py    # 15 Phase 1 MCP & workflow verification tests
│   └── test_phase2_security.py # 21 Phase 2 security & guardrail tests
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
Execute both the Phase 2 security suite and Phase 1 MCP integration tests:
```bash
pytest tests/test_phase2_security.py -v
pytest tests/test_phase1_mcp.py -v
```
*(Verifies all authorization policies, input/output schemas, rate limits, filesystem containment, secret redaction, audit logs, and MCP workflow functionality)*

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
