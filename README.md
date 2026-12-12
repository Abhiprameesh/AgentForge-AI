# AgentForge AI

<div align="center">

![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-005571?style=for-the-badge&logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-1C3D5A?style=for-the-badge&logo=network&logoColor=white)
![MCP](https://img.shields.io/badge/MCP-FastMCP-2B5B84?style=for-the-badge)
![ChromaDB](https://img.shields.io/badge/ChromaDB-0080FF?style=for-the-badge)
![Langfuse](https://img.shields.io/badge/Langfuse-Telemetry-111827?style=for-the-badge)

**A Security-Hardened, Multi-User, Voice-Enabled Multi-Agent AI Platform for Technical Career Coaching, Research Paper RAG, Resume Critique, and Mock Interviews.**

[Architecture](docs/ARCHITECTURE.md) • [Security & Isolation](docs/SECURITY.md) • [Deployment & Demo Guide](docs/DEPLOYMENT.md) • [Benchmarking](benchmarks/README.md)

<br/>

![AgentForge AI Interface](assets/screenshot.png)

</div>

---

## 🎯 Overview & Problem Statement

Most AI career and interview assistants are thin stateless wrappers around a single LLM prompt. In realistic deployments, that design breaks down across several dimensions:
- **Unconstrained tool calling** risks unauthorized filesystem access, SSRF, prompt injection, and infinite retry/tool loops.
- **Shared memory or unauthenticated sessions** leak one user's resumes, research papers, or approvals into another user's context.
- **Consequential operations** (such as wiping memory or overwriting saved profile data) execute without human confirmation or crash-safe checkpoint recovery.
- **Unmeasured quality** leaves hallucinations, missed requirements, latency spikes, and provider outages invisible.

**AgentForge AI** addresses these gaps with a modular **FastAPI + LangGraph + Streamlit** architecture featuring **FastMCP** autonomous tool execution, **provider-neutral OIDC authentication**, **persistent cross-user data isolation**, **runtime policy guardrails**, **Langfuse OpenTelemetry tracing**, **Tenacity/circuit-breaker resilience**, **bounded task evaluation**, **human-in-the-loop (HITL) WAL SQLite checkpointing**, and an **isolated benchmarking harness**.

---

## ✨ Core Features

| Capability | Implementation Summary |
|---|---|
| **Multi-Agent LangGraph Orchestration** | Router (`router_agent`) delegates to four specialists (`career`, `research`, `resume`, `interview`) across a conditional graph with bounded tool loops (`max_tool_iterations=5`) and bounded refinement. |
| **MCP Autonomous Tool Calling** | Decoupled `FastMCP` server (`AgentForge-Tools`) exposes 6 curated tools (`web_search`, `get_current_time`, `motivational_quote`, `resume_tip`, `generate_ml_interview_question`, `query_research_papers`) through `MCPClientManager`. |
| **User-Scoped Vector Memory & PDF RAG** | SentenceTransformer (`all-MiniLM-L6-v2`) singleton powers `chat_memory`, `agent_memory`, and `research_papers` ChromaDB collections with mandatory `owner_id` filtering (`$or` `visibility="shared"` for shared research corpus) plus atomic per-user JSON profiles (`UserProfileStore`). |
| **Provider-Neutral OIDC & Identity Isolation** | Bearer JWT verification (JWKS discovery + issuer/audience pinning) maps external `(issuer, subject)` claims to immutable backend UUIDs via `SQLiteIdentityRegistry`; development-only signed demo tokens support local multi-user demos (`Demo User A` / `Demo User B`). |
| **Runtime Guardrails & Security Boundary** | Default-deny `PolicyEngine` tool authorization matrix, strict `extra="forbid"` Pydantic v2 schemas, `FilesystemGuard`, sliding-window/loop `RateLimiter`, automatic secret redaction, and fail-closed HTTP `401`/`403`/`404` ownership checks. |
| **Resilient Multi-Provider Inference & Voice** | `ResilientChatModel` coordinates Groq primary inference (`openai/gpt-oss-120b` default) and Gemini fallback (`gemini-3-flash-preview` default) with `max_retries=0`, Tenacity backoff, operation timeouts, per-service circuit breakers, Whisper STT, and Edge-TTS fallback. |
| **Task Completion Evaluation (Phase 5)** | Decomposes requests into mandatory/optional requirements, runs deterministic checks alongside a tool-free structured `LLMJudgeOutput`, avoids zero-filling unestablished scores (`null` honesty), and permits at most one refinement pass (`EVALUATION_MAX_REFINEMENTS=1`). |
| **HITL Approvals & Persistent Checkpoints (Phase 6)** | Pauses consequential actions (`reset_all_memory`, `modify_user_profile`, document/resume edits) with LangGraph `interrupt()` backed by WAL SQLite (`checkpoints.db`, `approvals.db`), SHA-256 argument integrity hashes, atomic CAS transitions, and `Command(resume=...)`. |
| **Langfuse Observability (Phase 3)** | Fail-open OpenTelemetry root trace per `/chat` and HITL request with metadata-only privacy default (`LANGFUSE_CAPTURE_CONTENT=false`), latency breakdown, token accounting, and cost provenance. |
| **Reproducible Local Benchmarking** | Separate `benchmarks/` harness with 50 synthetic public cases, strict zero-cost local Ollama inference rules, deterministic UUIDv5 benchmark identities (`get_benchmark_user_id`), ablation modes, report/chart generation, and a dedicated Streamlit tab. |

---

## 🧠 High-Level System Architecture

Full diagrams covering LangGraph routing, authentication & identity propagation, multi-user storage isolation, and HITL checkpoint recovery are in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

```mermaid
flowchart LR
    UI["Streamlit Client\nfrontend/app.py & hitl_ui.py"] -->|"HTTPS / HTTP + Bearer Token"| API["FastAPI Backend\nbackend/main.py"]
    API -->|"Verify JWT or Dev Token\nResolve Internal UUID"| Auth["Auth & Ownership Layer\nauthentication.py / identity.py / ownership.py"]
    Auth -->|"Verified AuthenticatedUser\n& Server Session/Thread"| Graph["LangGraph CheckpointedWorkflow\nbackend/workflow.py"]
    Graph -->|"Entry / Write Gate"| HITL["Approval Gate & WAL SQLite\napproval/ & checkpointing.py"]
    Graph -->|"Specialist Tool Calls"| Sec["PolicyEngine & RateLimiter\nbackend/security/"]
    Sec -->|"Authorized Call"| MCP["MCP Client & FastMCP Server\nmcp_client.py / mcp_server.py"]
    API -->|"Private Docs & Profiles"| Store["UserDocumentStore & UserProfileStore\nuploads/ & user_profiles/"]
    Graph -->|"Owner-Filtered Embeddings"| Chroma["ChromaDB Collections\nchat / agent / research"]
    Graph -->|"Tenacity + Breakers"| LLM["ResilientChatModel\nGroq -> Gemini Fallback"]
    API -.->|"Fail-Open OTel Traces"| LF["Langfuse Observability\nbackend/observability/"]
```

---

## 📂 Project Structure

```text
AgentForge-AI/
├── backend/
│   ├── main.py                      # FastAPI entry point, lifespan hooks, authenticated REST routes
│   ├── workflow.py                  # LangGraph StateGraph, HITL gates, tool loop, Phase 5 refinement & SqliteSaver wrapper
│   ├── agent.py                     # ResilientChatModel (Groq primary, Gemini fallback, LocalOllamaChatModel)
│   ├── mcp_server.py                # FastMCP server exposing 6 validated utility tools
│   ├── mcp_client.py                # Dynamic MCP client manager (direct/stdio/SSE) + policy wrapper
│   ├── tools.py                     # User-scoped PDF resume extraction tool (never exposed over MCP)
│   ├── research_agent.py            # Guarded PDF RAG ingestion & owner/shared ChromaDB retrieval
│   ├── embedding_service.py         # Thread-safe shared SentenceTransformer ("all-MiniLM-L6-v2") singleton
│   ├── checkpointing.py             # WAL SQLite LangGraph SqliteSaver + thread ownership checks
│   ├── document_store.py            # Per-user UUID-named PDF upload store (10 MB cap, %PDF- check)
│   ├── profile_memory.py            # Atomic per-user JSON profile store (backend/user_profiles/)
│   ├── chroma_store.py              # Environment-overridable PersistentClient registry
│   ├── vector_memory.py             # Owner-filtered chat memory (ChromaDB)
│   ├── agent_memory.py              # Owner-filtered specialist agent memory (ChromaDB)
│   ├── logging_config.py            # Structured JSON logger with automatic secret redaction
│   ├── .env.example                 # Template for provider, observability, resilience, HITL, and OIDC env vars
│   ├── agents/                      # router_agent, career_agent, research_agent_node, resume_agent, interview_agent
│   ├── security/                    # OIDC auth, SQLiteIdentityRegistry, ownership registry, PolicyEngine, RateLimiter, validators, demo_auth
│   ├── observability/               # Fail-open Langfuse v5 SDK client, request tracing, privacy redaction
│   ├── resilience/                  # Exceptions, Tenacity retry policies, deadlines/timeouts, circuit breakers
│   ├── evaluation/                  # Task analyzer, deterministic checks, rubrics, tool-free LLM judge, metrics
│   └── approval/                    # HITL schemas, SHA-256 tamper checks, policy rules, WAL SQLite ApprovalStore, manager
├── frontend/
│   ├── app.py                       # Streamlit chat UI, Demo Auth sidebar, Observability & Evaluation panels
│   ├── hitl_ui.py                   # Pending approval viewer & duplicate-click-safe Approve/Reject handlers
│   └── benchmark_ui.py              # Benchmark datasets, model inventory, history & chart dashboard tab
├── benchmarks/
│   ├── datasets/                    # 50 synthetic public cases (15 career, 15 research, 10 resume, 10 interview)
│   ├── configs/                     # Prepared pilot config (local_ollama_pilot.json)
│   ├── results/                     # Immutable historical smoke runs & history.jsonl
│   ├── runner.py                    # Reproducible benchmark & ablation runner with UUIDv5 benchmark identity
│   ├── model_config.py              # Local Ollama discovery, RAM estimates, prompt versioning, cost provenance
│   ├── evaluators.py                # Deterministic checks + Phase 5 + evidence-validated local judge
│   ├── metrics.py                   # Objective metrics vs. judge estimates vs. human reviews
│   ├── report_generator.py          # 13-section Markdown report & Pillow chart generator
│   └── README.md                    # Detailed benchmark methodology and interpretation notes
├── docs/
│   ├── ARCHITECTURE.md              # Component, LangGraph, RAG, HITL & benchmark architecture + Mermaid diagrams
│   ├── SECURITY.md                  # Auth, RBAC, multi-user storage isolation, guardrails & legacy data policy
│   └── DEPLOYMENT.md                # Windows/local setup, demo user walkthrough, testing & production limitations
├── tests/
│   ├── conftest.py                  # Global test-isolation guards preventing writes to production profile/DB/upload paths
│   ├── test_authentication.py       # OIDC JWT/JWKS, dev session tokens, fail-closed auth tests
│   ├── test_identity_propagation.py # Session/thread ownership & LangGraph identity context tests
│   ├── test_storage_isolation.py    # Cross-user profile, ChromaDB, document, checkpoint, approval & HTTP isolation
│   ├── test_demo_auth.py            # Local Demo User A/B auth, Streamlit reset & HTTP restart persistence tests
│   ├── test_milestone1_benchmarks.py / test_benchmark_reliability.py  # Benchmark harness unit & reliability tests
│   └── test_phase1_mcp.py ... test_phase6_hitl.py # Phase 1-6 regression suites
├── assets/screenshot.png
├── pytest.ini                       # Registers custom `http_integration` marker
├── requirements.txt
└── README.md
```

---

## 🛠️ Technology Stack

- **API & UI:** FastAPI, Uvicorn, Pydantic v2, Streamlit, `audio-recorder-streamlit`
- **Agent Orchestration & Tools:** LangChain, LangGraph, `langgraph-checkpoint-sqlite`, Model Context Protocol SDK (`mcp>=1.3.0`)
- **LLM & Search Providers:** Groq (`langchain-groq`), Google Gemini (`langchain-google-genai`), Local Ollama HTTP API (`LocalOllamaChatModel`), Tavily (`tavily-python`)
- **Embeddings, RAG & Documents:** `sentence-transformers` (`all-MiniLM-L6-v2`), ChromaDB, `pypdf`
- **Voice Pipeline:** `openai-whisper` (`base` model), `edge-tts>=7.3.1`
- **Security & Auth:** `PyJWT[crypto]>=2.8,<3.0`, WAL SQLite (`identities.sqlite3`, `ownership.sqlite3`, `approvals.db`, `checkpoints.db`), HMAC-SHA256 local dev tokens
- **Observability & Resilience:** Langfuse (`>=3.0.0`), Tenacity (`>=9.0.0`)
- **Testing:** Pytest (`pytest>=8.0.0`, `pytest-asyncio>=0.23.0`)

---

## 🚀 Quickstart (Local Development & Demo Mode)

> **Authentication Notice:** Every private FastAPI endpoint (`/chat`, `/documents`, `/documents/{document_id}`, `/approvals/*`, `/reset-memory`) requires an authenticated Bearer token. Unauthenticated requests fail closed with HTTP `401`. For local demonstrations without an external OIDC Identity Provider, you can explicitly enable environment-gated local **Demo User A / Demo User B** login. Production (`AGENTFORGE_ENV=production`) strictly requires OIDC (`OIDC_ISSUER_URL`, `OIDC_AUDIENCE`) and rejects dev auth.

### 1. Install Dependencies
```powershell
git clone https://github.com/Abhiprameesh/AgentForge-AI.git
cd AgentForge-AI

python -m venv .venv
.\.venv\Scripts\Activate.ps1   # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure `backend/.env`
Copy [backend/.env.example](backend/.env.example) to `backend/.env` and add your keys plus an explicit local-demo configuration:

```env
# Primary LLM (Groq) and optional Gemini fallback
GROQ_API_KEY=gsk_your_groq_api_key_here
# GOOGLE_API_KEY=your_gemini_api_key_here
TAVILY_API_KEY=your_tavily_api_key_here

# Local Demo Auth (strictly development only; keep disabled in production)
AGENTFORGE_ENV=development
AGENTFORGE_DEV_AUTH_ENABLED=true
AGENTFORGE_DEV_AUTH_SECRET=replace-with-a-random-32-plus-byte-secret-value
```

### 3. Launch Backend and Frontend
Ensure both terminals export the same environment (or read from `backend/.env`):

**Terminal 1 — FastAPI Backend (`http://127.0.0.1:8000`)**
```powershell
cd backend
..\.venv\Scripts\uvicorn main:app --reload
```

**Terminal 2 — Streamlit UI (`http://localhost:8501`)**
```powershell
cd frontend
..\.venv\Scripts\streamlit run app.py
```

**Terminal 3 (Optional) — Standalone MCP Tool Server (`stdio`)**
```powershell
.\.venv\Scripts\python backend/mcp_server.py
```

### 4. Demonstrate Cross-User Isolation & HITL Locally
1. In the Streamlit sidebar (**Local Demo Account**), choose **Demo User A** and click **Sign In**.
2. Upload a PDF (**Resume** or **Research Paper**) and run a chat query; inspect the **Agent Observability** and **Task Evaluation** sidebar panels.
3. Click **🧹 Reset Memory** to trigger a **Phase 6 HITL** `202 PENDING_APPROVAL` interrupt, then switch to **Demo User B** in the sidebar:
   - Demo User A's chat history and UI state wipe cleanly (`_clear_demo_session_state`).
   - Demo User B receives a separate backend UUID, profile, uploads directory, ChromaDB `owner_id` scope, and cannot view or approve Demo User A's pending approvals.
4. Switch back to **Demo User A** to approve or reject the pending action and resume the SQLite-checkpointed thread cleanly.

Full step-by-step instructions and production OIDC configuration live in [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md).

---

## 📊 Benchmarking & Performance Evaluation (`benchmarks/`)

AgentForge AI separates runtime task evaluation ([backend/evaluation/](backend/evaluation/)) from reproducible system benchmarking ([benchmarks/](benchmarks/)):

- **50-Case Synthetic Dataset ([benchmarks/datasets/](benchmarks/datasets/)):** 15 career, 15 research, 10 resume, and 10 interview tasks (`easy`, `medium`, `hard`), SHA-256 checksummed, free of private user resumes or API keys.
- **Deterministic Benchmark Identity (Milestone 4A):** `BenchmarkRunner` isolates every run in temporary directories and generates a deterministic internal UUIDv5 (`get_benchmark_user_id`) passed via `authenticated_user_id` so Stage 3 ownership checks execute unmodified without touching production data.
- **Strict Local Zero-Cost Ollama Policy:** Live benchmark commands run sequentially (`concurrency=1`, `temperature=0.0`) against installed local Ollama models (`gemma3:4b`, `mistral:latest`, `llama3:latest`) with zero fallback to paid cloud APIs.
- **Honest Metric Reporting:** Distinguishes **Verified Objective Results** (deterministic checks, routing, tool execution, latency avg/P50/P95, provider-reported tokens, `$0.0` local cost) from **Automated Judge Estimates** (`BenchmarkJudgeOutput`) and **Human Reviews**. Mocked unit-test runs (`is_mocked=true`) are never presented as live model performance.
- **Execution Status:**
  - **Unit / infrastructure tests (`31/31`):** Verified with mocked models in `tests/test_milestone1_benchmarks.py` and `tests/test_benchmark_reliability.py`.
  - **Recorded local smoke runs (`benchmarks/results/history.jsonl`):** Small 3-case Ollama smoke runs (`gemma3:4b` and `mistral:latest`) executed cleanly at `$0.0` external API cost; see [benchmarks/README.md](benchmarks/README.md) for historical interpretation caveats.
  - **10-case pilot & full 50-case benchmark:** Prepared in [benchmarks/configs/local_ollama_pilot.json](benchmarks/configs/local_ollama_pilot.json) (`status: "prepared_not_executed"`) and awaiting manual pilot review before running the full 50-case suite.

---

## 🧪 Verification & Test Suites

> **Storage Isolation Note:** `tests/conftest.py` globally redirects all persistent storage environment variables (`AGENTFORGE_PROFILE_ROOT`, SQLite ownership/identity/checkpoint/approval DBs, ChromaDB collections, and `AGENTFORGE_UPLOAD_ROOT`) into temporary per-test directories before application imports, keeping production files untouched during automated test execution.

Run the verified security, isolation, demo auth, and HTTP integration suites:

```powershell
# Stage 1-3 + Demo Auth (sandboxed; skips the 2 @pytest.mark.http_integration tests)
.\.venv\Scripts\python -m pytest tests/test_demo_auth.py tests/test_authentication.py tests/test_identity_propagation.py tests/test_storage_isolation.py -v

# Full Stage 1-3 + Demo Auth including ASGI HTTP TestClient integration (run outside restricted Windows sandbox)
$env:AGENTFORGE_RUN_HTTP_INTEGRATION='1'
.\.venv\Scripts\python -m pytest tests/test_demo_auth.py tests/test_authentication.py tests/test_identity_propagation.py tests/test_storage_isolation.py -v
```

Run isolated feature & benchmark infrastructure suites (mocked external APIs + temp storage):

```powershell
# Benchmark harness (31 tests)
.\.venv\Scripts\python -m pytest tests/test_milestone1_benchmarks.py tests/test_benchmark_reliability.py -v

# Phase 1-6 feature regression suites (106 tests total)
.\.venv\Scripts\python -m pytest tests/test_phase1_mcp.py tests/test_phase2_security.py tests/test_phase3_observability.py tests/test_phase4_resilience.py tests/test_phase5_evaluation.py tests/test_phase6_hitl.py -v
```

---

## ⚠️ Deployment Limitations

1. **Single-Worker / Single-Instance Topology Only:** `RateLimiter` (`backend/security/rate_limiter.py`) and `CircuitBreakerRegistry` (`backend/resilience/circuit_breaker.py`) maintain state in Python process memory, and persistent ownership, identity, checkpoint, and approval records use local WAL SQLite. Do **not** scale horizontally across multiple Uvicorn workers (`--workers > 1`) or multiple containers without replacing in-process state and SQLite with Redis/PostgreSQL.
2. **Legacy Shared Data Policy:** Any pre-Stage-3 files (such as `backend/user_profile.json` or legacy ChromaDB vectors lacking `owner_id`) are intentionally treated as unassigned legacy data and excluded by fail-closed user queries.
3. **Production OIDC Dependency:** Production mode requires HTTPS OIDC issuer discovery/JWKS and an external client/proxy injecting verified Bearer JWTs into requests.
4. **Prompt Injection Defense-in-Depth:** External web snippets and PDF RAG chunks are sanitized and marked `untrusted_content: true`, which mitigates—but cannot mathematically eliminate—novel indirect prompt-injection payloads.

---

## 📜 License

Licensed under the MIT License. See [LICENSE](LICENSE).
