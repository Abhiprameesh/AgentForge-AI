# AgentForge AI — System Architecture

This document describes the implemented architecture, orchestration graph, tool execution pipeline, RAG/memory layers, HITL checkpoint lifecycle, observability, resilience, and isolated benchmarking architecture of **AgentForge AI**.

---

## 1. Overall System Architecture

AgentForge AI separates presentation (`frontend/`), authenticated API orchestration (`backend/main.py`, `backend/workflow.py`), tool execution (`backend/mcp_server.py`, `backend/mcp_client.py`), security and identity enforcement (`backend/security/`, `backend/approval/`), stateful persistence (`backend/data/`, ChromaDB stores, `backend/user_profiles/`, `backend/uploads/`), and offline benchmarking (`benchmarks/`).

```mermaid
flowchart TB
    subgraph Client["Frontend Layer (Streamlit)"]
        AppUI["frontend/app.py\nChat, Voice, Observability, Evaluation, Demo Auth"]
        HitlUI["frontend/hitl_ui.py\nPending Approval Cards & Decisions"]
        BenchUI["frontend/benchmark_ui.py\nDatasets, Model Inventory & History"]
    end

    subgraph Edge["API & Identity Boundary (FastAPI)"]
        FastAPIApp["backend/main.py\nREST Endpoints & Lifespan"]
        AuthDep["backend/security/authentication.py\nOIDC JWT / Dev Token Verification"]
        IdReg["backend/security/identity.py\nSQLiteIdentityRegistry -> Internal UUID"]
        OwnReg["backend/security/ownership.py\nSession, Thread & Document Bindings"]
    end

    subgraph Orchestration["LangGraph CheckpointedWorkflow"]
        Graph["backend/workflow.py\nRouter, 4 Specialists, Tool Loop, Evaluation, HITL"]
        ResLLM["backend/agent.py\nResilientChatModel: Groq -> Gemini Fallback"]
        Eval["backend/evaluation/\nTaskDecomposer, Deterministic Checks & Tool-Free Judge"]
    end

    subgraph GuardedTools["Security, Tools & RAG"]
        Policy["backend/security/policy_engine.py\nDefault-Deny Matrix, Pydantic Validators, RateLimiter"]
        MCPMgr["backend/mcp_client.py\nMCPClientManager"]
        MCPServ["backend/mcp_server.py\nFastMCP Server (6 Curated Tools)"]
        Embed["backend/embedding_service.py\nShared all-MiniLM-L6-v2 Singleton"]
        DocTools["backend/tools.py & research_agent.py\nOwner-Scoped Resume & Paper PDF Pipeline"]
    end

    subgraph Persistence["User-Scoped & Durable State"]
        Profiles["UserProfileStore\nbackend/user_profiles/"]
        Uploads["UserDocumentStore\nbackend/uploads/"]
        Chroma["ChromaDB Collections\nchat_memory / agent_memory / research_papers"]
        SQLiteState["WAL SQLite Databases\ncheckpoints.db / approvals.db / ownership / identities"]
    end

    subgraph Telemetry["Cross-Cutting Observability & Resilience"]
        Obs["backend/observability/\nLangfuse v5 Fail-Open OTel Tracing"]
        Resil["backend/resilience/\nTenacity Retries, Timeouts & Circuit Breakers"]
    end

    AppUI -->|"Bearer Token + JSON/PDF"| FastAPIApp
    HitlUI -->|"Bearer Token + Approve/Reject"| FastAPIApp
    FastAPIApp --> AuthDep --> IdReg
    FastAPIApp --> OwnReg
    FastAPIApp -->|"authenticated_user_id + thread_id"| Graph
    Graph --> ResLLM
    Graph --> Eval
    Graph --> Policy --> MCPMgr --> MCPServ
    FastAPIApp --> DocTools
    DocTools --> Embed
    Graph --> Embed
    FastAPIApp --> Profiles
    FastAPIApp --> Uploads
    Graph --> Chroma
    Graph --> SQLiteState
    FastAPIApp -.-> Obs
    Graph -.-> Obs
    ResLLM --> Resil
    MCPServ --> Resil
```

### API Surface (`backend/main.py`)

| Endpoint | Permission Required | Purpose |
|---|---|---|
| `GET /health` | None | Returns service status, `hitl_enabled`, and `auth_mode`. |
| `POST /documents` | `documents:write` | Validates PDF bytes (`%PDF-`, max 10 MB) and saves under `UserDocumentStore` (`<owner_uuid>/<doc_uuid>.pdf`). |
| `DELETE /documents/{document_id}` | `documents:delete` | Verifies owner binding and deletes both DB record and file cleanly. |
| `POST /chat` | `chat:write` | Establishes/verifies server session, transcribes optional audio (Whisper), loads user profile & memories, enforces document ownership, runs LangGraph workflow, optionally synthesizes audio (Edge-TTS). |
| `POST /reset-memory` | `memory:reset` | Starts an owner-bound thread that enters HITL `approval_gate` (`202 PENDING_APPROVAL`) when HITL is enabled. |
| `GET /approvals/pending` | `approvals:read` | Lists non-expired pending approvals filtered strictly to `owner_user_id` (and verified `thread_id` if given). |
| `GET /approvals/{approval_id}` | `approvals:read` | Returns sanitized `PendingApprovalSummary` after asserting thread and approval ownership (`404` otherwise). |
| `POST /approvals/{approval_id}/approve` | `approvals:decide` | Validates ownership, RBAC, expiry, and transitions state to `APPROVED`, then resumes `Command(resume=...)`. |
| `POST /approvals/{approval_id}/reject` | `approvals:decide` | Marks `REJECTED` and resumes graph onto `approval_rejected` without executing the action. |

---

## 2. LangGraph Multi-Agent Workflow (`backend/workflow.py`)

`CheckpointedWorkflow` wraps a `StateGraph(AgentState)` compiled lazily with `SqliteSaver` (`backend/checkpointing.py`) so importing modules or running isolated tests never creates production SQLite files. On every `invoke` / `ainvoke`, it verifies `assert_thread_owner(thread_id, user_id)` when `authenticated_user_id` or `configurable.owner_user_id` is supplied.

```mermaid
flowchart TD
    StartNode(["Workflow Entry / Resume"]) --> EntryRouter{"entry_router\nPending HITL action?"}

    EntryRouter -->|"Consequential action\nor reset intent"| ApprovalGate["approval_gate\nApprovalStore + interrupt()"]
    EntryRouter -->|"Normal query"| Router["router_node\nLLM Intent Classifier"]

    Router -->|"resume"| ResumeAgent["resume_node"]
    Router -->|"research"| ResearchAgent["research_node\n(RAG + Memories)"]
    Router -->|"interview"| InterviewAgent["interview_node"]
    Router -->|"career"| CareerAgent["career_node"]

    ResumeAgent --> SpecOutcome{"route_specialist_outcome"}
    ResearchAgent --> SpecOutcome
    InterviewAgent --> SpecOutcome
    CareerAgent --> SpecOutcome

    SpecOutcome -->|"tool_calls & iters < max"| SecureTools["secure_tool_node\nPolicyEngine + RateLimiter + MCP"]
    SecureTools -->|"route_back_to_agent"| CallingAgent["Active Specialist Node"]
    SecureTools -->|"Unauthorized agent"| EndNode(["END"])

    SpecOutcome -->|"Consequential tool"| ApprovalGate
    SpecOutcome -->|"Final draft response"| EvalNode["evaluation_node\nTaskDecomposer + Checks + Judge"]

    ApprovalGate -->|"APPROVED\nCommand(resume)"| ExecAction["consequential_action\nSHA-256 Verify + Execute Once"]
    ApprovalGate -->|"REJECTED / EXPIRED\n/ TAMPERED"| RejectNode["approval_rejected\nNo Action Executed"]
    RejectNode --> EndNode

    ExecAction -->|"Standalone reset"| EndNode
    ExecAction -->|"Embedded chat action\n(e.g. profile overwrite)"| PostRouter["router or Active Specialist"]

    EvalNode --> EvalRouter{"evaluation_router"}
    EvalRouter -->|"COMPLETED or\nPARTIALLY_COMPLETED"| EndNode
    EvalRouter -->|"refinement_required\nattempt <= max (1)"| CallingAgent
    EvalRouter -->|"FAILED / INCONCLUSIVE\nafter cap"| TerminateNode["controlled_termination\nSafe Failure Response"]
    TerminateNode --> EndNode
```

### Specialist Agents (`backend/agents/`)
- **`career` (`career_agent.py`):** AI/ML career guidance, job-search advice, and general queries; permitted tools: `web_search`, `get_current_time`, `motivational_quote`, `resume_tip`, `generate_ml_interview_question`.
- **`research` (`research_agent_node.py`):** Research synthesis grounded in `research_papers` ChromaDB RAG (`retrieve_research_context_status`) and web search; permitted tools: `query_research_papers`, `web_search`, `get_current_time`.
- **`resume` (`resume_agent.py`):** ATS analysis and resume feedback using extracted PDF text from `UserDocumentStore` (`backend/tools.py`); permitted tools: `resume_tip`, `web_search`.
- **`interview` (`interview_agent.py`):** Concise spoken-friendly technical interviewer; permitted tools: `generate_ml_interview_question`, `get_current_time`, `motivational_quote`.

---

## 3. Human-in-the-Loop Approval Flow (`backend/approval/` & `backend/checkpointing.py`)

Consequential operations pause execution inside `approval_gate` via `langgraph.types.interrupt(...)`, persisting full graph state in WAL SQLite (`checkpoints.db`) and creating an immutable SHA-256-hashed approval record in WAL SQLite (`approvals.db`).

```mermaid
sequenceDiagram
    autonumber
    actor User as Authenticated User
    participant UI as Streamlit UI
    participant API as FastAPI Backend
    participant Graph as CheckpointedWorkflow
    participant Store as ApprovalStore (SQLite WAL)
    participant CP as SqliteSaver (checkpoints.db)

    User->>UI: Click "Reset Memory" or overwrite profile
    UI->>API: POST /reset-memory or /chat (Bearer Token)
    API->>API: Register thread_id -> owner_user_id
    API->>Graph: ainvoke(input, config={thread_id, owner_user_id})
    Graph->>Graph: approval_gate_node
    Graph->>Store: create_or_get_pending_approval(snapshot + SHA-256 argument hash)
    Store-->>Graph: ApprovalRecord (PENDING)
    Graph->>CP: Save checkpoint + interrupt(payload)
    API-->>UI: 202 PENDING_APPROVAL (sanitized summary)

    Note over Graph,CP: Execution stays paused safely across process restarts

    User->>UI: Click Approve or Reject in sidebar
    UI->>API: POST /approvals/{id}/approve (or /reject) + Bearer Token
    API->>API: Verify owner_user_id == record.owner_user_id & thread owner
    API->>Store: BEGIN IMMEDIATE CAS PENDING -> APPROVED (verify TTL & thread)
    API->>Graph: ainvoke(Command(resume={"approval_id", "decision"}))
    CP-->>Graph: Restore exact thread_id state
    Graph->>Store: Verify owner + recompute & compare argument SHA-256
    Store->>Store: CAS APPROVED -> EXECUTING -> EXECUTED (single-use)
    Graph-->>API: Resumed response + execution_id
    API-->>UI: ApprovalDecisionResponse
```

---

## 4. Resilience, Observability & Task Evaluation

### Resilience (`backend/resilience/`, `backend/agent.py`)
- **Single Retry Owner:** `ChatGroq` and `ChatGoogleGenerativeAI` are constructed with `max_retries=0` so retries never multiply across SDK layers. Tenacity (`retry.py`) handles transient network/HTTP errors with exponential backoff and jitter (`RETRY_MAX_ATTEMPTS=3`, `RETRY_BASE_DELAY_SECONDS=0.5`, `RETRY_MAX_DELAY_SECONDS=8.0`). Non-retryable security, validation, rate-limit, timeout, and open-circuit failures fail fast.
- **Explicit Timeouts (`timeout.py`):** Per-operation caps across LLM (`30s`), MCP tools (`15s`), Tavily web search (`15s`), RAG (`10s`), PDF processing (`20s`), Whisper STT (`30s`), Edge-TTS (`20s`), and total workflow deadline (`GRAPH_TIMEOUT_SECONDS=90s`).
- **Circuit Breakers (`circuit_breaker.py`) & Failover:** Independent `CLOSED` / `OPEN` / `HALF_OPEN` breakers for `groq`, `gemini`, `tavily`, `mcp_remote`, and `edge_tts` (`CB_FAILURE_THRESHOLD=3`, `CB_RECOVERY_TIMEOUT_SECONDS=30s`). `ResilientChatModel` fails over once from Groq to Gemini on outages, rate limits, timeouts, or open breakers, and degrades gracefully if Edge-TTS fails (`audio_status="failed"`).

### Observability (`backend/observability/`)
- **Langfuse v5 SDK (OpenTelemetry):** Root trace per `/chat` (`agentforge_chat_request`), `/reset-memory`, and approval decision, correlating sub-spans (`whisper_transcription`, `document_ingest`, `LangGraph`, `router_node`, `specialist_agent:<id>`, `research_rag_retrieval`, `secure_tool_node`, `edge_tts_synthesis`).
- **Fail-Open Privacy Default:** Runs cleanly as a no-op if Langfuse keys are absent. With `LANGFUSE_CAPTURE_CONTENT=false` (default), prompts/responses/chunks are omitted or masked while durations, token counts, model names, and redacted error categories are recorded. Missing usage metadata remains `tokens_available=false` / `null` rather than zero-padded.

### Phase 5 Runtime Evaluation (`backend/evaluation/`)
- Runs inside `evaluation_node` immediately after specialist generation.
- `TaskDecomposer` separates mandatory vs. optional requirements.
- `run_deterministic_checks` validates non-emptiness, tool execution history, citations against RAG/search outputs, RAG outage honesty, and specialist formatting.
- Optional tool-free `LLMJudgeOutput` evaluator scores dimensions (`0.0`–`1.0`) while keeping unapplicable/unverified fields `null` and distinguishing `"evaluator_estimate"` from `"verified_evidence_backed"`.
- Triggers at most one refinement pass (`EVALUATION_MAX_REFINEMENTS=1`); failed final drafts are routed to `controlled_termination` and excluded from persistent memory.

---

## 5. Isolated Benchmarking Architecture (`benchmarks/`)

The benchmarking system is decoupled from production runtime evaluation:
- **50-Case Synthetic Dataset (`benchmarks/datasets/`):** `career_tasks.json` (15), `research_tasks.json` (15), `resume_tasks.json` (10), `interview_tasks.json` (10), SHA-256 checksummed.
- **Deterministic Benchmark Identity & Storage Isolation (`benchmarks/runner.py`):** Each case binds `authenticated_user_id = get_benchmark_user_id(case_id)` (deterministic UUIDv5) and overrides SQLite checkpoints, approvals, identity/ownership DBs, uploads, profiles, and ChromaDB paths into a temporary run directory.
- **Zero-Cost Local Ollama Policy:** Live runs execute sequentially (`concurrency=1`, `temperature=0.0`) against installed local Ollama models via `LocalOllamaChatModel` (`http://127.0.0.1:11434/api/chat`) and never fall back to paid cloud APIs.
- **Outputs:** Each run writes a new timestamped folder under `benchmarks/results/<run_id>/` containing `results.jsonl`, `summary.json`, `summary.csv`, `cases.csv`, a 13-section `report.md`, and Pillow charts (`charts/*.png`), plus appends a summary record to `benchmarks/results/history.jsonl`.
