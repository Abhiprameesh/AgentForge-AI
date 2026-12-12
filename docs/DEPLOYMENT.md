# AgentForge AI — Setup, Local Demonstration & Deployment Guide

This guide covers Windows/local installation, environment configuration, running local multi-user demonstrations safely, production OIDC requirements, storage backup considerations, testing commands, and current architectural limitations.

---

## 1. Prerequisites & Installation

- **Python:** Python `3.12+` recommended (verified in `.venv` on Windows with Python `3.12.3`).
- **Audio (Optional Voice Pipeline):** `ffmpeg` installed on `PATH` for OpenAI Whisper transcription; Edge-TTS works out of the box for voice synthesis and degrades gracefully to text-only if unavailable.
- **API Keys:** At least one LLM provider (`GROQ_API_KEY` or `GOOGLE_API_KEY`) and optionally `TAVILY_API_KEY` for `web_search` and `LANGFUSE_PUBLIC_KEY` / `LANGFUSE_SECRET_KEY` for tracing.
- **Local Benchmarks Only:** Ollama installed with `gemma3:4b`, `mistral:latest`, or `llama3:latest` for zero-cost benchmarking.

```powershell
git clone https://github.com/Abhiprameesh/AgentForge-AI.git
cd AgentForge-AI

python -m venv .venv
.\.venv\Scripts\Activate.ps1   # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

---

## 2. Environment Configuration (`backend/.env`)

Start from [backend/.env.example](../backend/.env.example). Never commit `backend/.env` or API secrets to source control.

### Key Configuration Groups

| Group | Variables | Notes |
|---|---|---|
| **LLM & Search** | `GROQ_API_KEY`, `GROQ_MODEL` (`openai/gpt-oss-120b`), `GOOGLE_API_KEY`, `GEMINI_MODEL` (`gemini-3-flash-preview`), `TAVILY_API_KEY` | Groq is primary when `GROQ_API_KEY` is set; Gemini acts as fallback. |
| **Authentication (Production OIDC)** | `AGENTFORGE_ENV=production`, `OIDC_ISSUER_URL`, `OIDC_AUDIENCE`, `OIDC_JWKS_URL` (optional), `OIDC_HTTP_TIMEOUT_SECONDS` (`5`), `AGENTFORGE_IDENTITY_DB_PATH` | HTTPS issuer URL required (loopback HTTP allowed only outside production). `AGENTFORGE_DEV_AUTH_ENABLED` must stay `false`. |
| **Authentication (Local Demo Only)** | `AGENTFORGE_ENV=development`, `AGENTFORGE_DEV_AUTH_ENABLED=true`, `AGENTFORGE_DEV_AUTH_SECRET` (>= 32 bytes), `AGENTFORGE_DEV_SESSION_TTL_SECONDS` (`3600`) | Rejected automatically in production or if secret is weak/missing. |
| **Storage Paths** | `AGENTFORGE_PROFILE_ROOT`, `AGENTFORGE_UPLOAD_ROOT`, `AGENTFORGE_OWNERSHIP_DB_PATH`, `AGENTFORGE_IDENTITY_DB_PATH`, `LANGGRAPH_CHECKPOINT_DB_PATH`, `HITL_APPROVAL_DB_PATH`, `AGENTFORGE_CHAT_MEMORY_DB_PATH`, `AGENTFORGE_AGENT_MEMORY_DB_PATH`, `AGENTFORGE_RESEARCH_DB_PATH` | Defaults resolve under `backend/user_profiles/`, `backend/uploads/`, `backend/data/`, `backend/chroma_db/`, `backend/agent_memory_db/`, and `backend/research_db/`. |
| **HITL Approvals (Phase 6)** | `HITL_ENABLED=true`, `HITL_APPROVAL_TTL_SECONDS=300`, `HITL_AUDIT_LOG_ENABLED=true` | Production deployments should also configure `HITL_LOCAL_DEV_MODE=false` / `HITL_REQUIRE_AUTHENTICATION=true` alongside OIDC. |
| **Evaluation (Phase 5)** | `EVALUATION_ENABLED=true`, `EVALUATION_LLM_JUDGE_ENABLED=true`, `EVALUATION_MAX_REFINEMENTS=1`, `EVALUATION_TIMEOUT_SECONDS=35`, `EVALUATION_TEMPERATURE=0.0` | Enforces at most one bounded refinement loop. |
| **Observability (Phase 3)** | `LANGFUSE_ENABLED`, `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, `LANGFUSE_BASE_URL`, `LANGFUSE_CAPTURE_CONTENT=false` | Optional & fail-open; metadata-only tracing by default. |
| **Resilience & Rate Limits** | `LLM_TIMEOUT_SECONDS=30`, `GRAPH_TIMEOUT_SECONDS=90`, `RETRY_MAX_ATTEMPTS=3`, `CB_FAILURE_THRESHOLD=3`, `RATE_LIMIT_*` | Centralized timeouts, Tenacity backoff, breakers, and sliding-window limits. |

---

## 3. Local Demonstration Walkthrough (Demo User A & Demo User B)

Local development authentication enables two non-personal personas (**Demo User A** and **Demo User B**) signed in-process using `AGENTFORGE_DEV_AUTH_SECRET` (`backend/security/demo_auth.py`).

> **Strict Environment Boundary:** Do **not** run with `AGENTFORGE_DEV_AUTH_ENABLED=true` in any shared or internet-facing deployment. Both the FastAPI backend and the Streamlit frontend must see the exact same `AGENTFORGE_ENV`, `AGENTFORGE_DEV_AUTH_ENABLED`, and `AGENTFORGE_DEV_AUTH_SECRET` values (for example via `backend/.env`).

### Step 1: Set Development Demo Auth Variables in `backend/.env`

```env
GROQ_API_KEY=gsk_your_groq_api_key_here
TAVILY_API_KEY=your_tavily_api_key_here

AGENTFORGE_ENV=development
AGENTFORGE_DEV_AUTH_ENABLED=true
AGENTFORGE_DEV_AUTH_SECRET=replace-with-a-random-secret-at-least-32-bytes-long
AGENTFORGE_DEV_SESSION_TTL_SECONDS=3600
```

### Step 2: Start the Services (Two Terminals, Single Worker)

**Terminal 1 — FastAPI Backend**
```powershell
cd backend
..\.venv\Scripts\uvicorn main:app --host 127.0.0.1 --port 8000
```
*(Wait for `Application startup complete.` before sending requests. Use `--reload` during active development, keeping workers at `1`.)*

**Terminal 2 — Streamlit Frontend**
```powershell
cd frontend
..\.venv\Scripts\streamlit run app.py
```
*(Opens at `http://localhost:8501`.)*

### Step 3: Walk Through Core Capabilities & Isolation

1. **Sign In as Demo User A:**
   - In the Streamlit sidebar under **🔐 Local Demo Account**, select **Demo User A** and click **Sign In**. Note the internal `user_id` prefix displayed in the sidebar.
2. **RAG Workflow:**
   - Choose **Research Paper**, upload an AI/ML PDF, and ask a technical question (e.g., *"Summarize the methodology and key findings in this paper"*).
   - Inspect **Retrieved Research Chunks**, **Agent Observability** (`Selected Agent: research`, latencies, token usage), and **Task Evaluation** (`Evaluation Status`, `Overall Score`, `Correctness Assessment`) in the sidebar.
3. **MCP Tool Execution:**
   - Ask a real-time career or interview prompt (e.g., *"Search for recent open-source LLM evaluation benchmarks and generate one ML interview question"*). Watch **Tool Call Count** increment and inspect results from `web_search` / `generate_ml_interview_question`.
4. **HITL Approval Interrupt:**
   - Click **🧹 Reset Memory** in the sidebar. The backend returns `202 PENDING_APPROVAL` and renders a pending approval card in **Human-in-the-Loop Approvals**.
5. **Cross-User Isolation Check (Demo User B):**
   - Select **Demo User B** in **Local Demo Account** and click **Sign In**:
     - Streamlit clears Demo User A's chat messages, session ID, observability/evaluation panels, retrieved chunks, and cached approval cards (`_clear_demo_session_state`).
     - Demo User B receives a distinct backend UUID, sees zero pending approvals from Demo User A, and cannot retrieve Demo User A's uploaded PDF chunks or profile.
   - Switch back to **Demo User A** and click **Approve** or **Reject** to complete or cancel the SQLite-checkpointed `reset_all_memory` thread.

*(Optional CLI token helper for `curl` / API tests in dev mode: `.\.venv\Scripts\python backend/security/demo_auth.py --account demo_user_a`.)*

---

## 4. Production OIDC Deployment Requirements

For single-instance authenticated hosting behind a reverse proxy / OIDC identity provider:

1. **Configure OIDC and Disable Dev Auth:**
   ```env
   AGENTFORGE_ENV=production
   AGENTFORGE_DEV_AUTH_ENABLED=false
   OIDC_ISSUER_URL=https://your-idp.example.com/
   OIDC_AUDIENCE=agentforge-api
   HITL_LOCAL_DEV_MODE=false
   HITL_REQUIRE_AUTHENTICATION=true
   ```
2. **Proxy Credential Forwarding:** Configure your reverse proxy or Streamlit hosting layer to inject a verified `Authorization: Bearer <oidc-jwt>` header (`_verified_bearer_header()` automatically prioritizes proxy OIDC headers over any session state).
3. **Single-Worker ASGI Launch (Backend Directory):**
   ```powershell
   cd backend
   ..\.venv\Scripts\uvicorn main:app --host 0.0.0.0 --port 8000 --workers 1
   ```
   *(For local development with auto-reload, run `..\.venv\Scripts\uvicorn main:app --reload` from inside `backend/`. On Linux/macOS, use `../.venv/bin/uvicorn`.)*

---

## 5. Persistent Storage, Backup & Recovery

All persistent state resides on the local filesystem and must be backed up consistently before upgrades:

| Artifact / Directory | Contents | Backup Notes |
|---|---|---|
| `backend/data/identities.sqlite3` | OIDC `(issuer, subject)` -> internal `user_id` map | SQLite backup (WAL checkpoint or cold copy). |
| `backend/data/ownership.sqlite3` | Session, thread & document ownership bindings | Must be backed up together with `uploads/` and `checkpoints.db`. |
| `backend/data/checkpoints.db` | LangGraph WAL checkpoints (`SqliteSaver`) + thread map | WAL files (`-wal`, `-shm`) must be copied atomically or stopped cleanly first. |
| `backend/data/approvals.db` | HITL approval records & SHA-256 hashes | WAL SQLite; preserve for auditability and active approvals. |
| `backend/user_profiles/` | Per-user `<uuid>.json` profiles | File-level backup. |
| `backend/uploads/` | Per-user `<owner_uuid>/<doc_uuid>.pdf` files | File-level backup; linked to `ownership.sqlite3`. |
| `backend/chroma_db/`, `backend/agent_memory_db/`, `backend/research_db/` | ChromaDB persistent vector collections | Stop backend before snapshotting to avoid SQLite/index skew. |

> **Legacy Data:** Pre-Stage-3 files such as `backend/user_profile.json` and unowned ChromaDB records remain unassigned and excluded unless an explicit, operator-approved migration is performed.

---

## 6. Verification & Testing Commands

- **Stage 1–3 + Demo Auth (Sandboxed):**
  ```powershell
  .\.venv\Scripts\python -m pytest tests/test_demo_auth.py tests/test_authentication.py tests/test_identity_propagation.py tests/test_storage_isolation.py -v
  ```
- **Stage 1–3 + Demo Auth + HTTP `TestClient` Integration (Run outside restricted Windows sandbox):**
  ```powershell
  $env:AGENTFORGE_RUN_HTTP_INTEGRATION='1'
  .\.venv\Scripts\python -m pytest tests/test_demo_auth.py tests/test_authentication.py tests/test_identity_propagation.py tests/test_storage_isolation.py -v
  ```
- **Benchmark Infrastructure Suite (`31` mocked/isolated tests):**
  ```powershell
  .\.venv\Scripts\python -m pytest tests/test_milestone1_benchmarks.py tests/test_benchmark_reliability.py -v
  ```
- **Phase 1–6 Feature Regression Suites (`106` mocked/isolated tests total):**
  ```powershell
  .\.venv\Scripts\python -m pytest tests/test_phase1_mcp.py tests/test_phase2_security.py tests/test_phase3_observability.py tests/test_phase4_resilience.py tests/test_phase5_evaluation.py tests/test_phase6_hitl.py -v
  ```
- **Local Zero-Cost Ollama Benchmark Commands:**
  ```powershell
  ollama list
  .\.venv\Scripts\python -m benchmarks.runner --smoke --model ollama_gemma3_4b --concurrency 1
  ```

---

## 7. Deployment Limitations (Do Not Overclaim)

- **Not Multi-Worker Ready:** Running `--workers > 1` breaks shared rate limits (`RateLimiter`) and shared circuit breakers (`CircuitBreakerRegistry`) because both are stored in Python process memory.
- **No Horizontal / Multi-Host Scaling:** Local WAL SQLite databases and filesystem uploads/ChromaDB directories assume a single host with local disk storage. Distributed scaling would require PostgreSQL for checkpoints/approvals/ownership, Redis for rate limits and circuit breakers, and object storage / a client-server vector DB.
- **Local Demo Suitable, Single-Instance Only After OIDC Config:** Suitable for local demonstrations with Dev Auth enabled, and for single-instance deployment only when configured with an external HTTPS OIDC provider, `AGENTFORGE_DEV_AUTH_ENABLED=false`, and `HITL_LOCAL_DEV_MODE=false`.
