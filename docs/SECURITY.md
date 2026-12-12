# AgentForge AI — Security & Multi-User Isolation

AgentForge AI enforces authentication, authorization, cross-user storage isolation, and runtime tool guardrails in backend code rather than relying on client-supplied identifiers or LLM prompt compliance.

---

## 1. Authentication & Identity Propagation

All private API routes (`/chat`, `/documents`, `/documents/{document_id}`, `/approvals/*`, `/reset-memory`) enforce Bearer token authentication via FastAPI dependencies (`get_current_user` and `require_permissions(...)` in `backend/security/authentication.py`). Only `GET /health` is public.

```mermaid
flowchart LR
    Req["HTTP Request\nAuthorization: Bearer token"] --> Extract{"Development vs OIDC\nAuthenticationSettings"}

    Extract -->|"Production Mode\n(OIDC Required)"| OIDC["OIDCJWTVerifier\nPyJWT + OIDC Discovery + JWKS Cache"]
    Extract -->|"Development Mode Only\nAGENTFORGE_DEV_AUTH_ENABLED=true"| Dev["DevelopmentSessionAuthenticator\nHMAC-SHA256 + Canonical Base64url"]
    Extract -->|"Missing / Malformed / Production Lockout"| Reject401["HTTP 401 / 503 Fail-Closed"]

    OIDC -->|"Verified Claims\nissuer, sub, permissions"| IdMap["SQLiteIdentityRegistry\nidentities.sqlite3"]
    Dev -->|"Verified Claims\nDEMO_ISSUER, subject, permissions"| IdMap

    IdMap -->|"Immutable Backend UUIDv4"| AuthUser["AuthenticatedUser\nuser_id, permissions, auth_method"]
    AuthUser -->|"RBAC Check"| Perm{"require_permissions(...)\nHas required scope?"}
    Perm -->|"No"| Reject403["HTTP 403 Forbidden"]
    Perm -->|"Yes"| Route["Route Handler + RequestOwnershipRegistry"]
    Route -->|"authenticated_user_id + server session/thread"| State["LangGraph AgentState\n(Never Injected Into LLM Prompts)"]
    State -->|"authenticated_user_context(user_id)"| Stores["User-Scoped Stores & Tools\nProfiles / ChromaDB / Docs / HITL"]
```

### Key Guarantees
- **Opaque Server-Assigned Identity:** External `(issuer, subject)` claims map deterministically in `SQLiteIdentityRegistry` (`backend/data/identities.sqlite3`) to a backend-generated UUIDv4 (`user_id`). Client headers or JSON fields cannot choose or spoof `user_id`.
- **Canonical Dev Token Validation:** `DevelopmentSessionAuthenticator` formats tokens as `dev1.<payload>.<signature>`, verifies HMAC-SHA256 with `hmac.compare_digest`, checks token expiry, and enforces canonical Base64url encoding (rejecting non-zero unused padding bits).
- **Development-Only Demo Lockout:** `AGENTFORGE_DEV_AUTH_ENABLED=true` is rejected by `AuthenticationSettings.validate()` whenever `AGENTFORGE_ENV` is `production` or `prod`, when `AGENTFORGE_DEV_AUTH_SECRET` is under 32 bytes, or when OIDC/dev auth are both unconfigured. There are zero unauthenticated token-issuing HTTP endpoints.
- **No Identity Leakage to Prompts:** `authenticated_user_id` travels in `AgentState` and `authenticated_user_context` (`ContextVar`), never in model prompts or MCP tool argument schemas.

### RBAC Permissions Checked by Routes
- `chat:write` (`POST /chat`)
- `documents:write` (`POST /documents`)
- `documents:delete` (`DELETE /documents/{document_id}`)
- `approvals:read` (`GET /approvals/pending`, `GET /approvals/{approval_id}`)
- `approvals:decide` (`POST /approvals/{approval_id}/approve`, `POST /approvals/{approval_id}/reject`)
- `memory:reset` (`POST /reset-memory`)

---

## 2. Persistent Multi-User Storage Isolation

Every user-scoped persistence layer enforces owner verification before reading, writing, deleting, or resuming state. Unknown resources and cross-user accesses fail closed with HTTP `404` (or `ValueError` in internal stores) so resource existence is not leaked across users.

```mermaid
flowchart TB
    UserCtx["Verified AuthenticatedUser\nuser_id (UUIDv4)"] --> Own["RequestOwnershipRegistry\nownership.sqlite3 (WAL)"]

    Own -->|"session_owners"| Sess["Server Session Binding\nUnknown or Other User -> 404"]
    Own -->|"thread_owners"| Thr["Server Thread Binding\nChecked on Invoke, Resume & Approvals"]
    Own -->|"document_owners"| DocStore["UserDocumentStore\nbackend/uploads/owner_uuid/doc_uuid.pdf"]

    UserCtx --> Prof["UserProfileStore\nbackend/user_profiles/owner_uuid.json\nAtomic mkstemp + fsync + replace"]

    UserCtx --> ChromaChat["ChromaDB: chat_memory\nwhere={owner_id: user_id}"]
    UserCtx --> ChromaAgent["ChromaDB: agent_memory\nwhere={$and: [agent, owner_id]}"]
    UserCtx --> ChromaRAG["ChromaDB: research_papers\nwhere={$or: [owner_id, visibility=shared]}"]

    UserCtx --> HitlDB["ApprovalStore & CheckpointManager\napprovals.db & checkpoints.db (WAL)\nowner_user_id + SHA-256 arg hash"]

    Legacy["Unassigned Legacy Data\ne.g. backend/user_profile.json & unowned vectors"] -.->|"Never Auto-Migrated\nExcluded by Owner Filters"| Blocked(["Inaccessible to New Users"])
```

### Storage Domain Isolation Details

| Domain | Mechanism | Fail-Closed Behavior |
|---|---|---|
| **Sessions & Threads** (`backend/security/ownership.py`, `backend/checkpointing.py`) | WAL SQLite `session_owners` and `thread_owners` tables bound to `owner_user_id`. Client-forged `session_id`s are never adopted. | Unknown or cross-user `session_id` / `thread_id` returns HTTP `404` or raises `ThreadOwnershipError`. |
| **Uploaded PDFs** (`backend/document_store.py`) | Server assigns UUID `document_id` and stores file at `<upload_root>/<owner_uuid>/<document_uuid>.pdf` after `%PDF-` header check and 10 MB size cap. Canonical path verification (`realpath` + `commonpath`). | Cross-user or invalid UUID `document_id` returns HTTP `404` across `DELETE /documents/{id}` and `POST /chat`. SQLite connections close cleanly via context managers. |
| **User Profiles** (`backend/profile_memory.py`) | Writes `<profile_root>/<owner_uuid>.json` atomically (`tempfile.mkstemp`, `fsync`, `os.replace`) protected by per-user `RLock`. | Missing profile returns `{}` safely; invalid/empty `user_id` raises `ValueError`. |
| **Vector Memory & RAG** (`vector_memory.py`, `agent_memory.py`, `research_agent.py`) | `validate_owner_id(user_id)` required on every read/write/delete; records tagged with `"owner_id": owner` (plus shared research corpus `"visibility": "shared"`). | Records without `owner_id` are automatically excluded by Chroma `where` clauses. |
| **HITL Approvals & Checkpoints** (`backend/approval/`, `backend/checkpointing.py`) | `ApprovalRecord.owner_user_id` bound at creation alongside `thread_id` and immutable `argument_sha256`. Approval endpoints verify both thread owner and approval owner. Set `HITL_LOCAL_DEV_MODE=false` (and `HITL_REQUIRE_AUTHENTICATION=true`) in production so direct HITL helpers fail closed (`503` without `HITL_AUTH_TOKEN` or identity provider) and `GET /health` reports `auth_mode="production_auth_required"`. | Cross-user listing excludes foreign records; cross-user get/approve/reject returns HTTP `404`; tampering returns `403`. |

---

## 3. Legacy Data Policy

All pre-Stage-3 shared data (including any existing `backend/user_profile.json`, pre-existing ChromaDB vectors missing `owner_id`, prior uploads, checkpoints, or unowned approval records) is intentionally kept **unassigned** and **never automatically migrated** to authenticated users.

Any future migration of legacy records must follow a manual, operator-approved runbook:
1. Take offline cold backups of `backend/user_profile.json`, `backend/uploads/`, `backend/data/`, and all ChromaDB directories (`chroma_db/`, `agent_memory_db/`, `research_db/`).
2. Confirm explicit user ownership mapping against `SQLiteIdentityRegistry` before assigning any record.
3. Run an explicit, audited script to copy files/metadata with `owner_id` stamps while verifying integrity and retaining a full rollback copy.

---

## 4. Tool Execution Guardrails (`backend/security/`)

Every MCP tool invocation inside `secure_tool_node` passes through four runtime checks regardless of prompt wording or LangGraph state contents:

1. **Default-Deny Authorization (`policy_engine.py`):** Verifies `(agent_name, tool_name)` against an explicit allow-list matrix. `analyze_resume` is never exposed as an MCP tool.
2. **Strict Schema & SSRF Validation (`validators.py`):** Pydantic v2 models (`extra="forbid"`) reject unknown parameters, boolean-as-int coercion, invalid IANA timezones, oversized queries (`>500` chars), and unsafe URLs (`file://`, `javascript:`, loopback/private IPv4/IPv6 ranges).
3. **Sliding-Window & Loop Rate Limiting (`rate_limiter.py`):** Caps calls per tool, per agent, per session, and identical `(tool, args)` loops within process memory.
4. **Sanitization & Audit Logging (`validators.py`, `audit_logger.py`):** Truncates outputs (`MAX_TOOL_OUTPUT_CHARS=8000`), tags external search and RAG outputs with `untrusted_content: true`, redacts API secrets/Bearer tokens (`gsk_*`, `tvly-*`, `sk-lf-*`, `AIza*`, JWT/Bearer values), and logs structured JSON security events.

| Tool Name | Career | Research | Interview | Resume | Unknown Agent |
|---|:---:|:---:|:---:|:---:|:---:|
| `web_search` | Allowed | Allowed | Denied | Allowed | Denied |
| `get_current_time` | Allowed | Allowed | Allowed | Denied | Denied |
| `motivational_quote` | Allowed | Denied | Allowed | Denied | Denied |
| `resume_tip` | Allowed | Denied | Denied | Allowed | Denied |
| `generate_ml_interview_question` | Allowed | Denied | Allowed | Denied | Denied |
| `query_research_papers` | Denied | Allowed | Denied | Denied | Denied |

---

## 5. Security Verification & Remaining Boundaries

- **Verified Coverage:** Stage 1–3 + Demo Auth test suites (`41/41` passing with `AGENTFORGE_RUN_HTTP_INTEGRATION=1`) validate OIDC JWT/JWKS checks, canonical Base64url validation, RBAC HTTP `401`/`403` enforcement, cross-user HTTP `404` fail-closed session/document/approval boundaries, ChromaDB metadata filtering, concurrent atomic profile writes, checkpoint resume ownership, and Streamlit account-switch state clearing.
- **Process-Local Guardrail State:** `RateLimiter` and `CircuitBreakerRegistry` reside in single-process memory and reset on restart.
- **Prompt Injection Defense-in-Depth:** Sanitization and untrusted-data framing reduce risk from external snippets and uploaded PDFs, but cannot guarantee total immunity against adversarial prompt content.
