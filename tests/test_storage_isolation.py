"""Cross-user storage tests using only tmp_path and mocked vector collections."""

import os
from pathlib import Path
import sys
from unittest.mock import MagicMock

import pytest
from fastapi import HTTPException

BACKEND = str(Path(__file__).parents[1] / "backend")
if BACKEND not in sys.path:
    sys.path.insert(0, BACKEND)

USER_A = "a1d57e4f-7b49-4308-910f-e7ca6d1079a3"
USER_B = "b2e68f50-8c5a-4419-a21f-f8db7e2180b4"


def test_profiles_are_private_atomic_and_use_an_isolated_sentinel(tmp_path):
    from profile_memory import UserProfileStore

    root = tmp_path / "profiles"
    sentinel = tmp_path / "profile_sentinel.txt"
    sentinel.write_text("test harness sentinel", encoding="utf-8")
    sentinel_before = sentinel.read_bytes()
    store = UserProfileStore(root)
    store.save(USER_A, {"career_interest": "A only"})
    store.save(USER_B, {"career_interest": "B only"})

    assert store.load(USER_A) == {"career_interest": "A only"}
    assert store.load(USER_B) == {"career_interest": "B only"}
    assert store.load("7c48b93f-4502-4bc1-8cf4-8f77b813342e") == {}
    assert store.profile_path(USER_A) != store.profile_path(USER_B)
    assert Path(store.profile_path(USER_A)).parent == root
    assert Path(store.profile_path(USER_A)).resolve() != (Path(BACKEND) / "user_profile.json").resolve()
    with pytest.raises(ValueError):
        store.load("../../user_profile.json")
    assert sentinel.read_bytes() == sentinel_before


def test_session_and_thread_ownership_survive_registry_restart_and_fail_closed(tmp_path):
    from security.ownership import RequestOwnershipRegistry

    db = tmp_path / "ownership.sqlite3"
    first = RequestOwnershipRegistry(db)
    session = first.establish_session(USER_A)
    first.register_thread("thr-persisted", USER_A)

    restarted = RequestOwnershipRegistry(db)
    assert restarted.establish_session(USER_A, session) == session
    restarted.assert_thread_owner("thr-persisted", USER_A)
    with pytest.raises(HTTPException):
        restarted.establish_session(USER_B, session)
    with pytest.raises(HTTPException):
        restarted.assert_thread_owner("thr-persisted", USER_B)
    with pytest.raises(HTTPException):
        restarted.assert_thread_owner("legacy-unowned-thread", USER_A)


def test_checkpoint_thread_ownership_survives_manager_restart(tmp_path):
    from checkpointing import CheckpointManager, ThreadOwnershipError

    db = str(tmp_path / "checkpoints.sqlite3")
    first = CheckpointManager(db)
    first.initialize()
    first.register_thread_owner("thr-checkpoint", USER_A)
    first.close()

    second = CheckpointManager(db)
    second.initialize()
    second.assert_thread_owner("thr-checkpoint", USER_A)
    with pytest.raises(ThreadOwnershipError):
        second.assert_thread_owner("thr-checkpoint", USER_B)
    with pytest.raises(ThreadOwnershipError):
        second.assert_thread_owner("legacy-thread", USER_A)
    second.close()


def test_approval_owner_is_stored_and_decisions_are_owner_bound(tmp_path):
    from datetime import datetime, timedelta, timezone
    from approval.approval_store import SQLiteApprovalStore
    from approval.schemas import ApprovalRequestRecord, ApprovalStatus, RiskLevel
    from approval.exceptions import ApprovalNotFoundError

    store = SQLiteApprovalStore(str(tmp_path / "approvals.sqlite3"))
    now = datetime.now(timezone.utc)
    record = ApprovalRequestRecord(
        approval_id="apr_stage3_owner_001",
        request_id="req-stage3",
        thread_id="thr-stage3-owner",
        action_name="modify_user_profile",
        action_description="Profile change",
        action_arguments={},
        owner_user_id=USER_A,
        requester_id=USER_A,
        created_at=now,
        expires_at=now + timedelta(minutes=5),
        status=ApprovalStatus.PENDING,
        risk_level=RiskLevel.HIGH,
        argument_hash="a" * 64,
        why_required="Test approval",
        sanitized_preview={},
        updated_at=now,
    )
    store.create(record)
    assert store.get(record.approval_id).owner_user_id == USER_A
    with pytest.raises(ApprovalNotFoundError):
        store.transition_pending_decision(
            approval_id=record.approval_id,
            target_status=ApprovalStatus.APPROVED,
            decision_by=USER_B,
            decision_reason=None,
            expected_owner_user_id=USER_B,
        )
    approved = store.transition_pending_decision(
        approval_id=record.approval_id,
        target_status=ApprovalStatus.APPROVED,
        decision_by=USER_A,
        decision_reason=None,
        expected_owner_user_id=USER_A,
    )
    assert approved.status == ApprovalStatus.APPROVED
    store.close()


def test_uploaded_documents_are_server_named_and_owner_checked(tmp_path):
    from document_store import UserDocumentStore
    from security.ownership import RequestOwnershipRegistry

    root = tmp_path / "uploads"
    ownership = RequestOwnershipRegistry(tmp_path / "owners.sqlite3")
    store = UserDocumentStore(root, ownership=ownership)
    document_id = store.save(USER_A, b"%PDF-1.4\nmock", "resume.pdf")
    path = Path(store.resolve(USER_A, document_id))
    assert path.exists()
    assert path.parent.name == USER_A
    with pytest.raises(HTTPException) as denied:
        store.resolve(USER_B, document_id)
    assert denied.value.status_code == 404
    with pytest.raises(HTTPException):
        store.resolve(USER_A, "../../resume.pdf")
    store.delete(USER_A, document_id)
    assert not path.exists()


def test_chroma_user_filters_attach_owner_and_exclude_unowned_records(monkeypatch):
    import vector_memory
    import agent_memory
    import research_agent

    observed = {"writes": [], "queries": []}

    class Collection:
        def upsert(self, **kwargs):
            observed["writes"].append(kwargs)

        def query(self, **kwargs):
            observed["queries"].append(kwargs)
            return {"documents": [["only the requested owner"]]}

    collection = Collection()
    monkeypatch.setattr(vector_memory, "get_collection", lambda: collection)
    vector_memory.store_memory("private A", user_id=USER_A)
    assert observed["writes"][-1]["metadatas"] == [{"owner_id": USER_A}]
    vector_memory.retrieve_memory("query", user_id=USER_B)
    assert observed["queries"][-1]["where"] == {"owner_id": USER_B}
    with pytest.raises(ValueError):
        vector_memory.retrieve_memory("query", user_id="unverified")

    fake_model = MagicMock()
    fake_model.encode.return_value = [0.1, 0.2]
    monkeypatch.setattr(agent_memory.embedding_service, "get_model", lambda: fake_model)
    monkeypatch.setattr(agent_memory.embedding_service, "encode", lambda text: [0.1, 0.2])
    monkeypatch.setattr(agent_memory, "get_collection", lambda: collection)
    agent_memory.store_agent_memory("career", "private A", user_id=USER_A)
    assert observed["writes"][-1]["metadatas"] == [{"agent": "career", "owner_id": USER_A}]
    agent_memory.retrieve_agent_memory("career", "query", user_id=USER_B)
    assert observed["queries"][-1]["where"] == {"$and": [{"agent": "career"}, {"owner_id": USER_B}]}

    monkeypatch.setattr(research_agent, "embedding_model", fake_model)
    monkeypatch.setattr(research_agent.embedding_service, "get_model", lambda: fake_model)
    monkeypatch.setattr(research_agent.embedding_service, "encode", lambda text: [0.1, 0.2])
    monkeypatch.setattr(research_agent, "get_collection", lambda: collection)
    research_agent.retrieve_research_context_status("query", user_id=USER_B)
    assert observed["queries"][-1]["where"] == {"$or": [{"owner_id": USER_B}, {"visibility": "shared"}]}


def test_concurrent_profile_writes_do_not_overwrite_unrelated_users(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from profile_memory import UserProfileStore

    store = UserProfileStore(tmp_path / "profiles")

    def _write_user_a(i: int):
        store.save(USER_A, {"owner": "A", "seq": i, "skills": ["python", "ml"]})

    def _write_user_b(i: int):
        store.save(USER_B, {"owner": "B", "seq": i, "skills": ["rust", "systems"]})

    with ThreadPoolExecutor(max_workers=6) as pool:
        futures = []
        for idx in range(20):
            futures.append(pool.submit(_write_user_a, idx))
            futures.append(pool.submit(_write_user_b, idx))
        for fut in futures:
            fut.result()

    profile_a = store.load(USER_A)
    profile_b = store.load(USER_B)
    assert profile_a["owner"] == "A"
    assert profile_a["skills"] == ["python", "ml"]
    assert profile_b["owner"] == "B"
    assert profile_b["skills"] == ["rust", "systems"]


def test_real_chroma_persistent_isolation_excludes_legacy_and_other_users_and_preserves_shared(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import chromadb
    import chroma_store
    import vector_memory
    import agent_memory
    import research_agent

    class DeterministicEmbedding:
        def __init__(self, values):
            self._values = list(values)

        def tolist(self):
            return list(self._values)

    class DeterministicModel:
        def encode(self, text):
            return DeterministicEmbedding([1.0, 0.0, 0.0])

    class OfflineChromaEmbeddingFunction:
        def __call__(self, input):
            return [[1.0, 0.0, 0.0] for _ in input]

        def embed_query(self, input):
            return [[1.0, 0.0, 0.0] for _ in input]

        @staticmethod
        def name():
            return "offline-test-ef"

    chat_ef = OfflineChromaEmbeddingFunction()
    chat_col = chromadb.PersistentClient(path=str(tmp_path / "chat")).get_or_create_collection(
        "agentforge_memory",
        embedding_function=chat_ef,
    )
    # Re-apply offline embedding mocks after fake_model creation above
    fake_model = DeterministicModel()
    monkeypatch.setattr(agent_memory.embedding_service, "get_model", lambda: fake_model)
    monkeypatch.setattr(agent_memory.embedding_service, "encode", lambda text: [1.0, 0.0, 0.0])
    monkeypatch.setattr(research_agent, "embedding_model", fake_model)
    monkeypatch.setattr(research_agent.embedding_service, "get_model", lambda: fake_model)
    monkeypatch.setattr(research_agent.embedding_service, "encode", lambda text: [1.0, 0.0, 0.0])

    agent_col = chromadb.PersistentClient(path=str(tmp_path / "agent")).get_or_create_collection("agentforge_agent_memory")
    research_col = chromadb.PersistentClient(path=str(tmp_path / "research")).get_or_create_collection("research_papers")

    monkeypatch.setattr(vector_memory, "get_collection", lambda: chat_col)
    monkeypatch.setattr(agent_memory, "get_collection", lambda: agent_col)
    monkeypatch.setattr(research_agent, "get_collection", lambda: research_col)

    # Inject legacy unowned records directly into each Chroma collection
    chat_col.upsert(ids=["legacy-chat"], embeddings=[[1.0, 0.0, 0.0]], documents=["legacy unowned chat"])
    agent_col.upsert(
        ids=["legacy-agent"],
        embeddings=[[1.0, 0.0, 0.0]],
        documents=["legacy unowned agent"],
        metadatas=[{"agent": "career"}],
    )
    research_col.upsert(
        ids=["legacy-research"],
        embeddings=[[1.0, 0.0, 0.0]],
        documents=["legacy unowned research"],
        metadatas=[{"source": "legacy.pdf"}],
    )
    research_col.upsert(
        ids=["shared-research"],
        embeddings=[[1.0, 0.0, 0.0]],
        documents=["shared benchmark corpus baseline"],
        metadatas=[{"source": "public_benchmark.pdf", "visibility": "shared"}],
    )

    # Monkeypatch _extract_pdf_sync for offline PDF text extraction
    monkeypatch.setattr(
        research_agent,
        "_extract_pdf_sync",
        lambda path: "Private paper content belonging strictly to owner",
    )

    vector_memory.store_memory("chat secret A", user_id=USER_A)
    vector_memory.store_memory("chat secret B", user_id=USER_B)
    assert vector_memory.retrieve_memory("chat secret", user_id=USER_A) == ["chat secret A"]
    assert vector_memory.retrieve_memory("chat secret", user_id=USER_B) == ["chat secret B"]

    agent_memory.store_agent_memory("career", "career plan A", user_id=USER_A)
    agent_memory.store_agent_memory("career", "career plan B", user_id=USER_B)
    assert agent_memory.retrieve_agent_memory("career", "career plan", user_id=USER_A) == ["career plan A"]
    assert agent_memory.retrieve_agent_memory("career", "career plan", user_id=USER_B) == ["career plan B"]

    from document_store import UserDocumentStore
    from security.ownership import RequestOwnershipRegistry

    ownership = RequestOwnershipRegistry(tmp_path / "owners.sqlite3")
    doc_store = UserDocumentStore(ownership=ownership)
    paper_doc_id = doc_store.save(USER_A, b"%PDF-1.4\n%fake\n", "paper_a.pdf")
    approved_pdf_path = doc_store.resolve(USER_A, paper_doc_id)
    research_agent.store_research_paper(approved_pdf_path, user_id=USER_A)

    res_a = research_agent.retrieve_research_context_status("paper", n_results=10, user_id=USER_A)
    res_b = research_agent.retrieve_research_context_status("paper", n_results=10, user_id=USER_B)
    docs_a = set(res_a["chunks"])
    docs_b = set(res_b["chunks"])

    assert "Private paper content belonging strictly to owner" in docs_a
    assert "shared benchmark corpus baseline" in docs_a
    assert "legacy unowned research" not in docs_a

    assert "Private paper content belonging strictly to owner" not in docs_b
    assert "shared benchmark corpus baseline" in docs_b
    assert "legacy unowned research" not in docs_b

    # Deleting User A's research memory removes A's private docs while preserving shared docs
    research_agent.delete_user_research_memory(user_id=USER_A)
    res_a_after = research_agent.retrieve_research_context_status("paper", n_results=10, user_id=USER_A)
    assert "Private paper content belonging strictly to owner" not in set(res_a_after["chunks"])
    assert "shared benchmark corpus baseline" in set(res_a_after["chunks"])
    chroma_store.close_clients_under(tmp_path)


def test_cross_user_checkpoint_resume_fails_closed(tmp_path, monkeypatch):
    from langgraph.types import Command
    import workflow
    from checkpointing import CheckpointManager, ThreadOwnershipError

    mgr = CheckpointManager(str(tmp_path / "checkpoints.sqlite3"))
    mgr.initialize()
    mgr.register_thread_owner("thr-resume-owner-b", USER_B)
    monkeypatch.setattr(workflow, "checkpoint_manager", mgr)

    called = False

    class StubGraph:
        def invoke(self, *args, **kwargs):
            nonlocal called
            called = True
            return {"response": "should not run"}

    wf = workflow.CheckpointedWorkflow()
    monkeypatch.setattr(wf, "_compiled_graph", lambda: StubGraph())

    with pytest.raises(ThreadOwnershipError):
        wf.invoke(
            Command(resume={"approval_id": "apr_1", "decision": "APPROVED"}),
            config={"configurable": {"thread_id": "thr-resume-owner-b", "owner_user_id": USER_A}},
        )
    assert called is False
    mgr.close()


def _run_coro_sync(coro):
    """Execute a non-suspending coroutine directly without starting an event loop or Windows socketpair."""
    try:
        coro.send(None)
    except StopIteration as done:
        return done.value
    raise AssertionError("Coroutine unexpectedly suspended; network/event-loop I/O should not run here.")


def _make_asgi_request(app, *, method: str = "GET", path: str = "/", authorization: str | None = None):
    from starlette.requests import Request

    headers = []
    if authorization is not None:
        headers.append((b"authorization", authorization.encode("ascii")))
    return Request(
        {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": method,
            "scheme": "http",
            "path": path,
            "raw_path": path.encode("ascii"),
            "query_string": b"",
            "root_path": "",
            "headers": headers,
            "client": ("testclient", 1234),
            "server": ("testserver", 80),
            "app": app,
        }
    )


def _setup_two_user_api_fixtures(tmp_path, monkeypatch):
    from datetime import datetime, timedelta, timezone
    import main
    from approval.approval_store import SQLiteApprovalStore
    from approval.approval_manager import ApprovalManager
    from approval.approval_policy import ApprovalPolicyEngine
    from approval.schemas import ApprovalRequestRecord, ApprovalStatus, RiskLevel
    from checkpointing import CheckpointManager
    from document_store import UserDocumentStore
    from security.authentication import (
        AuthenticationError,
        AuthenticationService,
        AuthenticationSettings,
    )
    from security.identity import SQLiteIdentityRegistry, VerifiedExternalIdentity
    from security.ownership import RequestOwnershipRegistry

    ownership = RequestOwnershipRegistry(tmp_path / "ownership.sqlite3")
    doc_store = UserDocumentStore(tmp_path / "uploads", ownership=ownership)
    approval_store = SQLiteApprovalStore(str(tmp_path / "approvals.sqlite3"))
    mgr = ApprovalManager(store=approval_store, policy=ApprovalPolicyEngine())
    identity_registry = SQLiteIdentityRegistry(str(tmp_path / "identities.sqlite3"))
    checkpoint_mgr = CheckpointManager(str(tmp_path / "checkpoints.sqlite3"))
    checkpoint_mgr.initialize()

    class TwoUserOIDCVerifier:
        def verify(self, token: str) -> VerifiedExternalIdentity:
            if token == "token-a":
                return VerifiedExternalIdentity(
                    issuer="https://idp.example.test",
                    subject="sub-a",
                    permissions=frozenset(
                        {
                            "chat:write",
                            "documents:write",
                            "documents:delete",
                            "approvals:read",
                            "approvals:decide",
                            "memory:reset",
                        }
                    ),
                )
            if token == "token-b":
                return VerifiedExternalIdentity(
                    issuer="https://idp.example.test",
                    subject="sub-b",
                    permissions=frozenset(
                        {
                            "chat:write",
                            "documents:write",
                            "documents:delete",
                            "approvals:read",
                            "approvals:decide",
                            "memory:reset",
                        }
                    ),
                )
            if token == "token-limited":
                return VerifiedExternalIdentity(
                    issuer="https://idp.example.test",
                    subject="sub-limited",
                    permissions=frozenset({"chat:write"}),
                )
            raise AuthenticationError("Invalid bearer token.")

    auth_service = AuthenticationService(
        settings=AuthenticationSettings(
            environment="test",
            oidc_issuer="https://idp.example.test",
            oidc_audience="agentforge-api",
        ),
        identity_registry=identity_registry,
        oidc_verifier=TwoUserOIDCVerifier(),
    )
    user_a_id = auth_service.authenticate("token-a").user_id
    user_b_id = auth_service.authenticate("token-b").user_id
    assert user_a_id != user_b_id

    ownership.register_thread("thr-http-a", user_a_id)
    checkpoint_mgr.register_thread_owner("thr-http-a", user_a_id)
    now = datetime.now(timezone.utc)
    approval_store.create(
        ApprovalRequestRecord(
            approval_id="apr_http_owner_a",
            request_id="req-http-1",
            thread_id="thr-http-a",
            action_name="modify_user_profile",
            action_description="Update profile",
            action_arguments={"career_interest": "AI Safety"},
            owner_user_id=user_a_id,
            requester_id=user_a_id,
            created_at=now,
            expires_at=now + timedelta(minutes=10),
            status=ApprovalStatus.PENDING,
            risk_level=RiskLevel.HIGH,
            argument_hash="b" * 64,
            why_required="Cross-user API test",
            sanitized_preview={},
            updated_at=now,
        )
    )

    monkeypatch.setattr(main, "get_ownership_registry", lambda app=None: ownership)
    monkeypatch.setattr(main, "get_document_store", lambda: doc_store)
    monkeypatch.setattr(main, "approval_manager", mgr)
    monkeypatch.setattr(main, "checkpoint_manager", checkpoint_mgr)
    monkeypatch.setattr(main.app.state, "request_ownership", ownership, raising=False)
    monkeypatch.setattr(main.app.state, "authentication_service", auth_service, raising=False)

    return main, ownership, approval_store, checkpoint_mgr


def test_fastapi_cross_user_routes_fail_closed_with_verified_bearer_tokens(tmp_path, monkeypatch):
    """
    Exercise real FastAPI authentication, permission dependencies, ownership registries,
    and route handlers in-process without starting AnyIO/ProactorEventLoop socketpair().
    For full ASGI/HTTP wire integration, run the separate `@pytest.mark.http_integration`
    test outside the restricted Windows sandbox.
    """
    from approval.schemas import ApprovalStatus
    from security.authentication import get_current_user, require_permissions

    main, ownership, approval_store, checkpoint_mgr = _setup_two_user_api_fixtures(tmp_path, monkeypatch)

    class _AsyncUpload:
        def __init__(self, filename: str, payload: bytes):
            self.filename = filename
            self._payload = payload

        async def read(self, size: int = -1) -> bytes:
            return self._payload if size < 0 else self._payload[:size]

    try:
        # 1. Missing and invalid bearer tokens are rejected (401) by real get_current_user
        req_missing = _make_asgi_request(main.app, method="GET", path="/approvals/pending")
        with pytest.raises(HTTPException) as exc_missing:
            get_current_user(req_missing)
        assert exc_missing.value.status_code == 401

        req_invalid = _make_asgi_request(
            main.app,
            method="GET",
            path="/approvals/pending",
            authorization="Bearer forged-or-expired-token",
        )
        with pytest.raises(HTTPException) as exc_invalid:
            get_current_user(req_invalid)
        assert exc_invalid.value.status_code == 401

        # 2. Valid identity without required permission is rejected (403) by real require_permissions
        req_limited = _make_asgi_request(
            main.app,
            method="GET",
            path="/approvals/pending",
            authorization="Bearer token-limited",
        )
        limited_user = get_current_user(req_limited)
        assert limited_user.user_id
        for perm in ("approvals:read", "approvals:decide", "documents:delete"):
            with pytest.raises(HTTPException) as exc_perm:
                require_permissions(perm)(user=limited_user)
            assert exc_perm.value.status_code == 403

        # Resolve verified User A and User B via real get_current_user + require_permissions
        req_a = _make_asgi_request(main.app, method="POST", path="/chat", authorization="Bearer token-a")
        req_b = _make_asgi_request(main.app, method="POST", path="/chat", authorization="Bearer token-b")
        user_a = require_permissions("chat:write", "documents:write", "documents:delete", "approvals:read", "approvals:decide")(
            user=get_current_user(req_a)
        )
        user_b = require_permissions("chat:write", "documents:write", "documents:delete", "approvals:read", "approvals:decide")(
            user=get_current_user(req_b)
        )
        assert user_a.user_id != user_b.user_id

        # 3. Session ownership via real chat route & ownership registry
        session_a = ownership.establish_session(user_a.user_id)
        own_session_res = _run_coro_sync(
            main.chat(
                main.UserInput(message="", session_id=session_a),
                request=req_a,
                user=user_a,
            )
        )
        assert own_session_res["audio_status"] == "skipped"

        with pytest.raises(HTTPException) as cross_session:
            _run_coro_sync(
                main.chat(
                    main.UserInput(message="", session_id=session_a),
                    request=req_b,
                    user=user_b,
                )
            )
        assert cross_session.value.status_code == 404

        with pytest.raises(HTTPException) as unknown_session:
            _run_coro_sync(
                main.chat(
                    main.UserInput(message="", session_id="nonexistent-session-id"),
                    request=req_a,
                    user=user_a,
                )
            )
        assert unknown_session.value.status_code == 404

        # 4. Document ownership via real upload, delete, and chat routes
        uploaded = _run_coro_sync(
            main.upload_document_endpoint(
                file=_AsyncUpload("secret_a.pdf", b"%PDF-1.4\n%user A content\n"),
                user=user_a,
            )
        )
        doc_id = uploaded["document_id"]

        with pytest.raises(HTTPException) as del_b:
            _run_coro_sync(main.delete_document_endpoint(doc_id, user=user_b))
        assert del_b.value.status_code == 404

        with pytest.raises(HTTPException) as chat_b:
            _run_coro_sync(
                main.chat(
                    main.UserInput(message="summarize", document_id=doc_id),
                    request=req_b,
                    user=user_b,
                )
            )
        assert chat_b.value.status_code == 404

        with pytest.raises(HTTPException) as unknown_doc:
            _run_coro_sync(main.delete_document_endpoint("00000000-0000-0000-0000-000000000000", user=user_a))
        assert unknown_doc.value.status_code == 404

        # 5. Approval ownership via real pending list, get, approve, and reject routes
        pend_a = _run_coro_sync(
            main.list_pending_approvals_endpoint(request=req_a, thread_id="thr-http-a", user=user_a)
        )
        assert pend_a.count == 1 and pend_a.approvals[0].approval_id == "apr_http_owner_a"

        own_apr = _run_coro_sync(
            main.get_approval_endpoint("apr_http_owner_a", request=req_a, user=user_a)
        )
        assert own_apr.approval_id == "apr_http_owner_a"

        pend_b = _run_coro_sync(
            main.list_pending_approvals_endpoint(request=req_b, thread_id=None, user=user_b)
        )
        assert pend_b.count == 0

        with pytest.raises(HTTPException) as pend_b_thr:
            _run_coro_sync(main.list_pending_approvals_endpoint(request=req_b, thread_id="thr-http-a", user=user_b))
        assert pend_b_thr.value.status_code == 404

        with pytest.raises(HTTPException) as get_b:
            _run_coro_sync(main.get_approval_endpoint("apr_http_owner_a", request=req_b, user=user_b))
        assert get_b.value.status_code == 404

        with pytest.raises(HTTPException) as app_b:
            _run_coro_sync(
                main.approve_action_endpoint("apr_http_owner_a", request=req_b, decision_body=None, user=user_b)
            )
        assert app_b.value.status_code == 404

        with pytest.raises(HTTPException) as rej_b:
            _run_coro_sync(
                main.reject_action_endpoint("apr_http_owner_a", request=req_b, decision_body=None, user=user_b)
            )
        assert rej_b.value.status_code == 404

        # Approval state remains PENDING after User B's denied attempts
        assert approval_store.get("apr_http_owner_a").status == ApprovalStatus.PENDING

        # Unknown approval and unowned thread fail closed
        with pytest.raises(HTTPException) as unknown_apr:
            _run_coro_sync(main.get_approval_endpoint("apr_does_not_exist", request=req_a, user=user_a))
        assert unknown_apr.value.status_code == 404

        with pytest.raises(HTTPException) as unknown_thr:
            _run_coro_sync(main.list_pending_approvals_endpoint(request=req_a, thread_id="thr_does_not_exist", user=user_a))
        assert unknown_thr.value.status_code == 404

        # Owner can delete their own uploaded document cleanly
        del_a = _run_coro_sync(main.delete_document_endpoint(doc_id, user=user_a))
        assert del_a == {"status": "deleted", "document_id": doc_id}
    finally:
        checkpoint_mgr.close()
        approval_store.close()


@pytest.mark.http_integration
@pytest.mark.skipif(
    os.getenv("AGENTFORGE_RUN_HTTP_INTEGRATION") != "1",
    reason=(
        "Full ASGI TestClient HTTP integration test is excluded inside restricted Windows sandbox "
        "(AnyIO BlockingPortal/socketpair stalls). Run outside sandbox with: "
        "AGENTFORGE_RUN_HTTP_INTEGRATION=1 .venv/Scripts/python -m pytest -m http_integration -v"
    ),
)
def test_fastapi_http_integration_cross_user_isolation(tmp_path, monkeypatch):
    """Full TestClient HTTP integration test intended for execution outside the Windows sandbox."""
    from fastapi.testclient import TestClient

    main, ownership, approval_store, checkpoint_mgr = _setup_two_user_api_fixtures(tmp_path, monkeypatch)
    try:
        client = TestClient(main.app)
        assert client.get("/approvals/pending").status_code == 401
        assert client.get("/approvals/pending", headers={"Authorization": "Bearer bad"}).status_code == 401
        assert client.get("/approvals/pending", headers={"Authorization": "Bearer token-limited"}).status_code == 403

        # HTTP session isolation: server creates and binds sessions per verified owner
        sess_a_create = client.post("/chat", headers={"Authorization": "Bearer token-a"}, json={"message": ""})
        assert sess_a_create.status_code == 200
        session_a = sess_a_create.json()["observability"]["session_id"]
        assert session_a

        sess_a_reuse = client.post(
            "/chat",
            headers={"Authorization": "Bearer token-a"},
            json={"message": "", "session_id": session_a},
        )
        assert sess_a_reuse.status_code == 200
        assert sess_a_reuse.json()["observability"]["session_id"] == session_a

        sess_b_create = client.post("/chat", headers={"Authorization": "Bearer token-b"}, json={"message": ""})
        assert sess_b_create.status_code == 200
        session_b = sess_b_create.json()["observability"]["session_id"]
        assert session_b and session_b != session_a

        # Cross-user, unknown, and client-forged session IDs fail closed over HTTP (404)
        assert client.post(
            "/chat",
            headers={"Authorization": "Bearer token-b"},
            json={"message": "", "session_id": session_a},
        ).status_code == 404
        assert client.post(
            "/chat",
            headers={"Authorization": "Bearer token-a"},
            json={"message": "", "session_id": "unknown-session-id"},
        ).status_code == 404
        assert client.post(
            "/chat",
            headers={"Authorization": "Bearer token-a"},
            json={"message": "", "session_id": "client-forged-session-123"},
        ).status_code == 404
        with pytest.raises(HTTPException) as forged_not_owned:
            ownership.establish_session(
                main.app.state.authentication_service.authenticate("token-a").user_id,
                "client-forged-session-123",
            )
        assert forged_not_owned.value.status_code == 404

        up = client.post(
            "/documents",
            headers={"Authorization": "Bearer token-a"},
            files={"file": ("secret_a.pdf", b"%PDF-1.4\n%user A content\n", "application/pdf")},
        )
        assert up.status_code == 200
        doc_id = up.json()["document_id"]

        assert client.delete(f"/documents/{doc_id}", headers={"Authorization": "Bearer token-b"}).status_code == 404
        chat_b_resp = client.post("/chat", headers={"Authorization": "Bearer token-b"}, json={"message": "summarize", "document_id": doc_id})
        assert chat_b_resp.status_code == 404
        assert client.get("/approvals/pending", headers={"Authorization": "Bearer token-a"}).json()["count"] == 1
        assert client.get("/approvals/pending", headers={"Authorization": "Bearer token-b"}).json()["count"] == 0
        assert client.get("/approvals/apr_http_owner_a", headers={"Authorization": "Bearer token-b"}).status_code == 404
        assert client.post("/approvals/apr_http_owner_a/approve", headers={"Authorization": "Bearer token-b"}).status_code == 404
        assert client.post("/approvals/apr_http_owner_a/reject", headers={"Authorization": "Bearer token-b"}).status_code == 404
        assert client.delete(f"/documents/{doc_id}", headers={"Authorization": "Bearer token-a"}).status_code == 200
    finally:
        checkpoint_mgr.close()
        approval_store.close()


def test_chat_propagates_http_exception_on_cross_user_and_missing_document(tmp_path, monkeypatch):
    from security.authentication import get_current_user

    main, _, approval_store, checkpoint_mgr = _setup_two_user_api_fixtures(tmp_path, monkeypatch)

    try:
        req_a = _make_asgi_request(main.app, method="POST", path="/chat", authorization="Bearer token-a")
        req_b = _make_asgi_request(main.app, method="POST", path="/chat", authorization="Bearer token-b")
        user_a = get_current_user(req_a)
        user_b = get_current_user(req_b)

        doc_id = main.get_document_store().save(user_a.user_id, b"%PDF-1.4\n%private\n", "private.pdf")

        # Cross-user document reference in chat() propagates HTTPException(404), never HTTP 200 JSON.
        with pytest.raises(HTTPException) as cross_user:
            _run_coro_sync(
                main.chat(
                    main.UserInput(message="summarize", document_id=doc_id),
                    request=req_b,
                    user=user_b,
                )
            )
        assert cross_user.value.status_code == 404

        # Nonexistent document reference also propagates HTTPException(404).
        with pytest.raises(HTTPException) as missing_doc:
            _run_coro_sync(
                main.chat(
                    main.UserInput(message="summarize", document_id="00000000-0000-0000-0000-000000000000"),
                    request=req_a,
                    user=user_a,
                )
            )
        assert missing_doc.value.status_code == 404
    finally:
        checkpoint_mgr.close()
        approval_store.close()


def test_delete_document_record_closes_sqlite_connection_via_context_manager(tmp_path, monkeypatch):
    import sqlite3
    from security.ownership import RequestOwnershipRegistry

    db_path = tmp_path / "ownership.sqlite3"
    registry = RequestOwnershipRegistry(db_path)
    registry.register_document("doc-1", USER_A, f"{USER_A}/doc-1.pdf", "doc-1.pdf")

    opened_connections = []
    orig_connect = registry._connect

    def _tracked_connect():
        conn = orig_connect()
        opened_connections.append(conn)
        return conn

    monkeypatch.setattr(registry, "_connect", _tracked_connect)

    # Denied cross-user delete rolls back and closes the SQLite connection.
    with pytest.raises(HTTPException) as denied:
        registry.delete_document_record("doc-1", USER_B)
    assert denied.value.status_code == 404
    assert len(opened_connections) == 1
    with pytest.raises(sqlite3.ProgrammingError):
        opened_connections[-1].execute("SELECT 1")

    # Successful owner delete commits and closes the SQLite connection.
    storage_name = registry.delete_document_record("doc-1", USER_A)
    assert storage_name == f"{USER_A}/doc-1.pdf"
    assert len(opened_connections) == 2
    with pytest.raises(sqlite3.ProgrammingError):
        opened_connections[-1].execute("SELECT 1")
    with pytest.raises(HTTPException) as gone:
        registry.resolve_document("doc-1", USER_A)
    assert gone.value.status_code == 404
