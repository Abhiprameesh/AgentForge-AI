"""Isolated security & UX tests for Milestone 4C local development authentication."""

import os
from pathlib import Path
import sys
from unittest.mock import patch

from fastapi import HTTPException
import pytest
from starlette.requests import Request

_REPO_ROOT = Path(__file__).resolve().parents[1]
_BACKEND = str(_REPO_ROOT / "backend")
if _BACKEND not in sys.path:
    sys.path.insert(0, _BACKEND)

from security.authentication import (
    AuthenticationConfigurationError,
    AuthenticationError,
    AuthenticationService,
    AuthenticationSettings,
    get_current_user,
    require_permissions,
)
from security.demo_auth import is_demo_login_available, issue_local_demo_session
from security.identity import SQLiteIdentityRegistry, VerifiedExternalIdentity
from security.ownership import RequestOwnershipRegistry


def _dev_settings(**overrides) -> AuthenticationSettings:
    params = {
        "environment": "development",
        "dev_auth_enabled": True,
        "dev_auth_secret": "local-demo-signing-secret-at-least-32-bytes",
        "dev_session_ttl_seconds": 3600,
    }
    params.update(overrides)
    return AuthenticationSettings(**params)


def _asgi_request(app, *, authorization: str | None = None) -> Request:
    headers = [(b"authorization", authorization.encode("ascii"))] if authorization else []
    return Request(
        {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": "/chat",
            "raw_path": b"/chat",
            "query_string": b"",
            "root_path": "",
            "headers": headers,
            "client": ("127.0.0.1", 8501),
            "server": ("127.0.0.1", 8000),
            "app": app,
        }
    )


def test_demo_login_works_with_valid_development_configuration(tmp_path):
    settings = _dev_settings()
    reg = SQLiteIdentityRegistry(str(tmp_path / "identities.sqlite3"))
    assert is_demo_login_available(settings) is True

    token, user, label = issue_local_demo_session(
        "demo_user_a",
        settings=settings,
        identity_registry=reg,
    )
    assert token.startswith("dev1.")
    assert label == "Demo User A"
    assert user.auth_method == "development"

    service = AuthenticationService(settings, identity_registry=reg)
    verified = service.authenticate(token)
    assert verified.user_id == user.user_id

    # Arbitrary client-supplied IDs or non-catalog personas are strictly rejected
    for bogus in ("attacker-id", "00000000-0000-0000-0000-000000000000", "admin"):
        with pytest.raises(AuthenticationError):
            service.issue_demo_session(bogus)


def test_demo_login_rejected_when_disabled(tmp_path):
    disabled = AuthenticationSettings(
        environment="development",
        oidc_issuer="https://idp.example.test",
        oidc_audience="agentforge-api",
        dev_auth_enabled=False,
        dev_auth_secret="local-demo-signing-secret-at-least-32-bytes",
    )
    reg = SQLiteIdentityRegistry(str(tmp_path / "identities.sqlite3"))
    assert is_demo_login_available(disabled) is False

    with pytest.raises(AuthenticationConfigurationError):
        issue_local_demo_session("demo_user_a", settings=disabled, identity_registry=reg)


def test_demo_login_rejected_in_production_and_dev_secret_cannot_override(tmp_path):
    # Production with dev auth enabled fails validation (both without and with OIDC configured)
    for extra in (
        {},
        {"oidc_issuer": "https://idp.example.test", "oidc_audience": "agentforge-api"},
    ):
        prod_bad = AuthenticationSettings(
            environment="production",
            dev_auth_enabled=True,
            dev_auth_secret="local-demo-signing-secret-at-least-32-bytes",
            **extra,
        )
        assert is_demo_login_available(prod_bad) is False
        with pytest.raises(AuthenticationConfigurationError):
            issue_local_demo_session(
                "demo_user_a",
                settings=prod_bad,
                identity_registry=SQLiteIdentityRegistry(str(tmp_path / "id1.sqlite3")),
            )

    # Valid production OIDC config rejects dev tokens even when dev secret is present in env
    prod_oidc = AuthenticationSettings(
        environment="production",
        oidc_issuer="https://idp.example.test",
        oidc_audience="agentforge-api",
        dev_auth_enabled=False,
        dev_auth_secret="local-demo-signing-secret-at-least-32-bytes",
    )
    assert is_demo_login_available(prod_oidc) is False
    prod_service = AuthenticationService(
        prod_oidc,
        identity_registry=SQLiteIdentityRegistry(str(tmp_path / "id2.sqlite3")),
    )
    with pytest.raises(AuthenticationConfigurationError):
        prod_service.issue_demo_session("demo_user_a")

    dev_token, _, _ = issue_local_demo_session(
        "demo_user_a",
        settings=_dev_settings(),
        identity_registry=SQLiteIdentityRegistry(str(tmp_path / "id3.sqlite3")),
    )
    with pytest.raises(AuthenticationError):
        prod_service.authenticate(dev_token)


def test_invalid_development_secrets_and_mismatched_signatures_rejected(tmp_path):
    for bad_secret in ("", "short-secret", "x" * 31):
        weak = AuthenticationSettings(
            environment="development",
            dev_auth_enabled=True,
            dev_auth_secret=bad_secret or None,
        )
        assert is_demo_login_available(weak) is False
        with pytest.raises(AuthenticationConfigurationError):
            issue_local_demo_session(
                "demo_user_a",
                settings=weak,
                identity_registry=SQLiteIdentityRegistry(str(tmp_path / "id_weak.sqlite3")),
            )

    reg = SQLiteIdentityRegistry(str(tmp_path / "id_sig.sqlite3"))
    tok_a, _, _ = issue_local_demo_session(
        "demo_user_a",
        settings=_dev_settings(dev_auth_secret="secret-one-with-at-least-32-characters"),
        identity_registry=reg,
    )
    verifier_service = AuthenticationService(
        _dev_settings(dev_auth_secret="secret-two-with-at-least-32-characters"),
        identity_registry=reg,
    )
    with pytest.raises(AuthenticationError):
        verifier_service.authenticate(tok_a)


def test_expired_demo_tokens_rejected(tmp_path):
    settings = _dev_settings(dev_session_ttl_seconds=120)
    reg = SQLiteIdentityRegistry(str(tmp_path / "identities.sqlite3"))
    service = AuthenticationService(settings, identity_registry=reg)

    with patch("security.authentication.time.time", return_value=1_000_000):
        token, user, _ = service.issue_demo_session("demo_user_a")
    with patch("security.authentication.time.time", return_value=1_000_060):
        assert service.authenticate(token).user_id == user.user_id
    with patch("security.authentication.time.time", return_value=1_000_120):
        with pytest.raises(AuthenticationError):
            service.authenticate(token)


def test_two_demo_users_receive_distinct_stable_identities_without_personal_info(tmp_path):
    settings = _dev_settings()
    reg = SQLiteIdentityRegistry(str(tmp_path / "identities.sqlite3"))

    tok_a1, user_a1, label_a = issue_local_demo_session("demo_user_a", settings=settings, identity_registry=reg)
    tok_a2, user_a2, _ = issue_local_demo_session("demo_user_a", settings=settings, identity_registry=reg)
    tok_b, user_b, label_b = issue_local_demo_session("demo_user_b", settings=settings, identity_registry=reg)

    assert label_a == "Demo User A"
    assert label_b == "Demo User B"
    assert user_a1.user_id == user_a2.user_id
    assert user_a1.user_id != user_b.user_id
    assert tok_a1 != tok_b

    # Non-personal synthetic identity mapping only
    for bad_personal in ("abhinand", "prameesh"):
        assert bad_personal not in label_a.lower()
        assert bad_personal not in label_b.lower()


def test_demo_users_cannot_access_each_others_sessions_memories_or_documents(tmp_path, monkeypatch):
    import chromadb
    from fastapi import FastAPI
    import agent_memory
    from document_store import UserDocumentStore
    from profile_memory import UserProfileStore
    import vector_memory

    settings = _dev_settings()
    reg = SQLiteIdentityRegistry(str(tmp_path / "identities.sqlite3"))
    service = AuthenticationService(settings, identity_registry=reg)
    ownership = RequestOwnershipRegistry(tmp_path / "ownership.sqlite3")
    doc_store = UserDocumentStore(tmp_path / "uploads", ownership=ownership)
    profiles = UserProfileStore(tmp_path / "profiles")

    app = FastAPI()
    app.state.authentication_service = service

    tok_a, _, _ = service.issue_demo_session("demo_user_a")
    tok_b, _, _ = service.issue_demo_session("demo_user_b")
    auth_a = require_permissions("chat:write", "documents:write", "documents:delete")(
        get_current_user(_asgi_request(app, authorization=f"Bearer {tok_a}"))
    )
    auth_b = require_permissions("chat:write", "documents:write", "documents:delete")(
        get_current_user(_asgi_request(app, authorization=f"Bearer {tok_b}"))
    )
    assert auth_a.user_id != auth_b.user_id

    # Profile isolation
    profiles.save(auth_a.user_id, {"career_interest": "User A Robotics"})
    profiles.save(auth_b.user_id, {"career_interest": "User B NLP"})
    assert profiles.load(auth_a.user_id) == {"career_interest": "User A Robotics"}
    assert profiles.load(auth_b.user_id) == {"career_interest": "User B NLP"}

    # Session isolation
    session_a = ownership.establish_session(auth_a.user_id)
    assert ownership.establish_session(auth_a.user_id, session_a) == session_a
    with pytest.raises(HTTPException) as sess_denied:
        ownership.establish_session(auth_b.user_id, session_a)
    assert sess_denied.value.status_code == 404

    # Document isolation
    doc_a = doc_store.save(auth_a.user_id, b"%PDF-1.4\n%user a\n", "user_a_resume.pdf")
    assert Path(doc_store.resolve(auth_a.user_id, doc_a)).is_file()
    with pytest.raises(HTTPException) as doc_denied:
        doc_store.resolve(auth_b.user_id, doc_a)
    assert doc_denied.value.status_code == 404
    with pytest.raises(HTTPException) as del_denied:
        doc_store.delete(auth_b.user_id, doc_a)
    assert del_denied.value.status_code == 404

    # Memory isolation (chat & agent ChromaDB collections in tmp_path)
    class _OfflineEF:
        def __call__(self, input):
            return [[1.0, 0.0, 0.0] for _ in input]

        def embed_query(self, input):
            return [[1.0, 0.0, 0.0] for _ in input]

        @staticmethod
        def name():
            return "demo-offline-ef"

    chat_col = chromadb.PersistentClient(path=str(tmp_path / "chat_chroma")).get_or_create_collection(
        "chat_memory", embedding_function=_OfflineEF()
    )
    agent_col = chromadb.PersistentClient(path=str(tmp_path / "agent_chroma")).get_or_create_collection(
        "agent_memory"
    )
    fake_model = object()
    monkeypatch.setattr(vector_memory, "get_collection", lambda: chat_col)
    monkeypatch.setattr(agent_memory, "get_collection", lambda: agent_col)
    monkeypatch.setattr(agent_memory.embedding_service, "get_model", lambda: fake_model)
    monkeypatch.setattr(agent_memory.embedding_service, "encode", lambda text: [1.0, 0.0, 0.0])

    vector_memory.store_memory("Demo User A confidential goal", user_id=auth_a.user_id)
    vector_memory.store_memory("Demo User B confidential goal", user_id=auth_b.user_id)
    assert vector_memory.retrieve_memory("goal", user_id=auth_a.user_id) == ["Demo User A confidential goal"]
    assert vector_memory.retrieve_memory("goal", user_id=auth_b.user_id) == ["Demo User B confidential goal"]

    agent_memory.store_agent_memory("career", "User A agent secret", user_id=auth_a.user_id)
    assert agent_memory.retrieve_agent_memory("career", "secret", user_id=auth_a.user_id) == ["User A agent secret"]
    assert agent_memory.retrieve_agent_memory("career", "secret", user_id=auth_b.user_id) == []


def test_demo_restart_preserves_identity_and_enforces_token_expiry_and_no_unauth_demo_routes(tmp_path):
    settings = _dev_settings(dev_session_ttl_seconds=300)
    id_db = str(tmp_path / "identities.sqlite3")
    own_db = tmp_path / "ownership.sqlite3"

    svc1 = AuthenticationService(settings, identity_registry=SQLiteIdentityRegistry(id_db))
    own1 = RequestOwnershipRegistry(own_db)

    with patch("security.authentication.time.time", return_value=2_000_000):
        tok_a, user_a, _ = svc1.issue_demo_session("demo_user_a")
    sess_a = own1.establish_session(user_a.user_id)

    # Simulate full backend restart with new instances over the same persistent SQLite stores
    svc2 = AuthenticationService(settings, identity_registry=SQLiteIdentityRegistry(id_db))
    own2 = RequestOwnershipRegistry(own_db)
    with patch("security.authentication.time.time", return_value=2_000_100):
        verified_after_restart = svc2.authenticate(tok_a)
        assert verified_after_restart.user_id == user_a.user_id
        assert own2.establish_session(verified_after_restart.user_id, sess_a) == sess_a
        _, reissued_user_a, _ = svc2.issue_demo_session("demo_user_a")
        assert reissued_user_a.user_id == user_a.user_id

    # Expired token still fails closed after restart
    with patch("security.authentication.time.time", return_value=2_000_301):
        with pytest.raises(AuthenticationError):
            svc2.authenticate(tok_a)

    # Verify backend/main.py introduces zero unauthenticated demo login routes
    import main
    route_paths = {getattr(r, "path", "") for r in main.app.routes}
    assert not any("demo" in p.lower() or "login" in p.lower() or "token" in p.lower() for p in route_paths)


def test_streamlit_frontend_demo_auth_helper_compiles_and_resets_user_state(tmp_path):
    import ast
    from typing import Any, Optional

    app_path = _REPO_ROOT / "frontend" / "app.py"
    source = app_path.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(app_path))
    fn_names = {node.name for node in tree.body if isinstance(node, ast.FunctionDef)}
    assert {
        "_reset_user_scoped_ui_state",
        "_clear_demo_session_state",
        "_verified_bearer_header",
        "render_demo_auth_panel",
    }.issubset(fn_names)

    # Extract and execute only the pure auth helper functions with a mock Streamlit UI
    helper_nodes = [
        node for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name in {
            "_reset_user_scoped_ui_state",
            "_clear_demo_session_state",
            "_verified_bearer_header",
            "render_demo_auth_panel",
        }
    ]
    mod_code = compile(ast.Module(body=helper_nodes, type_ignores=[]), str(app_path), "exec")
    issued_tokens = {
        "demo_user_a": ("dev1.token.usera", type("U", (), {"user_id": "11111111-1111-4111-8111-111111111111"})(), "Demo User A"),
        "demo_user_b": ("dev1.token.userb", type("U", (), {"user_id": "22222222-2222-4222-8222-222222222222"})(), "Demo User B"),
    }
    ns = {
        "Any": Any,
        "Optional": Optional,
        "get_demo_personas": lambda: {"demo_user_a": "Demo User A", "demo_user_b": "Demo User B"},
        "is_demo_login_available": lambda: True,
        "issue_local_demo_session": lambda p: issued_tokens[p],
        "_proxy_bearer_header": lambda: {},
    }
    exec(mod_code, ns)

    class _DummyCol:
        def __init__(self, clicked: bool):
            self._clicked = clicked

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    class _DummySt:
        def __init__(self, selected_persona: str = "demo_user_a", sign_in: bool = False, sign_out: bool = False):
            self._selected = selected_persona
            self._sign_in = sign_in
            self._sign_out = sign_out
            self.captions = []
            self.errors = []
            self.reruns = 0

        def caption(self, msg):
            self.captions.append(msg)

        def subheader(self, msg):
            pass

        def selectbox(self, label, options, format_func=None, key=None):
            return self._selected

        def columns(self, n):
            return _DummyCol(self._sign_in), _DummyCol(self._sign_out)

        def button(self, label, **kw):
            return self._sign_in if "Sign In" in label else self._sign_out

        def error(self, msg):
            self.errors.append(msg)

        def rerun(self):
            self.reruns += 1

    # 1. Sign in as Demo User A clears prior stale state and stores A's token
    session_state = {
        "messages": [{"role": "user", "content": "Prior user secret"}],
        "session_id": "stale-sess",
        "retrieved_chunks": ["stale chunk"],
        "pending_approvals": [{"approval_id": "apr_stale"}],
    }
    st_a = _DummySt(selected_persona="demo_user_a", sign_in=True)
    ns["render_demo_auth_panel"](st_a, session_state, demo_enabled=True, proxy_headers={})
    assert session_state["demo_bearer_token"] == "dev1.token.usera"
    assert session_state["demo_account_label"] == "Demo User A"
    assert session_state["messages"] == []
    assert session_state["session_id"] is None
    assert session_state["retrieved_chunks"] == []
    assert session_state["pending_approvals"] == []
    assert ns["_verified_bearer_header"](session_state, proxy_headers={}, demo_enabled=True) == {
        "Authorization": "Bearer dev1.token.usera"
    }

    # 2. Switching to Demo User B wipes User A's chat/session/approvals and never reuses User A's token
    session_state["messages"] = [{"role": "assistant", "content": "Demo User A private reply"}]
    session_state["session_id"] = "sess-user-a"
    session_state["pending_approvals"] = [{"approval_id": "apr_user_a"}]
    st_b = _DummySt(selected_persona="demo_user_b", sign_in=True)
    ns["render_demo_auth_panel"](st_b, session_state, demo_enabled=True, proxy_headers={})
    assert session_state["demo_bearer_token"] == "dev1.token.userb"
    assert session_state["demo_account_label"] == "Demo User B"
    assert session_state["messages"] == []
    assert session_state["session_id"] is None
    assert session_state["pending_approvals"] == []
    assert ns["_verified_bearer_header"](session_state, proxy_headers={}, demo_enabled=True) == {
        "Authorization": "Bearer dev1.token.userb"
    }

    # 3. Proxy-provided OIDC credentials take precedence over any stored demo bearer token
    assert ns["_verified_bearer_header"](
        session_state,
        proxy_headers={"Authorization": "Bearer oidc-proxy-jwt"},
        demo_enabled=True,
    ) == {"Authorization": "Bearer oidc-proxy-jwt"}
    st_proxy = _DummySt(sign_in=True)
    ns["render_demo_auth_panel"](
        st_proxy,
        session_state,
        proxy_headers={"Authorization": "Bearer oidc-proxy-jwt"},
        demo_enabled=True,
    )
    assert any("hosting OIDC proxy" in c for c in st_proxy.captions)

    # 4. Failed login wipes cached user state & token instead of exposing prior user's session
    session_state["messages"] = [{"role": "user", "content": "cached msg"}]
    session_state["session_id"] = "sess-before-fail"
    st_fail = _DummySt(selected_persona="demo_user_a", sign_in=True)
    ns["render_demo_auth_panel"](
        st_fail,
        session_state,
        demo_enabled=True,
        proxy_headers={},
        issue_fn=lambda _p: (_ for _ in ()).throw(AuthenticationConfigurationError("disabled")),
    )
    assert len(st_fail.errors) == 1
    assert "demo_bearer_token" not in session_state
    assert session_state["messages"] == []
    assert session_state["session_id"] is None

    # 5. Disabled dev auth also clears stale demo state cleanly
    session_state["demo_bearer_token"] = "dev1.stale"
    session_state["messages"] = [{"role": "user", "content": "cached"}]
    st_disabled = _DummySt()
    ns["render_demo_auth_panel"](st_disabled, session_state, demo_enabled=False, proxy_headers={})
    assert "demo_bearer_token" not in session_state
    assert session_state["messages"] == []
    assert any("OIDC Bearer token required" in c for c in st_disabled.captions)


@pytest.mark.http_integration
@pytest.mark.skipif(
    os.getenv("AGENTFORGE_RUN_HTTP_INTEGRATION") != "1",
    reason=(
        "Full ASGI TestClient HTTP integration test is excluded inside restricted Windows sandbox "
        "(AnyIO BlockingPortal/socketpair stalls). Run outside sandbox with: "
        "AGENTFORGE_RUN_HTTP_INTEGRATION=1 .venv/Scripts/python -m pytest -m http_integration -v"
    ),
)
def test_http_integration_demo_auth_session_isolation_and_restart_persistence(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    import main
    from document_store import UserDocumentStore
    from profile_memory import UserProfileStore

    now_box = [3_000_000]
    id_db = str(tmp_path / "identities.sqlite3")
    own_db = tmp_path / "ownership.sqlite3"
    uploads_dir = tmp_path / "uploads"
    profiles_dir = tmp_path / "profiles"

    dev_settings = _dev_settings(dev_session_ttl_seconds=300)

    def _build_runtime():
        reg = SQLiteIdentityRegistry(id_db)
        svc = AuthenticationService(dev_settings, identity_registry=reg)
        own = RequestOwnershipRegistry(own_db)
        docs = UserDocumentStore(uploads_dir, ownership=own)
        return svc, own, docs

    with patch("security.authentication.time.time", side_effect=lambda: now_box[0]):
        svc1, own1, docs1 = _build_runtime()
        tok_a, user_a, _ = svc1.issue_demo_session("demo_user_a")
        tok_b, user_b, _ = svc1.issue_demo_session("demo_user_b")
        assert user_a.user_id != user_b.user_id

        state_box = {"own": own1, "docs": docs1}
        monkeypatch.setattr(main.app.state, "authentication_service", svc1, raising=False)
        monkeypatch.setattr(main.app.state, "request_ownership", own1, raising=False)
        monkeypatch.setattr(main, "get_ownership_registry", lambda app=None: state_box["own"])
        monkeypatch.setattr(main, "get_document_store", lambda: state_box["docs"])

        client = TestClient(main.app)

        # User A creates an HTTP session and uploads a document
        s_a = client.post("/chat", headers={"Authorization": f"Bearer {tok_a}"}, json={"message": ""})
        assert s_a.status_code == 200
        sess_a = s_a.json()["observability"]["session_id"]

        up_a = client.post(
            "/documents",
            headers={"Authorization": f"Bearer {tok_a}"},
            files={"file": ("demo_a.pdf", b"%PDF-1.4\n%demo A\n", "application/pdf")},
        )
        assert up_a.status_code == 200
        doc_a = up_a.json()["document_id"]

        # User B cannot hijack User A's session, delete doc A, or chat with doc A
        assert client.post("/chat", headers={"Authorization": f"Bearer {tok_b}"}, json={"message": "", "session_id": sess_a}).status_code == 404
        assert client.delete(f"/documents/{doc_a}", headers={"Authorization": f"Bearer {tok_b}"}).status_code == 404
        assert client.post("/chat", headers={"Authorization": f"Bearer {tok_b}"}, json={"message": "read", "document_id": doc_a}).status_code == 404

        # Forged dev token is rejected over HTTP (401)
        assert client.post("/chat", headers={"Authorization": "Bearer dev1.forged.sig"}, json={"message": ""}).status_code == 401

        # Profiles persist per demo UUID independently
        prof_store = UserProfileStore(profiles_dir)
        prof_store.save(user_a.user_id, {"career_interest": "Demo A AI Systems"})
        prof_store.save(user_b.user_id, {"career_interest": "Demo B ML Ops"})

        # Simulate backend restart over the same temporary SQLite/upload/profile directories
        now_box[0] = 3_000_100
        svc2, own2, docs2 = _build_runtime()
        main.app.state.authentication_service = svc2
        main.app.state.request_ownership = own2
        state_box["own"] = own2
        state_box["docs"] = docs2

        # Same Demo User A token still works after restart before expiry and accesses own session
        s_a_after = client.post(
            "/chat",
            headers={"Authorization": f"Bearer {tok_a}"},
            json={"message": "", "session_id": sess_a},
        )
        assert s_a_after.status_code == 200
        assert s_a_after.json()["observability"]["session_id"] == sess_a

        # Re-issuing Demo User A after restart maps back to exact same internal user_id and isolated profile
        _, user_a_reissued, _ = svc2.issue_demo_session("demo_user_a")
        assert user_a_reissued.user_id == user_a.user_id
        assert prof_store.load(user_a_reissued.user_id) == {"career_interest": "Demo A AI Systems"}
        assert prof_store.load(user_b.user_id) == {"career_interest": "Demo B ML Ops"}

        # User B still cannot access User A's session or document after restart
        assert client.post("/chat", headers={"Authorization": f"Bearer {tok_b}"}, json={"message": "", "session_id": sess_a}).status_code == 404
        assert client.delete(f"/documents/{doc_a}", headers={"Authorization": f"Bearer {tok_a}"}).status_code == 200

        # Expired token is rejected with HTTP 401 after TTL elapses
        now_box[0] = 3_000_301
        assert client.post("/chat", headers={"Authorization": f"Bearer {tok_a}"}, json={"message": ""}).status_code == 401

        # Production mode rejects dev auth over HTTP and blocks demo session issuance
        prod_settings = AuthenticationSettings(
            environment="production",
            oidc_issuer="https://idp.example.test",
            oidc_audience="agentforge-api",
            dev_auth_enabled=False,
            dev_auth_secret=dev_settings.dev_auth_secret,
        )
        prod_svc = AuthenticationService(prod_settings, identity_registry=SQLiteIdentityRegistry(id_db))
        main.app.state.authentication_service = prod_svc
        with pytest.raises(AuthenticationConfigurationError):
            prod_svc.issue_demo_session("demo_user_a")
        assert client.post("/chat", headers={"Authorization": f"Bearer {tok_a}"}, json={"message": ""}).status_code == 401
