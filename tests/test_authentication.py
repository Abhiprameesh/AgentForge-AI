"""Offline tests for the provider-neutral OIDC authentication boundary."""

from datetime import datetime, timedelta, timezone
import os
import sys
from types import SimpleNamespace

import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi import FastAPI, HTTPException
from starlette.requests import Request
from unittest.mock import patch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "backend")))

from security.authentication import (
    AuthenticationConfigurationError,
    AuthenticationError,
    AuthenticationService,
    AuthenticationSettings,
    DevelopmentSessionAuthenticator,
    OIDCJwtVerifier,
    get_current_user,
    require_permissions,
)
from security.identity import AuthenticatedUser, SQLiteIdentityRegistry, VerifiedExternalIdentity


class FakeOIDCVerifier:
    def __init__(self, identity):
        self.identity = identity
        self.seen_tokens = []

    def verify(self, token):
        self.seen_tokens.append(token)
        if token != "verified-token":
            raise AuthenticationError("bad token")
        return self.identity


def _oidc_settings(**overrides):
    values = {
        "environment": "test",
        "oidc_issuer": "https://issuer.example.test/tenant",
        "oidc_audience": "agentforge-api",
    }
    values.update(overrides)
    return AuthenticationSettings(**values)


def _request(app, *, authorization="", query=b"user_id=attacker&session_id=chosen&thread_id=chosen"):
    return Request({
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "GET",
        "scheme": "http",
        "path": "/private",
        "raw_path": b"/private",
        "query_string": query,
        "root_path": "",
        "headers": [(b"authorization", authorization.encode("ascii"))] if authorization else [],
        "client": ("testclient", 1234),
        "server": ("testserver", 80),
        "app": app,
    })


def test_identity_registry_maps_verified_issuer_subject_to_stable_opaque_ids(tmp_path):
    registry = SQLiteIdentityRegistry(str(tmp_path / "identities.sqlite3"))
    first = VerifiedExternalIdentity("https://idp.example/", "subject-1")
    same = VerifiedExternalIdentity("https://idp.example/", "subject-1")
    other = VerifiedExternalIdentity("https://idp.example/", "subject-2")
    same_subject_other_issuer = VerifiedExternalIdentity("https://other-idp.example/", "subject-1")

    user_a = registry.get_or_create(first)
    assert user_a == registry.get_or_create(same)
    assert user_a == SQLiteIdentityRegistry(str(tmp_path / "identities.sqlite3")).get_or_create(same)
    user_b = registry.get_or_create(other)
    assert user_a != user_b
    assert registry.get_or_create(same_subject_other_issuer) != user_a
    assert len(user_a) == 36
    assert user_a != first.subject


def test_oidc_jwt_verifier_checks_signature_issuer_audience_expiry_and_permissions():
    private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    verifier = OIDCJwtVerifier(
        _oidc_settings(),
        jwks_client=SimpleNamespace(
            get_signing_key_from_jwt=lambda _token: SimpleNamespace(key=private_key.public_key())
        ),
    )
    now = datetime.now(timezone.utc)
    claims = {
        "iss": "https://issuer.example.test/tenant",
        "sub": "opaque-external-subject",
        "aud": "agentforge-api",
        "iat": now,
        "exp": now + timedelta(minutes=5),
        "scope": "profile:read chat:write",
    }
    token = jwt.encode(claims, private_key, algorithm="RS256", headers={"kid": "offline-test-key"})

    verified = verifier.verify(token)
    assert verified.issuer == claims["iss"]
    assert verified.subject == claims["sub"]
    assert verified.permissions == frozenset({"profile:read", "chat:write"})

    wrong_audience = jwt.encode(
        {**claims, "aud": "different-api"}, private_key, algorithm="RS256", headers={"kid": "offline-test-key"}
    )
    with pytest.raises(AuthenticationError):
        verifier.verify(wrong_audience)

    wrong_issuer = jwt.encode(
        {**claims, "iss": "https://different-issuer.example.test"},
        private_key,
        algorithm="RS256",
        headers={"kid": "offline-test-key"},
    )
    with pytest.raises(AuthenticationError):
        verifier.verify(wrong_issuer)

    expired = jwt.encode(
        {**claims, "exp": now - timedelta(minutes=1)}, private_key,
        algorithm="RS256", headers={"kid": "offline-test-key"},
    )
    with pytest.raises(AuthenticationError):
        verifier.verify(expired)


def test_oidc_discovery_uses_issuer_metadata_and_pins_issuer():
    issuer = "https://issuer.example.test/tenant"
    response = SimpleNamespace(
        json=lambda: {"issuer": issuer, "jwks_uri": "https://keys.example.test/jwks"},
        raise_for_status=lambda: None,
    )
    with patch("security.authentication.requests.get", return_value=response) as get, \
            patch("jwt.PyJWKClient", return_value=object()) as jwks_factory:
        verifier = OIDCJwtVerifier(_oidc_settings())
        assert verifier._get_jwks_client() is not None
        get.assert_called_once_with(
            issuer + "/.well-known/openid-configuration",
            timeout=5.0,
        )
        jwks_factory.assert_called_once_with(
            "https://keys.example.test/jwks",
            timeout=5.0,
            cache_jwk_set=True,
            lifespan=300,
        )

    bad_response = SimpleNamespace(
        json=lambda: {"issuer": "https://attacker.example.test", "jwks_uri": "https://keys.example.test/jwks"},
        raise_for_status=lambda: None,
    )
    with patch("security.authentication.requests.get", return_value=bad_response):
        with pytest.raises(AuthenticationConfigurationError):
            OIDCJwtVerifier(_oidc_settings())._get_jwks_client()


def test_service_normalizes_only_verified_external_identity(tmp_path):
    external = VerifiedExternalIdentity("https://issuer.example.test", "external-123", frozenset({"chat:write"}))
    verifier = FakeOIDCVerifier(external)
    service = AuthenticationService(
        _oidc_settings(),
        identity_registry=SQLiteIdentityRegistry(str(tmp_path / "mapping.sqlite3")),
        oidc_verifier=verifier,
    )

    user = service.authenticate("verified-token")
    assert user.user_id != external.subject
    assert user.auth_method == "oidc"
    assert user.permissions == frozenset({"chat:write"})
    assert verifier.seen_tokens == ["verified-token"]

    with pytest.raises(AuthenticationError):
        service.authenticate("unverified-token")


def test_fastapi_dependency_derives_identity_from_bearer_not_client_identifiers(tmp_path):
    app = FastAPI()
    external = VerifiedExternalIdentity("https://issuer.example.test", "subject-from-token")
    app.state.authentication_service = AuthenticationService(
        _oidc_settings(),
        identity_registry=SQLiteIdentityRegistry(str(tmp_path / "mapping.sqlite3")),
        oidc_verifier=FakeOIDCVerifier(external),
    )
    request = _request(app, authorization="Bearer verified-token")

    user = get_current_user(request)
    assert user.subject == "subject-from-token"
    assert user.user_id != "attacker"
    assert user.user_id != "chosen"


def test_fastapi_dependency_rejects_missing_or_invalid_bearer(tmp_path):
    app = FastAPI()
    app.state.authentication_service = AuthenticationService(
        _oidc_settings(),
        identity_registry=SQLiteIdentityRegistry(str(tmp_path / "mapping.sqlite3")),
        oidc_verifier=FakeOIDCVerifier(VerifiedExternalIdentity("https://issuer.example.test", "subject")),
    )
    with pytest.raises(HTTPException) as missing:
        get_current_user(_request(app))
    assert missing.value.status_code == 401

    with pytest.raises(HTTPException) as invalid:
        get_current_user(_request(app, authorization="Bearer forged"))
    assert invalid.value.status_code == 401


def test_permission_dependency_denies_missing_permissions():
    dependency = require_permissions("documents:read")
    user = AuthenticatedUser(
        user_id="b5e4dd04-236e-4a1a-8d56-fbc11e0f22aa", permissions=frozenset({"chat:write"})
    )
    with pytest.raises(HTTPException) as denied:
        dependency(user)
    assert denied.value.status_code == 403


def test_development_sessions_are_server_signed_unique_and_expiring():
    dev = DevelopmentSessionAuthenticator("d" * 40, ttl_seconds=600)
    token_a, user_a = dev.issue_session()
    token_b, user_b = dev.issue_session()
    assert user_a.user_id != user_b.user_id
    assert dev.verify(token_a).user_id == user_a.user_id
    assert dev.verify(token_b).user_id == user_b.user_id

    with pytest.raises(AuthenticationError):
        dev.verify(token_a[:-1] + ("A" if token_a[-1] != "A" else "B"))

    with patch("security.authentication.time.time", return_value=10**10):
        with pytest.raises(AuthenticationError):
            dev.verify(token_b)


def test_development_session_rejects_non_canonical_base64url_signature_padding_bits():
    alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_"
    dev = DevelopmentSessionAuthenticator("d" * 40, ttl_seconds=600)
    token, _ = dev.issue_session()
    prefix, encoded, signature = token.split(".", 2)
    last_idx = alphabet.index(signature[-1])

    # Flip only the two unused trailing bits of the 43-char SHA-256 base64url signature.
    for bit_mask in (0b000001, 0b000010, 0b000011):
        malleated_sig = signature[:-1] + alphabet[last_idx ^ bit_mask]
        with pytest.raises(AuthenticationError):
            dev.verify(f"{prefix}.{encoded}.{malleated_sig}")

    # Explicit '=' padding must also be rejected deterministically.
    with pytest.raises(AuthenticationError):
        dev.verify(f"{prefix}.{encoded}.{signature}=")

    # Even if an issuer uses a fixed UUID whose last signature char is 'A', flipping to 'B' fails.
    with patch("security.authentication.uuid.uuid4", return_value="00000000-0000-0000-0000-000000000000"):
        fixed_token, _ = dev.issue_session()
    p_fix, e_fix, s_fix = fixed_token.split(".", 2)
    s_last = alphabet.index(s_fix[-1])
    with pytest.raises(AuthenticationError):
        dev.verify(f"{p_fix}.{e_fix}.{s_fix[:-1] + alphabet[s_last ^ 1]}")


def test_development_auth_cannot_be_enabled_in_production_or_by_request():
    with pytest.raises(AuthenticationConfigurationError):
        AuthenticationSettings(
            environment="production",
            oidc_issuer="https://issuer.example.test",
            oidc_audience="agentforge-api",
            dev_auth_enabled=True,
            dev_auth_secret="d" * 40,
        ).validate()

    service = AuthenticationService(
        _oidc_settings(dev_auth_enabled=False),
        identity_registry=SQLiteIdentityRegistry(":memory:"),
        oidc_verifier=FakeOIDCVerifier(VerifiedExternalIdentity("https://issuer.example.test", "subject")),
    )
    with pytest.raises(AuthenticationConfigurationError):
        service.issue_development_session()


def test_authentication_fails_closed_without_provider_or_explicit_dev_mode():
    with pytest.raises(AuthenticationConfigurationError):
        AuthenticationSettings(environment="production").validate()
    with pytest.raises(AuthenticationConfigurationError):
        AuthenticationSettings(environment="development").validate()


def test_development_auth_requires_local_environment_and_strong_server_secret():
    with pytest.raises(AuthenticationConfigurationError):
        AuthenticationSettings(
            environment="staging",
            dev_auth_enabled=True,
            dev_auth_secret="d" * 40,
        ).validate()
    with pytest.raises(AuthenticationConfigurationError):
        AuthenticationSettings(
            environment="development",
            dev_auth_enabled=True,
            dev_auth_secret="too-short",
        ).validate()
