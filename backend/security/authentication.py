"""Provider-neutral OIDC authentication and FastAPI authorization boundary.

No provider is contacted during import or service construction. OIDC discovery
and JWKS retrieval happen only when a bearer token is presented for validation.
"""

from dataclasses import dataclass
import base64
import hashlib
import hmac
import json
import os
import re
import time
import threading
import uuid
from typing import FrozenSet, Optional, Protocol
from urllib.parse import urlparse

import jwt
import requests
from fastapi import Depends, HTTPException, Request, status

from security.identity import (
    AuthenticatedUser,
    IdentityRegistry,
    SQLiteIdentityRegistry,
    VerifiedExternalIdentity,
)
from security.audit_logger import audit_logger


class AuthenticationError(Exception):
    """Invalid, expired, or missing end-user credentials."""


class AuthenticationConfigurationError(Exception):
    """Required identity configuration is absent or unsafe."""


DEFAULT_DEV_PERMISSIONS: FrozenSet[str] = frozenset({
    "chat:write",
    "approvals:read",
    "approvals:decide",
    "memory:reset",
    "documents:write",
    "documents:delete",
})
DEMO_ISSUER = "https://local-demo.agentforge.invalid"
DEMO_PERSONAS: dict[str, tuple[str, str]] = {
    "demo_user_a": ("demo-user-a", "Demo User A"),
    "demo_user_b": ("demo-user-b", "Demo User B"),
}


class ExternalTokenVerifier(Protocol):
    def verify(self, token: str) -> VerifiedExternalIdentity: ...


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _valid_issuer_url(value: str, *, allow_loopback_http: bool) -> bool:
    parsed = urlparse(value)
    if parsed.scheme == "https" and parsed.hostname and not parsed.username and not parsed.password:
        return not parsed.query and not parsed.fragment
    return bool(
        allow_loopback_http
        and parsed.scheme == "http"
        and parsed.hostname in {"localhost", "127.0.0.1", "::1"}
        and not parsed.username
        and not parsed.password
        and not parsed.query
        and not parsed.fragment
    )


@dataclass(frozen=True)
class AuthenticationSettings:
    environment: str
    oidc_issuer: Optional[str] = None
    oidc_audience: Optional[str] = None
    oidc_jwks_url: Optional[str] = None
    dev_auth_enabled: bool = False
    dev_auth_secret: Optional[str] = None
    dev_session_ttl_seconds: int = 3600
    oidc_timeout_seconds: float = 5.0

    @classmethod
    def from_env(cls) -> "AuthenticationSettings":
        return cls(
            environment=(os.getenv("AGENTFORGE_ENV") or "development").strip().lower(),
            oidc_issuer=(os.getenv("OIDC_ISSUER_URL") or "").strip() or None,
            oidc_audience=(os.getenv("OIDC_AUDIENCE") or "").strip() or None,
            oidc_jwks_url=(os.getenv("OIDC_JWKS_URL") or "").strip() or None,
            dev_auth_enabled=_env_bool("AGENTFORGE_DEV_AUTH_ENABLED", False),
            dev_auth_secret=os.getenv("AGENTFORGE_DEV_AUTH_SECRET") or None,
            dev_session_ttl_seconds=int(os.getenv("AGENTFORGE_DEV_SESSION_TTL_SECONDS", "3600")),
            oidc_timeout_seconds=float(os.getenv("OIDC_HTTP_TIMEOUT_SECONDS", "5")),
        )

    @property
    def is_production(self) -> bool:
        return self.environment in {"prod", "production"}

    @property
    def oidc_configured(self) -> bool:
        return bool(self.oidc_issuer and self.oidc_audience)

    def validate(self) -> None:
        if not 0.1 <= float(self.oidc_timeout_seconds) <= 30.0:
            raise AuthenticationConfigurationError("OIDC HTTP timeout must be between 0.1 and 30 seconds.")
        if self.dev_auth_enabled:
            if self.is_production:
                raise AuthenticationConfigurationError(
                    "Development authentication cannot be enabled in production."
                )
            if self.environment not in {"development", "dev", "local", "test"}:
                raise AuthenticationConfigurationError(
                    "Development authentication is allowed only in a local development environment."
                )
            if not self.dev_auth_secret or len(self.dev_auth_secret.encode("utf-8")) < 32:
                raise AuthenticationConfigurationError(
                    "Development authentication requires a secret of at least 32 bytes."
                )
            if not 60 <= self.dev_session_ttl_seconds <= 86400:
                raise AuthenticationConfigurationError(
                    "Development session lifetime must be between 60 and 86400 seconds."
                )

        if self.oidc_issuer:
            allow_loopback_http = not self.is_production
            if not _valid_issuer_url(self.oidc_issuer, allow_loopback_http=allow_loopback_http):
                raise AuthenticationConfigurationError(
                    "OIDC issuer must use HTTPS; HTTP is allowed only for a loopback development issuer."
                )
        if self.oidc_jwks_url:
            allow_loopback_http = not self.is_production
            if not _valid_issuer_url(self.oidc_jwks_url, allow_loopback_http=allow_loopback_http):
                raise AuthenticationConfigurationError(
                    "OIDC JWKS URL must use HTTPS; HTTP is allowed only for loopback development."
                )
        if self.oidc_audience and not self.oidc_issuer:
            raise AuthenticationConfigurationError("OIDC_AUDIENCE requires OIDC_ISSUER_URL.")
        if self.is_production and not self.oidc_configured:
            raise AuthenticationConfigurationError(
                "Production authentication requires explicit OIDC_ISSUER_URL and OIDC_AUDIENCE settings."
            )
        if not self.oidc_configured and not self.dev_auth_enabled:
            raise AuthenticationConfigurationError(
                "Configure OIDC or explicitly enable isolated local development authentication."
            )


class OIDCJwtVerifier:
    """Verify OIDC JWTs using issuer discovery and provider-published JWKS."""

    ALLOWED_ALGORITHMS = ("RS256", "RS384", "RS512", "ES256", "ES384", "ES512")

    def __init__(self, settings: AuthenticationSettings, *, jwks_client=None):
        self.settings = settings
        self._jwks_client = jwks_client
        self._discovery_lock = threading.RLock()

    def _get_jwks_client(self):
        if self._jwks_client is not None:
            return self._jwks_client
        with self._discovery_lock:
            if self._jwks_client is not None:
                return self._jwks_client
            issuer = (self.settings.oidc_issuer or "").rstrip("/")
            if self.settings.oidc_jwks_url:
                jwks_uri = self.settings.oidc_jwks_url
            else:
                discovery_url = issuer + "/.well-known/openid-configuration"
                try:
                    response = requests.get(discovery_url, timeout=self.settings.oidc_timeout_seconds)
                    response.raise_for_status()
                    document = response.json()
                except Exception as exc:
                    raise AuthenticationConfigurationError("OIDC discovery could not be loaded.") from exc
                if document.get("issuer", "").rstrip("/") != issuer:
                    raise AuthenticationConfigurationError("OIDC discovery issuer does not match configuration.")
                jwks_uri = str(document.get("jwks_uri") or "")
            if not _valid_issuer_url(jwks_uri, allow_loopback_http=not self.settings.is_production):
                raise AuthenticationConfigurationError("OIDC metadata contains an invalid JWKS URL.")
            try:
                from jwt import PyJWKClient

                self._jwks_client = PyJWKClient(
                    jwks_uri,
                    timeout=self.settings.oidc_timeout_seconds,
                    cache_jwk_set=True,
                    lifespan=300,
                )
            except Exception as exc:
                raise AuthenticationConfigurationError("OIDC JWKS verifier could not be initialized.") from exc
            return self._jwks_client

    @staticmethod
    def _permissions(claims: dict) -> FrozenSet[str]:
        values = claims.get("permissions") or claims.get("roles") or claims.get("scope") or claims.get("scp") or []
        if isinstance(values, str):
            values = values.split()
        if not isinstance(values, (list, tuple, set)):
            return frozenset()
        return frozenset(str(value).strip() for value in values if str(value).strip())

    def verify(self, token: str) -> VerifiedExternalIdentity:
        try:
            header = jwt.get_unverified_header(token)
            algorithm = str(header.get("alg") or "")
            if algorithm not in self.ALLOWED_ALGORITHMS:
                raise AuthenticationError("OIDC token uses an unsupported signing algorithm.")
            signing_key = self._get_jwks_client().get_signing_key_from_jwt(token).key
            claims = jwt.decode(
                token,
                signing_key,
                algorithms=list(self.ALLOWED_ALGORITHMS),
                issuer=self.settings.oidc_issuer,
                audience=self.settings.oidc_audience,
                options={"require": ["exp", "iat", "iss", "sub", "aud"]},
                leeway=30,
            )
            audiences = claims.get("aud")
            if isinstance(audiences, list) and len(audiences) > 1:
                if claims.get("azp") != self.settings.oidc_audience:
                    raise AuthenticationError("OIDC token authorized party does not match this application.")
            issuer = str(claims.get("iss") or "").strip()
            subject = str(claims.get("sub") or "").strip()
            if not issuer or not subject:
                raise AuthenticationError("OIDC token is missing issuer or subject claims.")
            return VerifiedExternalIdentity(
                issuer=issuer,
                subject=subject,
                permissions=self._permissions(claims),
            )
        except AuthenticationError:
            raise
        except jwt.InvalidTokenError as exc:
            raise AuthenticationError("OIDC bearer token is invalid or expired.") from exc
        except AuthenticationConfigurationError:
            raise
        except Exception as exc:
            raise AuthenticationError("OIDC bearer token could not be verified.") from exc


def _b64url_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _b64url_decode(raw: str) -> bytes:
    if not isinstance(raw, str) or not raw or "=" in raw:
        raise ValueError("Invalid unpadded base64url value.")
    padded = raw + "=" * (-len(raw) % 4)
    decoded = base64.b64decode(padded.encode("ascii"), altchars=b"-_", validate=True)
    if _b64url_encode(decoded) != raw:
        raise ValueError("Non-canonical base64url encoding.")
    return decoded


class DevelopmentSessionAuthenticator:
    """Issue and verify short-lived, server-signed isolated local-dev identities."""

    PREFIX = "dev1"

    def __init__(self, secret: str, *, ttl_seconds: int = 3600):
        if len((secret or "").encode("utf-8")) < 32:
            raise AuthenticationConfigurationError("Development signing secret must be at least 32 bytes.")
        if not 60 <= int(ttl_seconds) <= 86400:
            raise AuthenticationConfigurationError("Development session lifetime is outside the allowed range.")
        self._secret = secret.encode("utf-8")
        self.ttl_seconds = int(ttl_seconds)

    def issue_session(
        self,
        *,
        user_id: Optional[str] = None,
        permissions: Optional[FrozenSet[str]] = None,
    ) -> tuple[str, AuthenticatedUser]:
        now = int(time.time())
        if user_id is None:
            resolved_uid = str(uuid.uuid4())
        else:
            try:
                resolved_uid = str(uuid.UUID(str(user_id)))
            except (ValueError, TypeError, AttributeError) as exc:
                raise AuthenticationError("Invalid development session user identifier.") from exc
        eff_permissions = permissions if permissions is not None else DEFAULT_DEV_PERMISSIONS
        payload = {"sub": resolved_uid, "iat": now, "exp": now + self.ttl_seconds}
        encoded = _b64url_encode(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
        signing_input = f"{self.PREFIX}.{encoded}".encode("ascii")
        signature = _b64url_encode(hmac.new(self._secret, signing_input, hashlib.sha256).digest())
        return f"{self.PREFIX}.{encoded}.{signature}", AuthenticatedUser(
            user_id=resolved_uid,
            permissions=eff_permissions,
            auth_method="development",
        )

    def verify(self, token: str) -> AuthenticatedUser:
        try:
            prefix, encoded, signature = token.split(".", 2)
            if prefix != self.PREFIX:
                raise AuthenticationError("Invalid development session token.")
            signing_input = f"{prefix}.{encoded}".encode("ascii")
            expected = hmac.new(self._secret, signing_input, hashlib.sha256).digest()
            supplied = _b64url_decode(signature)
            if not hmac.compare_digest(expected, supplied):
                raise AuthenticationError("Invalid development session signature.")
            payload = json.loads(_b64url_decode(encoded))
            now = int(time.time())
            user_id = str(payload.get("sub") or "")
            issued = int(payload.get("iat") or 0)
            expires = int(payload.get("exp") or 0)
            if not re.fullmatch(r"[0-9a-fA-F-]{36}", user_id):
                raise AuthenticationError("Invalid development session identity.")
            if issued > now + 30 or expires <= now or expires - issued > self.ttl_seconds:
                raise AuthenticationError("Development session is expired or invalid.")
            return AuthenticatedUser(
                user_id=user_id,
                permissions=DEFAULT_DEV_PERMISSIONS,
                auth_method="development",
            )
        except AuthenticationError:
            raise
        except Exception as exc:
            raise AuthenticationError("Invalid development session token.") from exc


class AuthenticationService:
    def __init__(
        self,
        settings: AuthenticationSettings,
        *,
        identity_registry: IdentityRegistry,
        oidc_verifier: Optional[ExternalTokenVerifier] = None,
    ):
        settings.validate()
        self.settings = settings
        self.identity_registry = identity_registry
        self.oidc_verifier = oidc_verifier or (
            OIDCJwtVerifier(settings) if settings.oidc_configured else None
        )
        self.development_authenticator = (
            DevelopmentSessionAuthenticator(
                settings.dev_auth_secret or "",
                ttl_seconds=settings.dev_session_ttl_seconds,
            )
            if settings.dev_auth_enabled
            else None
        )

    def issue_development_session(self) -> tuple[str, AuthenticatedUser]:
        if self.development_authenticator is None:
            raise AuthenticationConfigurationError("Local development authentication is disabled.")
        return self.development_authenticator.issue_session()

    def issue_demo_session(self, persona: str) -> tuple[str, AuthenticatedUser, str]:
        """
        Issue a server-signed expiring Bearer token for a fixed non-personal demo persona,
        resolved through SQLiteIdentityRegistry. Restricted strictly to AGENTFORGE_ENV=development
        with explicit AGENTFORGE_DEV_AUTH_ENABLED=true and a valid signing secret.
        """
        if self.settings.is_production or self.settings.environment != "development":
            raise AuthenticationConfigurationError(
                "Local demo login is allowed only when AGENTFORGE_ENV=development."
            )
        if not self.settings.dev_auth_enabled or self.development_authenticator is None:
            raise AuthenticationConfigurationError("Local development authentication is disabled.")

        key = str(persona or "").strip().lower()
        if key not in DEMO_PERSONAS:
            raise AuthenticationError("Unknown demo account selection.")
        subject, display_label = DEMO_PERSONAS[key]
        user_id = self.identity_registry.get_or_create(
            VerifiedExternalIdentity(
                issuer=DEMO_ISSUER,
                subject=subject,
                permissions=DEFAULT_DEV_PERMISSIONS,
            )
        )
        token, user = self.development_authenticator.issue_session(
            user_id=user_id,
            permissions=DEFAULT_DEV_PERMISSIONS,
        )
        return token, user, display_label

    def authenticate(self, token: str) -> AuthenticatedUser:
        supplied = str(token or "").strip()
        if not supplied:
            raise AuthenticationError("Bearer authentication is required.")
        if supplied.startswith(DevelopmentSessionAuthenticator.PREFIX + "."):
            if self.development_authenticator is None:
                raise AuthenticationError("Development authentication is disabled.")
            return self.development_authenticator.verify(supplied)
        if self.oidc_verifier is None:
            raise AuthenticationConfigurationError("OIDC authentication is not configured.")
        verified = self.oidc_verifier.verify(supplied)
        user_id = self.identity_registry.get_or_create(verified)
        return AuthenticatedUser(
            user_id=user_id,
            permissions=verified.permissions,
            auth_method="oidc",
            issuer=verified.issuer,
            subject=verified.subject,
        )


def build_authentication_service(
    settings: Optional[AuthenticationSettings] = None,
    *,
    identity_registry: Optional[IdentityRegistry] = None,
    oidc_verifier: Optional[ExternalTokenVerifier] = None,
) -> AuthenticationService:
    return AuthenticationService(
        settings or AuthenticationSettings.from_env(),
        identity_registry=identity_registry or SQLiteIdentityRegistry(),
        oidc_verifier=oidc_verifier,
    )


def _bearer_token(request: Request) -> str:
    raw = request.headers.get("authorization", "")
    scheme, _, token = raw.partition(" ")
    if scheme.lower() != "bearer" or not token.strip():
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Bearer authentication is required.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return token.strip()


def get_current_user(request: Request) -> AuthenticatedUser:
    """FastAPI dependency; identity comes only from a verified bearer credential."""
    service = getattr(request.app.state, "authentication_service", None)
    if service is None:
        try:
            service = build_authentication_service()
        except AuthenticationConfigurationError as exc:
            raise HTTPException(status_code=503, detail="Authentication is not configured.") from exc
        request.app.state.authentication_service = service
    token = _bearer_token(request)
    try:
        user = service.authenticate(token)
        request.state.authenticated_user_id = user.user_id
        request.state.auth_method = user.auth_method
        audit_logger.log_event(
            agent_name="api",
            tool_name="authenticated_request",
            authorization_result="ALLOW",
            execution_status="SUCCESS",
            request_id=str(uuid.uuid4()),
            session_id="authentication",
            user_id=user.user_id,
        )
        return user
    except AuthenticationConfigurationError as exc:
        raise HTTPException(status_code=503, detail="Authentication is not configured.") from exc
    except AuthenticationError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid bearer credentials.",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc


def require_permissions(*permissions: str):
    """Build an authorization dependency that fails closed on absent permissions."""
    required = frozenset(str(permission).strip() for permission in permissions if str(permission).strip())

    def dependency(user: AuthenticatedUser = Depends(get_current_user)) -> AuthenticatedUser:
        if required and not required.issubset(user.permissions):
            audit_logger.log_event(
                agent_name="api",
                tool_name="permission_check",
                authorization_result="DENY",
                execution_status="DENIED",
                request_id=str(uuid.uuid4()),
                session_id="authorization",
                failure_category="insufficient_permissions",
                user_id=user.user_id,
            )
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Insufficient permissions.")
        return user

    return dependency


def require_authenticated_user(user: AuthenticatedUser = Depends(get_current_user)) -> AuthenticatedUser:
    """Named dependency for user-owned endpoints; authentication is mandatory."""
    return user
