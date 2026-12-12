"""Server-side local development demo login helper (strictly dev-only)."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Dict

from dotenv import load_dotenv

_BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

from security.authentication import (  # noqa: E402
    AuthenticationConfigurationError,
    AuthenticationSettings,
    DEMO_PERSONAS,
    build_authentication_service,
)
from security.identity import AuthenticatedUser, IdentityRegistry  # noqa: E402


def _maybe_load_backend_env() -> None:
    if os.getenv("AGENTFORGE_TEST_MODE", "").strip().lower() in {"1", "true", "yes"}:
        return
    env_file = _BACKEND_DIR / ".env"
    if env_file.is_file():
        load_dotenv(env_file, override=False)


def get_demo_personas() -> Dict[str, str]:
    """Return selectable non-personal demo persona keys mapped to display labels."""
    return {key: label for key, (_, label) in DEMO_PERSONAS.items()}


def is_demo_login_available(settings: AuthenticationSettings | None = None) -> bool:
    """Return True only when local development demo login is validly configured."""
    if settings is None:
        _maybe_load_backend_env()
        settings = AuthenticationSettings.from_env()
    if settings.is_production or settings.environment != "development":
        return False
    if not settings.dev_auth_enabled:
        return False
    try:
        settings.validate()
    except AuthenticationConfigurationError:
        return False
    return True


def issue_local_demo_session(
    persona: str,
    *,
    settings: AuthenticationSettings | None = None,
    identity_registry: IdentityRegistry | None = None,
) -> tuple[str, AuthenticatedUser, str]:
    """Resolve a demo persona via SQLiteIdentityRegistry and sign a Bearer dev token."""
    if settings is None:
        _maybe_load_backend_env()
        settings = AuthenticationSettings.from_env()
    service = build_authentication_service(
        settings=settings,
        identity_registry=identity_registry,
    )
    return service.issue_demo_session(persona)


def main() -> int:
    parser = argparse.ArgumentParser(description="Issue a local development Bearer token for AgentForge demos.")
    parser.add_argument("--account", choices=sorted(DEMO_PERSONAS.keys()), default="demo_user_a")
    args = parser.parse_args()
    token, user, label = issue_local_demo_session(args.account)
    print(f"Account: {label}")
    print(f"Internal User ID prefix: {user.user_id[:8]}...")
    print(f"Bearer Token: {token}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
