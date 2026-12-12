"""User-scoped atomic profile storage.

The legacy ``user_profile.json`` is intentionally never opened or migrated.
Profiles written by this module live in a separate per-user root.
"""

import json
import os
import tempfile
import threading
import uuid
from pathlib import Path

from logging_config import get_logger
from security.audit_logger import redact_sensitive_text


logger = get_logger("profile_memory")
_LOCKS: dict[str, threading.RLock] = {}
_LOCKS_GUARD = threading.Lock()


def get_profile_root() -> str:
    configured = os.getenv("AGENTFORGE_PROFILE_ROOT")
    root = configured or os.path.join(os.path.dirname(__file__), "user_profiles")
    return os.path.abspath(root)


def _validated_user_id(user_id: str) -> str:
    try:
        parsed = uuid.UUID(str(user_id))
    except (ValueError, TypeError, AttributeError) as exc:
        raise ValueError("A verified internal user ID is required for profile access.") from exc
    canonical = str(parsed)
    if canonical != str(user_id).lower():
        raise ValueError("Invalid internal user ID.")
    return canonical


def _lock_for(user_id: str) -> threading.RLock:
    with _LOCKS_GUARD:
        return _LOCKS.setdefault(user_id, threading.RLock())


class UserProfileStore:
    def __init__(self, root: str | os.PathLike[str]):
        self.root = os.path.abspath(os.fspath(root))

    def profile_path(self, user_id: str) -> str:
        owner = _validated_user_id(user_id)
        candidate = os.path.abspath(os.path.join(self.root, owner + ".json"))
        if os.path.commonpath([self.root, candidate]) != self.root:
            raise ValueError("Profile path escaped the configured profile root.")
        return candidate

    def load(self, user_id: str) -> dict:
        path = self.profile_path(user_id)
        with _lock_for(user_id):
            try:
                with open(path, "r", encoding="utf-8") as stream:
                    value = json.load(stream)
                return value if isinstance(value, dict) else {}
            except FileNotFoundError:
                return {}
            except Exception as exc:
                logger.warning(
                    "Failed loading user profile safely: %s",
                    redact_sensitive_text(exc),
                    extra={"failure_category": "profile_read_error"},
                )
                return {}

    def save(self, user_id: str, data: dict) -> None:
        if not isinstance(data, dict):
            raise ValueError("Profile data must be an object.")
        path = self.profile_path(user_id)
        os.makedirs(self.root, exist_ok=True)
        with _lock_for(user_id):
            fd, temp_path = tempfile.mkstemp(prefix=".profile_", suffix=".tmp", dir=self.root)
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as stream:
                    json.dump(data, stream, ensure_ascii=False)
                    stream.flush()
                    os.fsync(stream.fileno())
                os.replace(temp_path, path)
            except Exception as exc:
                try:
                    os.unlink(temp_path)
                except OSError:
                    pass
                logger.warning(
                    "Failed saving user profile safely: %s",
                    redact_sensitive_text(exc),
                    extra={"failure_category": "profile_write_error"},
                )
                raise


def load_profile(user_id: str) -> dict:
    return UserProfileStore(get_profile_root()).load(user_id)


def save_profile(data: dict, user_id: str) -> None:
    UserProfileStore(get_profile_root()).save(user_id, data)
