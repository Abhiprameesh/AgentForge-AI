import json
import os
import tempfile
import threading

from logging_config import get_logger
from security.audit_logger import redact_sensitive_text


logger = get_logger("profile_memory")
PROFILE_PATH = os.path.join(os.path.dirname(__file__), "user_profile.json")
_PROFILE_LOCK = threading.RLock()


def save_profile(data):
    """Thread-safe atomic JSON write preventing partial/corrupted profile files."""
    with _PROFILE_LOCK:
        target_dir = os.path.dirname(PROFILE_PATH)
        os.makedirs(target_dir, exist_ok=True)
        fd, tmp_path = tempfile.mkstemp(prefix=".profile_", suffix=".tmp", dir=target_dir)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(data, f)
            os.replace(tmp_path, PROFILE_PATH)
        except Exception as exc:
            if os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except Exception:
                    pass
            logger.warning(
                f"Failed saving profile safely: {redact_sensitive_text(exc)}",
                extra={"failure_category": "profile_write_error"},
            )
            raise


def load_profile():
    """Thread-safe profile reader returning {} if missing or unreadable."""
    with _PROFILE_LOCK:
        if not os.path.exists(PROFILE_PATH):
            return {}
        try:
            with open(PROFILE_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as exc:
            logger.warning(
                f"Failed loading profile cleanly: {redact_sensitive_text(exc)}",
                extra={"failure_category": "profile_read_error"},
            )
            return {}
