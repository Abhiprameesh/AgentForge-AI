"""Verified request identity context for application/tool execution code."""

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Iterator, Optional


_authenticated_user_id: ContextVar[Optional[str]] = ContextVar(
    "agentforge_authenticated_user_id", default=None
)


@contextmanager
def authenticated_user_context(user_id: Optional[str]) -> Iterator[None]:
    token = _authenticated_user_id.set(str(user_id) if user_id else None)
    try:
        yield
    finally:
        _authenticated_user_id.reset(token)


def get_authenticated_user_id() -> Optional[str]:
    """Return only the identity explicitly set by a verified backend boundary."""
    return _authenticated_user_id.get()
