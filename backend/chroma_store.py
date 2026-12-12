"""Lazy, environment-overridable Chroma clients for isolated storage domains."""

import os
import threading
from pathlib import Path

import chromadb


_lock = threading.RLock()
_clients = {}


def get_persistent_client(env_name: str, default_path: str):
    configured = os.getenv(env_name)
    path = os.path.abspath(configured or default_path)
    with _lock:
        client = _clients.get(path)
        if client is None:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            client = chromadb.PersistentClient(path=path)
            _clients[path] = client
        return client


def close_clients_under(root: str) -> None:
    """Close cached test clients rooted below a temporary storage directory."""
    resolved = os.path.abspath(root)
    with _lock:
        selected = [(path, client) for path, client in _clients.items() if os.path.commonpath([resolved, path]) == resolved]
        for path, client in selected:
            _clients.pop(path, None)
            try:
                client._system.stop()
            except Exception:
                pass
