"""Hard isolation boundary for test imports and persistence tests.

The session temp root is established during pytest configuration, before test
modules import application singletons. Each test then gets its own tmp_path.
"""

import os
import shutil
import sys
import tempfile
from pathlib import Path

import pytest


_TEST_STORAGE_ENV = {
    "AGENTFORGE_PROFILE_ROOT": "profiles",
    "AGENTFORGE_OWNERSHIP_DB_PATH": "ownership.sqlite3",
    "AGENTFORGE_IDENTITY_DB_PATH": "identities.sqlite3",
    "AGENTFORGE_CHAT_MEMORY_DB_PATH": "chat_chroma",
    "AGENTFORGE_AGENT_MEMORY_DB_PATH": "agent_chroma",
    "AGENTFORGE_RESEARCH_DB_PATH": "research_chroma",
    "LANGGRAPH_CHECKPOINT_DB_PATH": "checkpoints.sqlite3",
    "HITL_APPROVAL_DB_PATH": "approvals.sqlite3",
    "AGENTFORGE_UPLOAD_ROOT": "uploads",
}


def _apply_test_storage(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    for variable, leaf in _TEST_STORAGE_ENV.items():
        os.environ[variable] = str(root / leaf)
    os.environ["AGENTFORGE_TEST_MODE"] = "1"
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"


def pytest_configure(config):
    # Application modules may initialize at collection time. Keep even those
    # imports outside the repository's persistent data directories.
    root = Path(tempfile.mkdtemp(prefix="agentforge-pytest-session-"))
    config._agentforge_test_storage = root
    _apply_test_storage(root)


def pytest_unconfigure(config):
    root = getattr(config, "_agentforge_test_storage", None)
    if root:
        shutil.rmtree(root, ignore_errors=True)


@pytest.fixture(autouse=True)
def isolate_application_storage(tmp_path, monkeypatch):
    """Redirect all application persistence to this test's private temp tree."""
    root = tmp_path / "agentforge"
    root.mkdir()
    for variable, leaf in _TEST_STORAGE_ENV.items():
        monkeypatch.setenv(variable, str(root / leaf))
    monkeypatch.setenv("AGENTFORGE_TEST_MODE", "1")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")

    repo = Path(__file__).parents[1].resolve()
    protected = {
        (repo / "backend" / "user_profile.json").resolve(),
        (repo / "backend" / "data").resolve(),
        (repo / "backend" / "chroma_db").resolve(),
        (repo / "backend" / "agent_memory_db").resolve(),
        (repo / "backend" / "research_db").resolve(),
        (repo / "backend" / "uploads").resolve(),
    }
    for value in _TEST_STORAGE_ENV:
        configured = Path(os.environ[value]).resolve()
        assert configured not in protected
        assert root.resolve() in configured.parents
    yield
    try:
        chroma_store = sys.modules.get("chroma_store")
        if chroma_store:
            chroma_store.close_clients_under(str(root))
        checkpointing = sys.modules.get("checkpointing")
        if checkpointing:
            checkpointing.checkpoint_manager.close()
        approval_store_module = sys.modules.get("approval.approval_store")
        if approval_store_module:
            approval_store_module.approval_store.close()
        workflow = sys.modules.get("workflow")
        if workflow and hasattr(workflow, "app_workflow"):
            workflow.app_workflow._graph = None
    finally:
        shutil.rmtree(root, ignore_errors=True)

