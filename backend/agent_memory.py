"""User-scoped agent memories; unowned legacy vectors are never retrieved."""

import hashlib
import os
import threading

from chroma_store import get_persistent_client
from embedding_service import embedding_service
from logging_config import get_logger
from resilience.retry import RetryConfig, execute_with_retry
from security.audit_logger import redact_sensitive_text
from security.ownership import validate_owner_id


logger = get_logger("agent_memory")
# Compatibility alias shared with research_agent; kept None in test/lazy mode until initialized.
embedding_model = None
DB_PATH = os.path.join(os.path.dirname(__file__), "agent_memory_db")
_DB_LOCK = threading.RLock()


def get_collection():
    with _DB_LOCK:
        return get_persistent_client("AGENTFORGE_AGENT_MEMORY_DB_PATH", DB_PATH).get_or_create_collection(name="agent_memory")


def store_agent_memory(agent_type, text, *, user_id: str):
    owner = validate_owner_id(user_id)
    model = embedding_service.get_model()
    if not model or not text or not str(text).strip():
        return
    try:
        embedding = embedding_service.encode(str(text))
        mem_id = hashlib.sha256(f"{owner}:{agent_type}:{text}".encode("utf-8")).hexdigest()
        with _DB_LOCK:
            get_collection().upsert(
                documents=[str(text)],
                embeddings=[embedding],
                metadatas=[{"agent": str(agent_type), "owner_id": owner}],
                ids=[mem_id],
            )
    except Exception as exc:
        logger.warning(
            "store_agent_memory error: %s",
            redact_sensitive_text(exc),
            extra={"agent_name": agent_type, "failure_category": "agent_memory_write_error"},
        )


def retrieve_agent_memory(agent_type, query, n_results=3, *, user_id: str):
    owner = validate_owner_id(user_id)
    model = embedding_service.get_model()
    if not model or not query or not str(query).strip():
        return []

    def _query():
        query_embedding = embedding_service.encode(str(query))
        with _DB_LOCK:
            return get_collection().query(
                query_embeddings=[query_embedding],
                n_results=n_results,
                where={"$and": [{"agent": str(agent_type)}, {"owner_id": owner}]},
            )

    try:
        results = execute_with_retry(
            _query,
            operation_name="chromadb_agent_memory_read",
            provider="chromadb",
            config=RetryConfig(max_attempts=2, base_delay_seconds=0.1, max_delay_seconds=0.5, jitter_seconds=0.05),
        )
        if results and results.get("documents") and len(results["documents"]) > 0:
            return results["documents"][0]
        return []
    except Exception as exc:
        logger.warning(
            "retrieve_agent_memory error: %s",
            redact_sensitive_text(exc),
            extra={"agent_name": agent_type, "failure_category": "agent_memory_read_error"},
        )
        return []


def delete_user_agent_memory(*, user_id: str) -> int:
    owner = validate_owner_id(user_id)
    with _DB_LOCK:
        collection = get_collection()
        result = collection.get(where={"owner_id": owner}, include=["metadatas"])
        ids = list(result.get("ids") or [])
        if ids:
            collection.delete(ids=ids, where={"owner_id": owner})
        return len(ids)
