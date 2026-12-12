"""Owner-filtered chat memory in the existing Chroma collection.

Legacy records without ``owner_id`` remain untouched and are excluded from all
user retrievals. Collection names and files are never reset or recreated here.
"""

import hashlib
import os
import threading

from chroma_store import get_persistent_client
from logging_config import get_logger
from resilience.retry import RetryConfig, execute_with_retry
from security.audit_logger import redact_sensitive_text
from security.ownership import validate_owner_id


logger = get_logger("vector_memory")
DB_PATH = os.path.join(os.path.dirname(__file__), "chroma_db")
_DB_LOCK = threading.RLock()


def get_collection():
    with _DB_LOCK:
        return get_persistent_client("AGENTFORGE_CHAT_MEMORY_DB_PATH", DB_PATH).get_or_create_collection(name="chat_memory")


def store_memory(text, *, user_id: str):
    owner = validate_owner_id(user_id)
    if not text or not str(text).strip():
        return
    try:
        stable = f"{owner}:{text}"
        mem_id = hashlib.sha256(stable.encode("utf-8")).hexdigest()
        with _DB_LOCK:
            get_collection().upsert(
                documents=[str(text)],
                ids=[mem_id],
                metadatas=[{"owner_id": owner}],
            )
    except Exception as exc:
        logger.warning(
            "store_memory error: %s",
            redact_sensitive_text(exc),
            extra={"failure_category": "vector_memory_write_error"},
        )


def retrieve_memory(query, *, user_id: str):
    owner = validate_owner_id(user_id)
    if not query or not str(query).strip():
        return []

    def _query():
        with _DB_LOCK:
            return get_collection().query(
                query_texts=[str(query)],
                n_results=2,
                where={"owner_id": owner},
            )

    try:
        results = execute_with_retry(
            _query,
            operation_name="chromadb_chat_memory_read",
            provider="chromadb",
            config=RetryConfig(max_attempts=2, base_delay_seconds=0.1, max_delay_seconds=0.5, jitter_seconds=0.05),
        )
        if results and results.get("documents") and len(results["documents"]) > 0:
            return results["documents"][0]
        return []
    except Exception as exc:
        logger.warning(
            "retrieve_memory error: %s",
            redact_sensitive_text(exc),
            extra={"failure_category": "vector_memory_read_error"},
        )
        return []


def delete_user_memory(*, user_id: str) -> int:
    owner = validate_owner_id(user_id)
    with _DB_LOCK:
        collection = get_collection()
        result = collection.get(where={"owner_id": owner}, include=["metadatas"])
        ids = list(result.get("ids") or [])
        if ids:
            collection.delete(ids=ids, where={"owner_id": owner})
        return len(ids)
