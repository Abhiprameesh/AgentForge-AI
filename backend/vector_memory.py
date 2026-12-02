import hashlib
import os
import threading

import chromadb

from logging_config import get_logger
from resilience.retry import RetryConfig, execute_with_retry
from security.audit_logger import redact_sensitive_text


logger = get_logger("vector_memory")

# Persistent ChromaDB client with absolute path
DB_PATH = os.path.join(os.path.dirname(__file__), "chroma_db")
client = chromadb.PersistentClient(path=DB_PATH)
_DB_LOCK = threading.RLock()


def get_collection():
    with _DB_LOCK:
        return client.get_or_create_collection(name="chat_memory")


def store_memory(text):
    if not text or not str(text).strip():
        return
    try:
        mem_id = hashlib.md5(text.encode("utf-8")).hexdigest()
        with _DB_LOCK:
            get_collection().add(
                documents=[text],
                ids=[mem_id]
            )
    except Exception as e:
        logger.warning(
            f"store_memory error: {redact_sensitive_text(e)}",
            extra={"failure_category": "vector_memory_write_error"},
        )


def retrieve_memory(query):
    if not query or not str(query).strip():
        return []

    def _query():
        with _DB_LOCK:
            return get_collection().query(
                query_texts=[str(query)],
                n_results=2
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
    except Exception as e:
        logger.warning(
            f"retrieve_memory error: {redact_sensitive_text(e)}",
            extra={"failure_category": "vector_memory_read_error"},
        )
        return []
