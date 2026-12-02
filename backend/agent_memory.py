import hashlib
import os
import threading

import chromadb

from embedding_service import embedding_service
from logging_config import get_logger
from resilience.retry import RetryConfig, execute_with_retry
from security.audit_logger import redact_sensitive_text


logger = get_logger("agent_memory")

DB_PATH = os.path.join(os.path.dirname(__file__), "agent_memory_db")
client = chromadb.PersistentClient(path=DB_PATH)
_DB_LOCK = threading.RLock()

# Reuse the single shared SentenceTransformer instance across modules
embedding_model = embedding_service.get_model()


def get_collection():
    with _DB_LOCK:
        return client.get_or_create_collection(name="agent_memory")


def store_agent_memory(agent_type, text):
    model = embedding_model or embedding_service.get_model()
    if not model or not text or not str(text).strip():
        return
    try:
        embedding = embedding_service.encode(str(text)) if model is embedding_service.get_model() else model.encode(str(text)).tolist()
        mem_id = hashlib.md5(str(text).encode("utf-8")).hexdigest()

        with _DB_LOCK:
            get_collection().add(
                documents=[str(text)],
                embeddings=[embedding],
                metadatas=[{"agent": agent_type}],
                ids=[mem_id]
            )
    except Exception as e:
        logger.warning(
            f"store_agent_memory error: {redact_sensitive_text(e)}",
            extra={"agent_name": agent_type, "failure_category": "agent_memory_write_error"},
        )


def retrieve_agent_memory(agent_type, query, n_results=3):
    model = embedding_model or embedding_service.get_model()
    if not model or not query or not str(query).strip():
        return []

    def _query():
        query_embedding = embedding_service.encode(str(query)) if model is embedding_service.get_model() else model.encode(str(query)).tolist()
        with _DB_LOCK:
            return get_collection().query(
                query_embeddings=[query_embedding],
                n_results=n_results,
                where={"agent": agent_type}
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
    except Exception as e:
        logger.warning(
            f"retrieve_agent_memory error: {redact_sensitive_text(e)}",
            extra={"agent_name": agent_type, "failure_category": "agent_memory_read_error"},
        )
        return []
