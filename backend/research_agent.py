import hashlib
import os
import sys
import threading
import time
from typing import Any, Dict, List

from pypdf import PdfReader

current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

from embedding_service import embedding_service
from chroma_store import get_persistent_client
from logging_config import get_logger
from observability.tracing import get_current_trace_context
from resilience.exceptions import OperationTimeoutError, RAGRetrievalError
from resilience.retry import RetryConfig, execute_with_retry
from resilience.timeout import get_timeout_config, run_sync_with_timeout
from security.audit_logger import redact_sensitive_text
from security.policy_engine import policy_engine
from security.validators import FilesystemSecurityError, sanitize_untrusted_text
from security.ownership import validate_owner_id


logger = get_logger("research_agent")

# Reuse single shared SentenceTransformer instance (compatibility alias preserved for tests)
embedding_model = None

# Persistent ChromaDB with absolute path & thread-safety lock
DB_PATH = os.path.join(current_dir, "research_db")
_DB_LOCK = threading.RLock()


def get_collection():
    with _DB_LOCK:
        client = get_persistent_client("AGENTFORGE_RESEARCH_DB_PATH", DB_PATH)
        return client.get_or_create_collection(name="research_papers")


def _extract_pdf_sync(safe_path: str) -> str:
    reader = PdfReader(safe_path)
    text = ""
    for page in reader.pages:
        extracted = page.extract_text()
        if extracted:
            text += extracted + "\n"
    return text.strip()


# Extract text from PDF (enforces designated upload workspace containment, PDF checks, and timeout)
def extract_pdf_text(file_path):
    safe_path = policy_engine.validate_file_access(
        file_path,
        operation="extract_pdf_text",
        agent_name="research",
        require_exists=True,
        check_pdf_signature=True,
    )
    timeout_sec = get_timeout_config().pdf_processing_timeout_seconds
    return run_sync_with_timeout(
        _extract_pdf_sync,
        timeout_sec,
        safe_path,
        operation_name="pdf_extract_text",
    )


# Chunk text
def chunk_text(text, chunk_size=500):
    chunks = []
    for i in range(0, len(text), chunk_size):
        chunks.append(text[i:i + chunk_size])
    return chunks


# Store research paper (skips if already ingested; validates path security and timeout)
def store_research_paper(file_path, *, user_id: str):
    owner = validate_owner_id(user_id)
    safe_path = policy_engine.validate_file_access(
        file_path,
        operation="store_research_paper",
        agent_name="research",
        require_exists=True,
        check_pdf_signature=True,
    )

    active_model = embedding_model or embedding_service.get_model()
    if not active_model:
        raise RAGRetrievalError("Embedding model is unavailable for research paper indexing.", retryable=False)

    timeout_sec = get_timeout_config().pdf_processing_timeout_seconds

    def _ingest_sync():
        try:
            with open(safe_path, "rb") as f:
                file_hash = hashlib.sha256(f.read()).hexdigest()
        except Exception:
            file_hash = os.path.basename(safe_path)

        col = get_collection()
        try:
            with _DB_LOCK:
                existing = col.get(ids=[f"{owner}_{file_hash}_0"], where={"owner_id": owner})
            if existing and existing.get("ids") and len(existing["ids"]) > 0:
                return
        except Exception:
            pass

        text = _extract_pdf_sync(safe_path)
        chunks = chunk_text(text)

        for idx, chunk in enumerate(chunks):
            embedding = (
                embedding_service.encode(chunk)
                if active_model is embedding_service.get_model()
                else active_model.encode(chunk).tolist()
            )
            with _DB_LOCK:
                col.add(
                    documents=[chunk],
                    embeddings=[embedding],
                    ids=[f"{owner}_{file_hash}_{idx}"],
                    metadatas=[{"owner_id": owner, "visibility": "private"}],
                )

    run_sync_with_timeout(
        _ingest_sync,
        timeout_sec,
        operation_name="store_research_paper",
    )


def retrieve_research_context_status(query: str, n_results: int = 3, *, user_id: str) -> Dict[str, Any]:
    """
    Retrieve relevant research paper passages while explicitly distinguishing
    empty matches from ChromaDB/embedding/timeout failures.
    """
    owner = validate_owner_id(user_id)
    trace_ctx = get_current_trace_context()
    start = time.perf_counter()

    clean_query = str(query or "").strip()
    if not clean_query:
        return {"status": "empty", "chunks": [], "error": None}

    active_model = embedding_model or embedding_service.get_model()
    if not active_model:
        err_msg = "Research embedding model is unavailable."
        if trace_ctx is not None:
            trace_ctx.rag_status = "unavailable"
            trace_ctx.record_error("rag_retrieval_error", err_msg)
        return {"status": "unavailable", "chunks": [], "error": err_msg}

    rag_timeout = get_timeout_config().rag_timeout_seconds

    def _query_once() -> List[str]:
        if active_model is embedding_service.get_model():
            query_embedding = embedding_service.encode(clean_query)
        else:
            query_embedding = active_model.encode(clean_query).tolist()

        with _DB_LOCK:
            results = get_collection().query(
                query_embeddings=[query_embedding],
                n_results=max(1, min(int(n_results), 10)),
                where={"$or": [{"owner_id": owner}, {"visibility": "shared"}]},
            )
        if results and results.get("documents") and len(results["documents"]) > 0:
            return [
                sanitize_untrusted_text(doc, max_chars=2000)
                for doc in results["documents"][0]
            ]
        return []

    def _exec_with_timeout_and_retry() -> List[str]:
        return execute_with_retry(
            lambda: run_sync_with_timeout(
                _query_once,
                rag_timeout,
                operation_name="chromadb_research_query",
            ),
            operation_name="research_rag_retrieval",
            provider="chromadb",
            config=RetryConfig(max_attempts=2, base_delay_seconds=0.1, max_delay_seconds=0.5, jitter_seconds=0.05),
        )

    if trace_ctx is None:
        try:
            chunks = _exec_with_timeout_and_retry()
            status = "success" if chunks else "empty"
            return {"status": status, "chunks": chunks, "error": None}
        except Exception as e:
            safe_err = redact_sensitive_text(e)
            logger.warning(
                f"retrieve_research_context error: {safe_err}",
                extra={"failure_category": "rag_retrieval_error"},
            )
            return {"status": "error", "chunks": [], "error": safe_err}

    with trace_ctx.observe(
        "research_rag_retrieval",
        as_type="retriever",
        metadata={"top_k": n_results},
    ) as span:
        try:
            chunks = _exec_with_timeout_and_retry()
            duration_ms = round((time.perf_counter() - start) * 1000.0, 2)
            status = "success" if chunks else "empty"
            trace_ctx.rag_duration_ms = duration_ms
            trace_ctx.rag_chunk_count = len(chunks)
            trace_ctx.rag_status = status
            if span is not None:
                try:
                    span.update(
                        metadata={
                            "top_k": n_results,
                            "chunk_count": len(chunks),
                            "retrieval_status": status,
                            "duration_ms": duration_ms,
                        }
                    )
                except Exception:
                    pass
            return {"status": status, "chunks": chunks, "error": None}
        except Exception as e:
            duration_ms = round((time.perf_counter() - start) * 1000.0, 2)
            safe_err = redact_sensitive_text(e)
            trace_ctx.rag_duration_ms = duration_ms
            trace_ctx.rag_chunk_count = 0
            trace_ctx.rag_status = "error"
            trace_ctx.record_error("rag_retrieval_error", safe_err, span=span)
            logger.warning(
                f"retrieve_research_context error: {safe_err}",
                extra={"failure_category": "rag_retrieval_error", "duration_ms": duration_ms},
            )
            return {"status": "error", "chunks": [], "error": safe_err}


# Retrieve relevant chunks (compatible list API with optional raise_on_error)
def retrieve_research_context(query, n_results=3, raise_on_error: bool = False, *, user_id: str):
    outcome = retrieve_research_context_status(query, n_results=n_results, user_id=user_id)
    if outcome["status"] in ("error", "unavailable"):
        if raise_on_error:
            raise RAGRetrievalError(
                outcome.get("error") or "Research retrieval is unavailable.",
                retryable=(outcome["status"] == "error"),
            )
        return []
    return outcome["chunks"]


def delete_user_research_memory(*, user_id: str) -> int:
    owner = validate_owner_id(user_id)
    with _DB_LOCK:
        collection = get_collection()
        result = collection.get(where={"owner_id": owner}, include=["metadatas"])
        ids = list(result.get("ids") or [])
        if ids:
            collection.delete(ids=ids, where={"owner_id": owner})
        return len(ids)
