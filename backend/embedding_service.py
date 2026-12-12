"""
AgentForge AI - Shared Embedding Service
Initializes the SentenceTransformer ('all-MiniLM-L6-v2', 384-dim) once in a
thread-safe singleton and shares it across research RAG and agent memory.
"""

import threading
import os
from typing import Any, List, Optional

from logging_config import get_logger
from security.audit_logger import redact_sensitive_text


logger = get_logger("embedding_service")

DEFAULT_EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"


class SharedEmbeddingService:
    """Thread-safe singleton loader and encoder for SentenceTransformer embeddings."""

    def __init__(self, model_name: str = DEFAULT_EMBEDDING_MODEL_NAME):
        self.model_name = model_name
        self._lock = threading.Lock()
        self._encode_lock = threading.Lock()
        self._model: Optional[Any] = None
        self._initialized: bool = False

    def get_model(self) -> Optional[Any]:
        """Lazily initialize and return the shared SentenceTransformer instance."""
        if self._initialized:
            return self._model

        with self._lock:
            if self._initialized:
                return self._model

            if os.getenv("AGENTFORGE_TEST_MODE", "").strip().lower() in {"1", "true", "yes"}:
                self._model = None
                self._initialized = True
                logger.info("Embedding initialization skipped in isolated test mode.")
                return None

            from sentence_transformers import SentenceTransformer

            try:
                self._model = SentenceTransformer(self.model_name, local_files_only=True)
                logger.info(
                    "Loaded shared embedding model from local cache.",
                    extra={"agent_name": "system"},
                )
            except Exception:
                if (
                    os.getenv("AGENTFORGE_TEST_MODE", "").strip().lower() in {"1", "true", "yes"}
                    or os.getenv("HF_HUB_OFFLINE", "").strip().lower() in {"1", "true", "yes"}
                    or os.getenv("TRANSFORMERS_OFFLINE", "").strip().lower() in {"1", "true", "yes"}
                ):
                    self._model = None
                    self._initialized = True
                    logger.warning(
                        "Embedding model is not available in offline mode; external download fallback is disabled.",
                        extra={"failure_category": "embedding_offline_unavailable"},
                    )
                    return None
                try:
                    self._model = SentenceTransformer(self.model_name)
                    logger.info(
                        "Loaded shared embedding model from HuggingFace hub.",
                        extra={"agent_name": "system"},
                    )
                except Exception as exc:
                    logger.warning(
                        f"Failed to initialize embedding model: {redact_sensitive_text(exc)}",
                        extra={"failure_category": "embedding_init_error"},
                    )
                    self._model = None

            self._initialized = True
            return self._model

    def is_loaded(self) -> bool:
        return self._initialized and self._model is not None

    def encode(self, text: str) -> List[float]:
        """Thread-safely encode text into a dense float vector."""
        model = self.get_model()
        if model is None:
            raise RuntimeError("Embedding model is unavailable.")
        with self._encode_lock:
            vec = model.encode(str(text))
            return vec.tolist() if hasattr(vec, "tolist") else list(vec)


# Global singleton shared across research_agent.py and agent_memory.py
embedding_service = SharedEmbeddingService()
