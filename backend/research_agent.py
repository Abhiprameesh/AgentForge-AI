import hashlib
import os
import sys

import chromadb
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

from security.audit_logger import redact_sensitive_text
from security.policy_engine import policy_engine
from security.validators import FilesystemSecurityError, sanitize_untrusted_text

# Embedding model with offline fallback
try:
    embedding_model = SentenceTransformer(
        "all-MiniLM-L6-v2",
        local_files_only=True
    )
except Exception:
    try:
        embedding_model = SentenceTransformer(
            "all-MiniLM-L6-v2"
        )
    except Exception as e:
        print(f"Warning: Failed to load embedding model: {redact_sensitive_text(e)}", file=sys.stderr)
        embedding_model = None

# Persistent ChromaDB with absolute path
DB_PATH = os.path.join(current_dir, "research_db")
client = chromadb.PersistentClient(path=DB_PATH)


def get_collection():
    return client.get_or_create_collection(name="research_papers")


# Extract text from PDF (enforces designated upload workspace containment and PDF checks)
def extract_pdf_text(file_path):
    safe_path = policy_engine.validate_file_access(
        file_path,
        operation="extract_pdf_text",
        agent_name="research",
        require_exists=True,
        check_pdf_signature=True,
    )
    reader = PdfReader(safe_path)
    text = ""
    for page in reader.pages:
        extracted = page.extract_text()
        if extracted:
            text += extracted + "\n"
    return text.strip()


# Chunk text
def chunk_text(text, chunk_size=500):
    chunks = []
    for i in range(0, len(text), chunk_size):
        chunks.append(text[i:i + chunk_size])
    return chunks


# Store research paper (skips if already ingested; validates path security first)
def store_research_paper(file_path):
    safe_path = policy_engine.validate_file_access(
        file_path,
        operation="store_research_paper",
        agent_name="research",
        require_exists=True,
        check_pdf_signature=True,
    )

    if not embedding_model:
        return

    # Calculate file hash to prevent re-embedding on every chat message
    try:
        with open(safe_path, "rb") as f:
            file_hash = hashlib.md5(f.read()).hexdigest()
    except Exception:
        file_hash = os.path.basename(safe_path)

    col = get_collection()

    # Check if already indexed
    try:
        existing = col.get(ids=[f"{file_hash}_0"])
        if existing and existing.get("ids") and len(existing["ids"]) > 0:
            return
    except Exception:
        pass

    text = extract_pdf_text(safe_path)
    chunks = chunk_text(text)

    for idx, chunk in enumerate(chunks):
        embedding = embedding_model.encode(chunk).tolist()
        col.add(
            documents=[chunk],
            embeddings=[embedding],
            ids=[f"{file_hash}_{idx}"]
        )


# Retrieve relevant chunks (sanitized as untrusted reference passages)
def retrieve_research_context(query, n_results=3):
    if not embedding_model or not query or not str(query).strip():
        return []
    try:
        query_embedding = embedding_model.encode(str(query)).tolist()
        results = get_collection().query(
            query_embeddings=[query_embedding],
            n_results=max(1, min(int(n_results), 10))
        )
        if results and results.get("documents") and len(results["documents"]) > 0:
            return [
                sanitize_untrusted_text(doc, max_chars=2000)
                for doc in results["documents"][0]
            ]
        return []
    except Exception as e:
        print(f"Warning: retrieve_research_context error: {redact_sensitive_text(e)}", file=sys.stderr)
        return []
