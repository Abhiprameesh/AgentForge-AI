import os
import hashlib
from pypdf import PdfReader
import chromadb
from sentence_transformers import SentenceTransformer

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
        print(f"Warning: Failed to load embedding model: {e}")
        embedding_model = None

# Persistent ChromaDB with absolute path
DB_PATH = os.path.join(os.path.dirname(__file__), "research_db")
client = chromadb.PersistentClient(path=DB_PATH)

def get_collection():
    return client.get_or_create_collection(name="research_papers")

# Extract text from PDF
def extract_pdf_text(file_path):
    if not file_path or not os.path.exists(file_path):
        return ""
    reader = PdfReader(file_path)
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

# Store research paper (skips if already ingested)
def store_research_paper(file_path):
    if not embedding_model:
        return

    # Calculate file hash to prevent re-embedding on every chat message
    try:
        with open(file_path, "rb") as f:
            file_hash = hashlib.md5(f.read()).hexdigest()
    except Exception:
        file_hash = os.path.basename(file_path)

    col = get_collection()

    # Check if already indexed
    try:
        existing = col.get(ids=[f"{file_hash}_0"])
        if existing and existing.get("ids") and len(existing["ids"]) > 0:
            return
    except Exception:
        pass

    text = extract_pdf_text(file_path)
    chunks = chunk_text(text)

    for idx, chunk in enumerate(chunks):
        embedding = embedding_model.encode(chunk).tolist()
        col.add(
            documents=[chunk],
            embeddings=[embedding],
            ids=[f"{file_hash}_{idx}"]
        )

# Retrieve relevant chunks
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
            return results["documents"][0]
        return []
    except Exception as e:
        print(f"Warning: retrieve_research_context error: {e}")
        return []
