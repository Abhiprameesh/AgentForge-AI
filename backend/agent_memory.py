import chromadb
from sentence_transformers import SentenceTransformer
import hashlib
import os

DB_PATH = os.path.join(os.path.dirname(__file__), "agent_memory_db")
client = chromadb.PersistentClient(path=DB_PATH)

def get_collection():
    return client.get_or_create_collection(name="agent_memory")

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
        print(f"Warning: Failed to load agent memory embedding model: {e}")
        embedding_model = None


def store_agent_memory(agent_type, text):
    if not embedding_model or not text or not str(text).strip():
        return
    try:
        embedding = embedding_model.encode(str(text)).tolist()
        mem_id = hashlib.md5(str(text).encode("utf-8")).hexdigest()

        get_collection().add(
            documents=[str(text)],
            embeddings=[embedding],
            metadatas=[{"agent": agent_type}],
            ids=[mem_id]
        )
    except Exception as e:
        print(f"Warning: store_agent_memory error: {e}")


def retrieve_agent_memory(agent_type, query, n_results=3):
    if not embedding_model or not query or not str(query).strip():
        return []
    try:
        query_embedding = embedding_model.encode(str(query)).tolist()

        results = get_collection().query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            where={"agent": agent_type}
        )

        if results and results.get("documents") and len(results["documents"]) > 0:
            return results["documents"][0]
        return []
    except Exception as e:
        print(f"Warning: retrieve_agent_memory error: {e}")
        return []
