import chromadb
import hashlib
import os

# Persistent ChromaDB client with absolute path
DB_PATH = os.path.join(os.path.dirname(__file__), "chroma_db")
client = chromadb.PersistentClient(path=DB_PATH)

def get_collection():
    return client.get_or_create_collection(name="chat_memory")

# Store memory
def store_memory(text):
    if not text or not str(text).strip():
        return
    try:
        mem_id = hashlib.md5(text.encode("utf-8")).hexdigest()
        get_collection().add(
            documents=[text],
            ids=[mem_id]
        )
    except Exception as e:
        print(f"Warning: store_memory error: {e}")

# Retrieve memory
def retrieve_memory(query):
    if not query or not str(query).strip():
        return []
    try:
        results = get_collection().query(
            query_texts=[str(query)],
            n_results=2
        )
        if results and results.get("documents") and len(results["documents"]) > 0:
            return results["documents"][0]
        return []
    except Exception as e:
        print(f"Warning: retrieve_memory error: {e}")
        return []
