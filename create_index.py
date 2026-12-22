import os
from dotenv import load_dotenv
import chromadb

load_dotenv()

if __name__ == "__main__":
    chroma_dir = os.getenv("CHROMA_DB_DIR", "./chroma_db")
    index_name = os.environ["INDEX_NAME"]

    client = chromadb.PersistentClient(path=chroma_dir)

    existing_collections = [
        c.name if hasattr(c, "name") else c for c in client.list_collections()
    ]

    if index_name in existing_collections:
        print(f"Index '{index_name}' found, deleting...")
        client.delete_collection(name=index_name)

    client.create_collection(
        name=index_name,
        metadata={"hnsw:space": "cosine"},
    )
    print(f"Index '{index_name}' created")