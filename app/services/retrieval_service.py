
from pathlib import Path
import chromadb

from app.services.embedding_service import generate_embeddings

UPLOAD_DIR = Path("temp_uploads")

TOP_K = 4
COLLECTION_NAME = "document_chunks"


def search_similar_chunks(session_id: str, question: str):

    session_dir = UPLOAD_DIR / session_id
    chroma_dir = session_dir / "chroma_db"

    if not chroma_dir.exists():
        raise FileNotFoundError(
            "Vector database not found. Index the PDF first."
        )

    client = chromadb.PersistentClient(
        path=str(chroma_dir)
    )

    collection = client.get_collection(
        name=COLLECTION_NAME
    )

    total_chunks = collection.count()

    if total_chunks == 0:
        return []

    query_embedding = generate_embeddings([question])

    results = collection.query(
        query_embeddings=query_embedding.tolist(),
        n_results=min(TOP_K, total_chunks),
        include=["documents", "metadatas", "distances"]
    )

    relevant_chunks = []

    for document, metadata, distance in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0]
    ):

        similarity = 1 - distance

        relevant_chunks.append({
            "chunk_id": metadata["chunk_id"],
            "page": metadata["page"],
            "text": document,
            "similarity": float(similarity)
        })

    return relevant_chunks
