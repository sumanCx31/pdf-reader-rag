
import faiss
import json
import numpy as np

from pathlib import Path

from app.services.embedding_service import generate_embeddings


UPLOAD_DIR = Path("temp_uploads")

TOP_K = 4
MIN_SIMILARITY = 0.95


def search_similar_chunks(
    session_id: str,
    question: str
):

    session_dir = UPLOAD_DIR / session_id

    index_path = session_dir / "index.faiss"
    metadata_path = session_dir / "chunks.json"

    # Check whether vector database exists
    if not index_path.exists() or not metadata_path.exists():
        raise FileNotFoundError(
            "Vector database not found. Index the PDF first."
        )

    # Load FAISS index
    index = faiss.read_index(str(index_path))

    # Load chunk metadata
    with open(metadata_path, "r", encoding="utf-8") as file:
        chunks = json.load(file)

    # Convert question into embedding
    query_embedding = generate_embeddings([question])

    query_embedding = np.asarray(
        query_embedding,
        dtype=np.float32
    )

    # Search the vector database
    scores, indices = index.search(
        query_embedding,
        min(TOP_K, index.ntotal)
    )

    relevant_chunks = []

    # Process search results
    for score, index_position in zip(
        scores[0],
        indices[0]
    ):

        if index_position == -1:
            continue

        # Filter low similarity results
        if score < MIN_SIMILARITY:
            continue

        chunk = chunks[index_position]

        relevant_chunks.append({
            "chunk_id": chunk["chunk_id"],
            "page": chunk["page"],
            "text": chunk["text"],
            "similarity": float(score)
        })

    return relevant_chunks
