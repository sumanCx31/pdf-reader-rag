import json
from pathlib import Path

import faiss
import numpy as np

from app.services.embedding_service import generate_embeddings

UPLOAD_DIR = Path("temp_uploads")

TOP_K = 4
MIN_SIMILARITY = 0.35


def search_similar_chunks(session_id: str, question: str):
    session_dir = UPLOAD_DIR / session_id

    index_path = session_dir / "index.faiss"
    metadata_path = session_dir / "chunks.json"

    if not index_path.exists() or not metadata_path.exists():
        raise FileNotFoundError(
            "Vector database not found. Index the PDF first."
        )

    index = faiss.read_index(str(index_path))

    with open(metadata_path, "r", encoding="utf-8") as f:
        chunks = json.load(f)

    if index.ntotal == 0 or not chunks:
        return []

    query_embedding = np.asarray(
        generate_embeddings([question]),
        dtype="float32"
    )

    scores, indices = index.search(
        query_embedding,
        min(TOP_K, index.ntotal)
    )

    relevant_chunks = []
    for score, index_position in zip(scores[0], indices[0]):
        if index_position == -1:
            continue

        # Temporarily disabled for debugging:
        # if score < MIN_SIMILARITY:
        #     continue

        chunk = chunks[index_position]
        relevant_chunks.append({
            "chunk_id": chunk["chunk_id"],
            "page": chunk["page"],
            "text": chunk["text"],
            "similarity": float(score)
        })

    return relevant_chunks