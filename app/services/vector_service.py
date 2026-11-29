
import faiss
import json
import numpy as np

from pathlib import Path

from app.services.embedding_service import generate_embeddings
from app.services.chunk_service import create_chunks
from app.services.pdf_service import extract_pdf_text


UPLOAD_DIR = Path("temp_uploads")


def create_vector_store(session_id: str):

    session_dir = UPLOAD_DIR / session_id

    pdf_path = session_dir / "document.pdf"

    if not pdf_path.exists():
        raise FileNotFoundError("PDF not found")

    # 1. Extract PDF text
    result = extract_pdf_text(str(pdf_path))

    # 2. Create text chunks
    chunks = create_chunks(result["extracted_pages"])

    if not chunks:
        raise ValueError("No text chunks generated")

    # 3. Generate embeddings
    texts = [chunk["text"] for chunk in chunks]

    embeddings = generate_embeddings(texts)

    # FAISS requires float32 vectors
    embeddings = np.asarray(
        embeddings,
        dtype=np.float32
    )

    # 4. Create FAISS index
    dimension = embeddings.shape[1]

    index = faiss.IndexFlatIP(dimension)

    # 5. Store embeddings
    index.add(embeddings)

    # 6. Save FAISS index
    index_path = session_dir / "index.faiss"

    faiss.write_index(index, str(index_path))

    # 7. Save chunk metadata
    metadata_path = session_dir / "chunks.json"

    with open(metadata_path, "w", encoding="utf-8") as file:

        json.dump(
            chunks,
            file,
            ensure_ascii=False,
            indent=4
        )

    return {
        "total_chunks": len(chunks),
        "embedding_dimension": dimension,
        "index_path": str(index_path)
    }
