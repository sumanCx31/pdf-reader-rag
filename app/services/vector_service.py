
from pathlib import Path
import chromadb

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

    # 4. Create ChromaDB directory
    chroma_dir = session_dir / "chroma_db"

    client = chromadb.PersistentClient(
        path=str(chroma_dir)
    )

    # 5. Create collection
    collection = client.get_or_create_collection(
        name="document_chunks",
        metadata={"hnsw:space": "cosine"}
    )

    # 6. Store embeddings and metadata
    collection.add(
        ids=[str(chunk["chunk_id"]) for chunk in chunks],
        embeddings=embeddings.tolist(),
        documents=texts,
        metadatas=[
            {
                "chunk_id": str(chunk["chunk_id"]),
                "page": int(chunk["page"])
            }
            for chunk in chunks
        ]
    )

    return {
        "total_chunks": len(chunks),
        "embedding_dimension": int(embeddings.shape[1]),
        "database_path": str(chroma_dir)
    }
