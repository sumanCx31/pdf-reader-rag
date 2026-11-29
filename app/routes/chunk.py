
from fastapi import APIRouter, HTTPException
from pathlib import Path

from app.services.pdf_service import extract_pdf_text
from app.services.chunk_service import create_chunks

router = APIRouter()

UPLOAD_DIR = Path("temp_uploads")


@router.get("/chunks/{session_id}")
def get_document_chunks(session_id: str):

    file_path = UPLOAD_DIR / session_id / "document.pdf"

    if not file_path.exists():
        raise HTTPException(
            status_code=404,
            detail="PDF not found"
        )

    try:

        # Extract PDF text
        result = extract_pdf_text(str(file_path))

        # Generate chunks
        chunks = create_chunks(
            result["extracted_pages"]
        )

        return {
            "message": "Text chunking successful",
            "total_chunks": len(chunks),
            "chunks": chunks
        }

    except ValueError as error:

        raise HTTPException(
            status_code=400,
            detail=str(error)
        )
