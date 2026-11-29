
from fastapi import APIRouter, HTTPException
from pathlib import Path

from app.services.pdf_service import extract_pdf_text

router = APIRouter()

UPLOAD_DIR = Path("temp_uploads")


@router.get("/extract/{session_id}")
def extract_pdf(session_id: str):

    # Locate uploaded PDF
    file_path = (
        UPLOAD_DIR / session_id / "document.pdf"
    )

    if not file_path.exists():
        raise HTTPException(
            status_code=404,
            detail="PDF not found"
        )

    try:

        result = extract_pdf_text(str(file_path))

        return {
            "message": "PDF text extracted successfully",
            "total_pages": result["total_pages"],
            "extracted_pages": result["extracted_pages"]
        }

    except ValueError as error:

        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    except Exception:

        raise HTTPException(
            status_code=400,
            detail="Unable to process this PDF"
        )
