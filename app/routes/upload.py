
from fastapi import APIRouter, UploadFile, File, HTTPException
from pathlib import Path
import uuid
import shutil

router = APIRouter()

UPLOAD_DIR = Path("temp_uploads")
UPLOAD_DIR.mkdir(exist_ok=True)

MAX_FILE_SIZE = 10 * 1024 * 1024  # 10 MB

@router.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):

    # Validate file extension
    if Path(file.filename).suffix.lower() != ".pdf":
        raise HTTPException(
            status_code=400,
            detail="Only PDF files are allowed"
        )

    session_id = str(uuid.uuid4())

    session_dir = UPLOAD_DIR / session_id
    session_dir.mkdir(parents=True)

    file_path = session_dir / "document.pdf"

    try:
        total_size = 0

        with file_path.open("wb") as buffer:

            while chunk := await file.read(1024 * 1024):

                total_size += len(chunk)

                if total_size > MAX_FILE_SIZE:
                    raise HTTPException(
                        status_code=413,
                        detail="PDF must be smaller than 10 MB"
                    )

                buffer.write(chunk)

    except Exception:
        shutil.rmtree(session_dir, ignore_errors=True)
        raise

    finally:
        await file.close()

    return {
        "message": "PDF uploaded successfully",
        "session_id": session_id,
        "filename": file.filename,
        "size": total_size
    }
