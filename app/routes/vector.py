
from fastapi import APIRouter, HTTPException
from app.services.vector_service import create_vector_store

router = APIRouter()


@router.post("/index/{session_id}")
def index_document(session_id: str):

    try:

        result = create_vector_store(session_id)

        return {
            "message": "Vector database created successfully",
            **result
        }

    except FileNotFoundError as error:

        raise HTTPException(
            status_code=404,
            detail=str(error)
        )

    except ValueError as error:

        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    except Exception:

        raise HTTPException(
            status_code=500,
            detail="Failed to create vector database"
        )
