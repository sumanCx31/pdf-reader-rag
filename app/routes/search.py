
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.services.retrieval_service import search_similar_chunks

router = APIRouter()


class SearchRequest(BaseModel):
    question: str = Field(
        min_length=2,
        max_length=2000
    )


@router.post("/search/{session_id}")
def search_document(
    session_id: str,
    request: SearchRequest
):

    try:

        chunks = search_similar_chunks(
            session_id=session_id,
            question=request.question
        )

        return {
            "question": request.question,
            "total_results": len(chunks),
            "results": chunks
        }

    except FileNotFoundError as error:

        raise HTTPException(
            status_code=404,
            detail=str(error)
        )

    except Exception:

        raise HTTPException(
            status_code=500,
            detail="Semantic search failed"
        )
