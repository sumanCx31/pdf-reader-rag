
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.services.rag_service import answer_question

router = APIRouter()


class ChatRequest(BaseModel):
    question: str = Field(
        min_length=2,
        max_length=2000
    )


@router.post("/chat/{session_id}")
def chat_with_pdf(
    session_id: str,
    request: ChatRequest
):

    try:

        result = answer_question(
            session_id=session_id,
            question=request.question
        )

        return {
            "question": request.question,
            **result
        }

    except FileNotFoundError as error:

        raise HTTPException(
            status_code=404,
            detail=str(error)
        )

    except Exception as error:

        print(f"Chat error: {error}")

        raise HTTPException(
            status_code=500,
            detail="Failed to generate answer"
        )
