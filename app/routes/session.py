from fastapi import APIRouter, HTTPException

from app.services.session_service import delete_session, get_chat_history

router = APIRouter()


@router.get("/session/{session_id}/history")
def read_session_history(session_id: str):
    try:
        history = get_chat_history(session_id)
        return {
            "session_id": session_id,
            "total_messages": len(history),
            "history": history
        }
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))


@router.delete("/session/{session_id}")
def end_session(session_id: str):
    deleted = delete_session(session_id)
    if not deleted:
        raise HTTPException(
            status_code=404,
            detail="Session not found or already deleted."
        )
    return {
        "message": "Session and all associated files deleted successfully.",
        "session_id": session_id
    }