import json
import shutil
import time
from pathlib import Path

UPLOAD_DIR = Path("temp_uploads")
SESSION_TTL_SECONDS = 30 * 60 
MAX_HISTORY_MESSAGES = 10     


def _session_dir(session_id: str) -> Path:
    return UPLOAD_DIR / session_id


def _meta_path(session_id: str) -> Path:
    return _session_dir(session_id) / "session_meta.json"


def _history_path(session_id: str) -> Path:
    return _session_dir(session_id) / "history.json"


def touch_session(session_id: str) -> None:
    """Update the last-active timestamp for a session."""
    session_dir = _session_dir(session_id)
    if not session_dir.exists():
        raise FileNotFoundError("Session not found or expired.")

    meta_file = _meta_path(session_id)
    now = time.time()
    data = {"created_at": now, "last_active": now}

    if meta_file.exists():
        try:
            existing = json.loads(meta_file.read_text(encoding="utf-8"))
            data["created_at"] = existing.get("created_at", now)
        except json.JSONDecodeError:
            pass

    meta_file.write_text(json.dumps(data), encoding="utf-8")


def is_session_expired(session_id: str) -> bool:
    session_dir = _session_dir(session_id)
    if not session_dir.exists():
        return True

    meta_file = _meta_path(session_id)
    if meta_file.exists():
        try:
            data = json.loads(meta_file.read_text(encoding="utf-8"))
            last_active = data.get("last_active", session_dir.stat().st_mtime)
        except json.JSONDecodeError:
            last_active = session_dir.stat().st_mtime
    else:
        last_active = session_dir.stat().st_mtime

    return (time.time() - last_active) > SESSION_TTL_SECONDS


def get_chat_history(session_id: str) -> list[dict]:
    """Load recent chat messages for a valid session."""
    if is_session_expired(session_id):
        delete_session(session_id)
        raise FileNotFoundError("Session not found or expired.")

    touch_session(session_id)
    history_file = _history_path(session_id)
    if not history_file.exists():
        return []

    try:
        history = json.loads(history_file.read_text(encoding="utf-8"))
        return history[-MAX_HISTORY_MESSAGES:]
    except json.JSONDecodeError:
        return []


def append_chat_turn(session_id: str, question: str, answer: str) -> None:
    """Save a user question and assistant answer to session history."""
    history = get_chat_history(session_id)
    history.extend([
        {"role": "user", "content": question},
        {"role": "assistant", "content": answer},
    ])
    history = history[-MAX_HISTORY_MESSAGES:]
    _history_path(session_id).write_text(
        json.dumps(history, indent=2),
        encoding="utf-8",
    )
    touch_session(session_id)


def delete_session(session_id: str) -> bool:
    """Delete the PDF, FAISS index, chunks, and chat history for a session."""
    session_dir = _session_dir(session_id)
    if not session_dir.exists():
        return False

    shutil.rmtree(session_dir, ignore_errors=True)
    return True


def cleanup_expired_sessions() -> int:
    """Remove all inactive session folders."""
    if not UPLOAD_DIR.exists():
        return 0

    removed = 0
    for item in UPLOAD_DIR.iterdir():
        if item.is_dir() and is_session_expired(item.name):
            shutil.rmtree(item, ignore_errors=True)
            removed += 1
    return removed