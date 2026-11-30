from app.services.groq_service import generate_response
from app.services.retrieval_service import search_similar_chunks
from app.services.session_service import append_chat_turn, get_chat_history


def answer_question(session_id: str, question: str):
    # 1. Load chat history (also validates session & refreshes activity timer)
    history = get_chat_history(session_id)

    # 2. Enrich short follow-up queries with the previous user question for better retrieval
    search_query = question
    if history and len(question.split()) <= 6:
        last_user_msgs = [m["content"] for m in history if m["role"] == "user"]
        if last_user_msgs:
            search_query = f"{last_user_msgs[-1]} {question}"

    # 3. Retrieve relevant chunks
    retrieved_chunks = search_similar_chunks(
        session_id=session_id,
        question=search_query
    )

    if not retrieved_chunks:
        fallback = "I couldn't find relevant information in your uploaded PDF."
        append_chat_turn(session_id, question, fallback)
        return {
            "answer": fallback,
            "sources": []
        }

    # 4. Build context & generate answer
    context = "\n\n".join(
        [f"Page {chunk['page']}:\n{chunk['text']}" for chunk in retrieved_chunks]
    )
    answer = generate_response(
        question=question,
        context=context,
        history=history
    )

    # 5. Save turn to history
    append_chat_turn(session_id, question, answer)

    sources = [
        {
            "page": chunk["page"],
            "chunk_id": chunk["chunk_id"],
            "similarity": round(chunk["similarity"], 3)
        }
        for chunk in retrieved_chunks
    ]

    return {
        "answer": answer,
        "sources": sources
    }