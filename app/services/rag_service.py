
from app.services.retrieval_service import search_similar_chunks
from app.services.groq_service import generate_response


def answer_question(session_id: str, question: str):

    # 1. Retrieve relevant chunks
    retrieved_chunks = search_similar_chunks(
        session_id=session_id,
        question=question
    )

    # 2. Check whether relevant context exists
    if not retrieved_chunks:

        return {
            "answer": "I couldn't find relevant information in your uploaded PDF.",
            "sources": []
        }

    # 3. Build context
    context = "\n\n".join(
        [
            f"Page {chunk['page']}:\n{chunk['text']}"
            for chunk in retrieved_chunks
        ]
    )

    # 4. Generate answer using Groq
    answer = generate_response(
        question=question,
        context=context
    )

    # 5. Return answer and sources
    sources = [
        {
            "page": chunk["page"],
            "chunk_id": chunk["chunk_id"],
            "similarity": chunk["similarity"]
        }
        for chunk in retrieved_chunks
    ]

    return {
        "answer": answer,
        "sources": sources
    }
