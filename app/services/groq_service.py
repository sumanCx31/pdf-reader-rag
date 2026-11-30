import os
from dotenv import load_dotenv
from groq import Groq

load_dotenv()

client = Groq(api_key=os.getenv("GROQ_API_KEY") or "openai/gpt-oss-20b")

SYSTEM_PROMPT = """You are an intelligent PDF assistant.
Answer the user's question using ONLY the provided document context and prior conversation history.

Rules:
1. Do not invent facts outside the document context.
2. Use conversation history to resolve follow-up questions (e.g., "it", "that", "tell me more").
3. If the answer is not in the document context, clearly state that it was not found in the uploaded PDF.
4. Cite page numbers when referencing information."""


def generate_response(
    question: str,
    context: str,
    history: list[dict] | None = None
) -> str:
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    if history:
        messages.extend(history)

    messages.append({
        "role": "user",
        "content": (
            f"Document Context:\n{context}\n\n"
            f"Question: {question}"
        )
    })

    response = client.chat.completions.create(
        model=os.getenv("GROQ_MODEL"),
        messages=messages,
    )
    return response.choices[0].message.content