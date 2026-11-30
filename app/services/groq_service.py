
import os
from groq import Groq
from dotenv import load_dotenv

load_dotenv()

client = Groq(
    api_key=os.getenv("GROQ_API_KEY")
)


def generate_response(question: str, context: str):

    response = client.chat.completions.create(
        model=os.getenv("GROQ_MODEL"),

        messages=[
            {
                "role": "system",
                "content": """
                You are an intelligent PDF assistant.

                Answer the user's question using ONLY
                the document context provided.

                Rules:
                1. Do not invent facts.
                2. If the answer is not in the context,
                   clearly say it was not found in the PDF.
                3. Give clear and understandable answers.
                4. Use the context to support your answer.
                5. If appropriate, mention the page number
                   of the information.
                """
            },
            {
                "role": "user",
                "content": f"""
                Document Context:
                {context}

                Question:
                {question}
                """
            }
        ],

        temperature=0.2
    )

    return response.choices[0].message.content
