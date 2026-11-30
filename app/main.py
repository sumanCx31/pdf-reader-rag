from fastapi import FastAPI

from app.routes.upload import router as upload_router
from app.routes.pdf import router as pdf_router
from app.routes.chunk import router as chunk_router
from app.routes.vector import router as vector_router
from app.routes.search import router as search_router
from app.routes.chat import router as chat_router

app = FastAPI(
    title="PDF AI Assistant",
    description="Ask questions from uploaded PDF documents",
    version="1.0.0"
)

app.include_router(upload_router, prefix="/api", tags=["Upload"])
app.include_router(pdf_router, prefix="/api", tags=["PDF Extraction"])
app.include_router(chunk_router, prefix="/api", tags=["Chunking"])
app.include_router(vector_router, prefix="/api", tags=["Vector Database"])
app.include_router(search_router, prefix="/api", tags=["Semantic Search"])
app.include_router(
    chat_router,
    prefix="/api",
    tags=["Chat"]
)


@app.get("/")
def home():
    return {
        "message": "PDF AI Assistant is running"
    }