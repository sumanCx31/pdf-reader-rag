from fastapi import FastAPI

from app.routes.upload import router as upload_router
from app.routes.pdf import router as pdf_router
from app.routes.chunk import router as chunk_router
from app.routes.vector import router as vector_router

app = FastAPI(title="PDF AI Assistant")

app.include_router(upload_router, prefix="/api", tags=["PDF Upload"])
app.include_router(pdf_router, prefix="/api", tags=["PDF Extraction"])
app.include_router(chunk_router, prefix="/api", tags=["Text Chunking"])
app.include_router(vector_router, prefix="/api", tags=["Vector Database"])


@app.get("/")
def home():
    return {"message": "PDF AI Assistant is running"}