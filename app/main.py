import asyncio
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.routes.chat import router as chat_router
from app.routes.chunk import router as chunk_router
from app.routes.pdf import router as pdf_router
from app.routes.search import router as search_router
from app.routes.session import router as session_router
from app.routes.upload import router as upload_router
from app.routes.vector import router as vector_router
from app.services.session_service import cleanup_expired_sessions


async def periodic_cleanup():
    while True:
        await asyncio.sleep(300)  # Run every 5 minutes
        cleanup_expired_sessions()


@asynccontextmanager
async def lifespan(app: FastAPI):
    cleanup_expired_sessions()
    task = asyncio.create_task(periodic_cleanup())
    yield
    task.cancel()


app = FastAPI(
    title="PDF AI Assistant",
    description="Ask questions from uploaded PDF documents",
    version="1.0.0",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(upload_router, prefix="/api", tags=["Upload"])
app.include_router(pdf_router, prefix="/api", tags=["PDF Extraction"])
app.include_router(chunk_router, prefix="/api", tags=["Chunking"])
app.include_router(vector_router, prefix="/api", tags=["Vector Database"])
app.include_router(search_router, prefix="/api", tags=["Semantic Search"])
app.include_router(chat_router, prefix="/api", tags=["Chat"])
app.include_router(session_router, prefix="/api", tags=["Session"])


@app.get("/")
def home():
    return {"message": "PDF AI Assistant is running"}