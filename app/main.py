from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from app.rag import RAGPipeline


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Runs once at startup before serving requests
    app.state.rag = RAGPipeline()
    yield
    # Runs once at shutdown
    app.state.rag = None


app = FastAPI(
    title="GPU RAG Search",
    description="Semantic search + grounded Gemini Q&A over PyTorch documentation",
    version="0.1.0",
    lifespan=lifespan,
)


class AskRequest(BaseModel):
    question: str = Field(..., min_length=3, description="Question about PyTorch docs")
    top_k: int = Field(default=4, ge=1, le=10, description="Number of chunks to retrieve")


class SourceItem(BaseModel):
    chunk_id: str
    source: str
    score: float


class AskResponse(BaseModel):
    question: str
    answer: str
    sources: list[SourceItem]


@app.get("/health")
def health(request: Request) -> dict:
    
    return {"status": "ok", "ready": request.app.state.rag is not None}


@app.post("/ask", response_model=AskResponse)
def ask(payload: AskRequest, request: Request) -> AskResponse:
    rag: RAGPipeline | None = request.app.state.rag
    if rag is None:
        raise HTTPException(status_code=503, detail="RAG pipeline not initialized")

    
    return rag.ask(payload.question, top_k=payload.top_k)