"""API FastAPI : POST /documents, POST /search, POST /ask, GET /health."""
from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .config import Settings
from .embeddings import Embedder, build_embedder
from .rag import RagService
from .store import ChunkStore, InMemoryStore, PostgresStore

SCHEMA_PATH = Path(__file__).resolve().parent.parent / "sql" / "schema.sql"


class DocumentIn(BaseModel):
    title: str = Field(min_length=1)
    text: str = Field(min_length=1)


class DocumentOut(BaseModel):
    document_id: str
    title: str
    chunks: int


class SearchIn(BaseModel):
    query: str = Field(min_length=1)
    top_k: int = Field(default=5, ge=1, le=50)


class AskIn(BaseModel):
    question: str = Field(min_length=1)
    top_k: int = Field(default=4, ge=1, le=20)


class SourceOut(BaseModel):
    document_id: str
    title: str
    chunk_index: int
    content: str
    score: float


class SearchOut(BaseModel):
    query: str
    results: list[SourceOut]


class AskOut(BaseModel):
    question: str
    answer: str
    mode: str
    sources: list[SourceOut]


def build_store(settings: Settings) -> ChunkStore:
    if settings.store_backend == "memory":
        return InMemoryStore()
    if settings.store_backend == "postgres":
        store = PostgresStore(settings.database_url)
        store.init_schema(SCHEMA_PATH.read_text(encoding="utf-8"))
        return store
    raise ValueError(f"STORE_BACKEND inconnu : {settings.store_backend!r}")


def create_app(
    settings: Settings | None = None,
    store: ChunkStore | None = None,
    embedder: Embedder | None = None,
) -> FastAPI:
    settings = settings or Settings.from_env()
    service = RagService(
        store=store or build_store(settings),
        embedder=embedder
        or build_embedder(
            settings.embedding_provider,
            dim=settings.embedding_dim,
            model_name=settings.embedding_model,
        ),
        settings=settings,
    )

    app = FastAPI(
        title="doc-rag-postgres",
        description="Assistant documentaire RAG : FastAPI + PostgreSQL/pgvector.",
        version="0.1.0",
    )
    app.state.service = service

    @app.get("/health")
    def health() -> dict:
        return {
            "status": "ok",
            "store_backend": settings.store_backend,
            "embedding_provider": settings.embedding_provider,
            "documents": service.store.count_documents(),
        }

    @app.post("/documents", response_model=DocumentOut, status_code=201)
    def add_document(payload: DocumentIn) -> DocumentOut:
        try:
            document_id, chunks = service.ingest(payload.title, payload.text)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return DocumentOut(document_id=document_id, title=payload.title, chunks=chunks)

    @app.post("/search", response_model=SearchOut)
    def search(payload: SearchIn) -> SearchOut:
        hits = service.search(payload.query, top_k=payload.top_k)
        return SearchOut(
            query=payload.query,
            results=[SourceOut(**vars(hit)) for hit in hits],
        )

    @app.post("/ask", response_model=AskOut)
    def ask(payload: AskIn) -> AskOut:
        result = service.ask(payload.question, top_k=payload.top_k)
        return AskOut(
            question=payload.question,
            answer=result.answer,
            mode=result.mode,
            sources=[SourceOut(**vars(hit)) for hit in result.sources],
        )

    return app


app = create_app()
