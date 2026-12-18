from pathlib import Path

from app.config import Settings
from app.embeddings import HashingEmbedder
from app.rag import RagService
from app.store import InMemoryStore

DOCS_DIR = Path(__file__).resolve().parent.parent / "examples" / "docs"


def build_service() -> RagService:
    service = RagService(InMemoryStore(), HashingEmbedder(), Settings())
    for path in sorted(DOCS_DIR.glob("*.md")):
        service.ingest(path.stem, path.read_text(encoding="utf-8"))
    return service


def test_right_document_comes_first():
    service = build_service()
    hits = service.search("distance cosinus et index HNSW dans pgvector", top_k=3)
    assert hits[0].title == "postgresql-pgvector"


def test_ask_returns_cited_extractive_answer():
    service = build_service()
    answer = service.ask("À quoi sert le chunking dans un système RAG ?")
    assert answer.mode == "extractive"
    assert answer.sources
    assert "[1]" in answer.answer
    assert answer.sources[0].title == "rag"


def test_ask_without_documents_is_honest():
    service = RagService(InMemoryStore(), HashingEmbedder(), Settings())
    answer = service.ask("Question sans aucun document ?")
    assert answer.sources == []
    assert "aucun passage" in answer.answer
