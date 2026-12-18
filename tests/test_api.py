from fastapi.testclient import TestClient

from app.config import Settings
from app.embeddings import HashingEmbedder
from app.main import create_app
from app.store import InMemoryStore


def build_client() -> TestClient:
    app = create_app(
        settings=Settings(store_backend="memory"),
        store=InMemoryStore(),
        embedder=HashingEmbedder(),
    )
    return TestClient(app)


def test_health():
    client = build_client()
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_ingest_search_ask_flow():
    client = build_client()
    created = client.post(
        "/documents",
        json={
            "title": "pgvector",
            "text": "pgvector ajoute le type vector à PostgreSQL et la distance cosinus <=>.",
        },
    )
    assert created.status_code == 201
    assert created.json()["chunks"] == 1

    client.post(
        "/documents",
        json={"title": "cuisine", "text": "La tarte aux pommes se sert tiède avec de la cannelle."},
    )

    search = client.post("/search", json={"query": "distance cosinus PostgreSQL", "top_k": 2})
    assert search.status_code == 200
    assert search.json()["results"][0]["title"] == "pgvector"

    ask = client.post("/ask", json={"question": "Que fait pgvector dans PostgreSQL ?"})
    assert ask.status_code == 200
    body = ask.json()
    assert body["mode"] == "extractive"
    assert body["sources"][0]["title"] == "pgvector"
    assert "[1]" in body["answer"]


def test_validation_error():
    client = build_client()
    assert client.post("/documents", json={"title": "x"}).status_code == 422
