"""Stockage des chunks et recherche par similarité cosinus.

Deux backends avec la même interface :

- ``InMemoryStore`` : pour les tests unitaires et la démo sans Postgres.
- ``PostgresStore`` : PostgreSQL + extension pgvector, recherche via
  l'opérateur de distance cosinus ``<=>``.
"""
from __future__ import annotations

import math
import uuid
from dataclasses import dataclass, field
from typing import Protocol


@dataclass
class Chunk:
    document_id: str
    title: str
    chunk_index: int
    content: str
    embedding: list[float] = field(repr=False)
    id: str = field(default_factory=lambda: str(uuid.uuid4()))


@dataclass
class SearchHit:
    document_id: str
    title: str
    chunk_index: int
    content: str
    score: float  # similarité cosinus, plus grand = plus proche


class ChunkStore(Protocol):
    def add_document(self, title: str, chunks: list[Chunk]) -> str:
        ...

    def search(self, query_embedding: list[float], top_k: int = 5) -> list[SearchHit]:
        ...

    def count_documents(self) -> int:
        ...


def cosine_similarity(a: list[float], b: list[float]) -> float:
    if len(a) != len(b):
        raise ValueError("vecteurs de dimensions différentes")
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


class InMemoryStore:
    """Backend mémoire : aucune persistance, pensé pour les tests."""

    def __init__(self) -> None:
        self._chunks: list[Chunk] = []
        self._documents: dict[str, str] = {}

    def add_document(self, title: str, chunks: list[Chunk]) -> str:
        document_id = chunks[0].document_id if chunks else str(uuid.uuid4())
        self._documents[document_id] = title
        self._chunks.extend(chunks)
        return document_id

    def search(self, query_embedding: list[float], top_k: int = 5) -> list[SearchHit]:
        hits = [
            SearchHit(
                document_id=c.document_id,
                title=c.title,
                chunk_index=c.chunk_index,
                content=c.content,
                score=cosine_similarity(query_embedding, c.embedding),
            )
            for c in self._chunks
        ]
        hits.sort(key=lambda h: h.score, reverse=True)
        return hits[:top_k]

    def count_documents(self) -> int:
        return len(self._documents)


def _vector_literal(embedding: list[float]) -> str:
    return "[" + ",".join(repr(float(v)) for v in embedding) + "]"


class PostgresStore:
    """Backend PostgreSQL + pgvector (voir sql/schema.sql)."""

    def __init__(self, dsn: str) -> None:
        try:
            import psycopg
        except ImportError as exc:  # pragma: no cover - dépend de l'installation
            raise RuntimeError("psycopg n'est pas installé : pip install 'psycopg[binary]'") from exc
        self._psycopg = psycopg
        self._dsn = dsn

    def _connect(self):
        return self._psycopg.connect(self._dsn)

    def init_schema(self, schema_sql: str) -> None:
        with self._connect() as conn:
            conn.execute(schema_sql)

    def add_document(self, title: str, chunks: list[Chunk]) -> str:
        document_id = chunks[0].document_id if chunks else str(uuid.uuid4())
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO documents (id, title) VALUES (%s, %s)",
                (document_id, title),
            )
            for chunk in chunks:
                conn.execute(
                    """
                    INSERT INTO chunks (id, document_id, chunk_index, content, embedding)
                    VALUES (%s, %s, %s, %s, %s::vector)
                    """,
                    (
                        chunk.id,
                        document_id,
                        chunk.chunk_index,
                        chunk.content,
                        _vector_literal(chunk.embedding),
                    ),
                )
        return document_id

    def search(self, query_embedding: list[float], top_k: int = 5) -> list[SearchHit]:
        # <=> est la distance cosinus de pgvector : similarité = 1 - distance.
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT d.id, d.title, c.chunk_index, c.content,
                       1 - (c.embedding <=> %s::vector) AS score
                FROM chunks c
                JOIN documents d ON d.id = c.document_id
                ORDER BY c.embedding <=> %s::vector
                LIMIT %s
                """,
                (_vector_literal(query_embedding), _vector_literal(query_embedding), top_k),
            ).fetchall()
        return [
            SearchHit(
                document_id=str(row[0]),
                title=row[1],
                chunk_index=row[2],
                content=row[3],
                score=float(row[4]),
            )
            for row in rows
        ]

    def count_documents(self) -> int:
        with self._connect() as conn:
            row = conn.execute("SELECT count(*) FROM documents").fetchone()
        return int(row[0])
