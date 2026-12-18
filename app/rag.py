"""Service RAG : ingestion, recherche, réponse citée.

Par défaut la réponse est **extractive** : elle cite les passages retrouvés
tels quels, avec leurs sources numérotées. Si un LLM est configuré par
variables d'environnement (``LLM_API_KEY`` + ``LLM_MODEL``, API compatible
OpenAI), la réponse est générée à partir des mêmes passages, avec la
consigne de citer les sources et de ne rien inventer hors contexte.
"""
from __future__ import annotations

import json
import urllib.request
import uuid
from dataclasses import dataclass

from .chunking import chunk_text
from .config import Settings
from .embeddings import Embedder
from .store import Chunk, ChunkStore, SearchHit


@dataclass
class Answer:
    answer: str
    mode: str  # "extractive" ou "llm"
    sources: list[SearchHit]


class RagService:
    def __init__(self, store: ChunkStore, embedder: Embedder, settings: Settings) -> None:
        self.store = store
        self.embedder = embedder
        self.settings = settings

    def ingest(self, title: str, text: str) -> tuple[str, int]:
        pieces = chunk_text(
            text,
            chunk_size=self.settings.chunk_size,
            overlap=self.settings.chunk_overlap,
        )
        if not pieces:
            raise ValueError("document vide après nettoyage")
        document_id = str(uuid.uuid4())
        embeddings = self.embedder.embed_many(pieces)
        chunks = [
            Chunk(
                document_id=document_id,
                title=title,
                chunk_index=i,
                content=piece,
                embedding=embedding,
            )
            for i, (piece, embedding) in enumerate(zip(pieces, embeddings))
        ]
        self.store.add_document(title, chunks)
        return document_id, len(chunks)

    def search(self, query: str, top_k: int = 5) -> list[SearchHit]:
        return self.store.search(self.embedder.embed(query), top_k=top_k)

    def ask(self, question: str, top_k: int = 4) -> Answer:
        hits = [h for h in self.search(question, top_k=top_k) if h.score > 0]
        if not hits:
            return Answer(
                answer="Je n'ai trouvé aucun passage pertinent dans les documents ingérés.",
                mode="extractive",
                sources=[],
            )
        if self.settings.llm_api_key and self.settings.llm_model:
            generated = self._ask_llm(question, hits)
            if generated:
                return Answer(answer=generated, mode="llm", sources=hits)
        return Answer(answer=self._extractive_answer(hits), mode="extractive", sources=hits)

    @staticmethod
    def _extractive_answer(hits: list[SearchHit]) -> str:
        lines = ["D'après les documents ingérés :"]
        for i, hit in enumerate(hits, start=1):
            lines.append(f"- [{i}] {hit.content} (source : {hit.title})")
        return "\n".join(lines)

    def _ask_llm(self, question: str, hits: list[SearchHit]) -> str | None:
        context = "\n\n".join(
            f"[{i}] ({hit.title}) {hit.content}" for i, hit in enumerate(hits, start=1)
        )
        payload = {
            "model": self.settings.llm_model,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "Réponds uniquement à partir des passages fournis. "
                        "Cite chaque affirmation avec le numéro de sa source, "
                        "par exemple [1]. Si les passages ne permettent pas de "
                        "répondre, dis-le explicitement."
                    ),
                },
                {"role": "user", "content": f"Passages :\n{context}\n\nQuestion : {question}"},
            ],
            "temperature": 0,
        }
        request = urllib.request.Request(
            f"{self.settings.llm_base_url.rstrip('/')}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.settings.llm_api_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                data = json.load(response)
            return data["choices"][0]["message"]["content"].strip() or None
        except Exception:
            # Repli documenté : en cas d'échec du LLM, réponse extractive.
            return None
