"""Configuration par variables d'environnement (voir .env.example)."""
from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass
class Settings:
    # "memory" (défaut, tests/démo) ou "postgres"
    store_backend: str = "memory"
    database_url: str = "postgresql://rag:rag@localhost:5432/rag"
    # "hashing" (défaut, hors-ligne) ou "sentence-transformers"
    embedding_provider: str = "hashing"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_dim: int = 384
    chunk_size: int = 800
    chunk_overlap: int = 120
    # LLM optionnel, compatible API OpenAI. Sans clé : réponse extractive.
    llm_api_key: str | None = None
    llm_base_url: str = "https://api.openai.com/v1"
    llm_model: str | None = None

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            store_backend=os.getenv("STORE_BACKEND", "memory"),
            database_url=os.getenv(
                "DATABASE_URL", "postgresql://rag:rag@localhost:5432/rag"
            ),
            embedding_provider=os.getenv("EMBEDDING_PROVIDER", "hashing"),
            embedding_model=os.getenv(
                "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
            ),
            embedding_dim=int(os.getenv("EMBEDDING_DIM", "384")),
            chunk_size=int(os.getenv("CHUNK_SIZE", "800")),
            chunk_overlap=int(os.getenv("CHUNK_OVERLAP", "120")),
            llm_api_key=os.getenv("LLM_API_KEY") or None,
            llm_base_url=os.getenv("LLM_BASE_URL", "https://api.openai.com/v1"),
            llm_model=os.getenv("LLM_MODEL") or None,
        )
