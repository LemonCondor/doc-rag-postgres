"""Fournisseurs d'embeddings.

Deux implémentations :

- ``HashingEmbedder`` (défaut) : embedding local déterministe par hachage de
  tokens et de bigrammes. Aucune dépendance, aucun réseau, résultats
  reproductibles : idéal pour les tests et une démo hors-ligne. Ce n'est
  **pas** un modèle sémantique : deux textes qui partagent du vocabulaire
  seront proches, mais un synonyme sans mot commun ne sera pas reconnu.
- ``SentenceTransformerEmbedder`` (optionnel, extra ``semantic``) : vrai
  modèle d'embedding sémantique via sentence-transformers, si le package
  est installé. Le modèle par défaut (all-MiniLM-L6-v2) produit des
  vecteurs de dimension 384, comme le schéma SQL fourni.
"""
from __future__ import annotations

import hashlib
import math
import re
from typing import Protocol, runtime_checkable

_TOKEN_RE = re.compile(r"[a-zà-ÿ0-9]+", re.IGNORECASE)


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


@runtime_checkable
class Embedder(Protocol):
    dim: int

    def embed(self, text: str) -> list[float]:
        ...

    def embed_many(self, texts: list[str]) -> list[list[float]]:
        ...


class HashingEmbedder:
    """Baseline hors-ligne : feature hashing signé, vecteur normalisé L2."""

    def __init__(self, dim: int = 384) -> None:
        if dim <= 0:
            raise ValueError("dim doit être strictement positif")
        self.dim = dim

    def embed(self, text: str) -> list[float]:
        tokens = tokenize(text)
        features = list(tokens)
        features += [f"{a} {b}" for a, b in zip(tokens, tokens[1:])]
        vector = [0.0] * self.dim
        for feature in features:
            digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
            value = int.from_bytes(digest, "big")
            index = value % self.dim
            sign = 1.0 if (value >> 63) & 1 else -1.0
            vector[index] += sign
        norm = math.sqrt(sum(v * v for v in vector))
        if norm == 0.0:
            return vector
        return [v / norm for v in vector]

    def embed_many(self, texts: list[str]) -> list[list[float]]:
        return [self.embed(t) for t in texts]


class SentenceTransformerEmbedder:
    """Embedding sémantique via sentence-transformers (import paresseux)."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover - dépend de l'extra
            raise RuntimeError(
                "sentence-transformers n'est pas installé : "
                "pip install 'doc-rag-postgres[semantic]'"
            ) from exc
        self._model = SentenceTransformer(model_name)
        self.dim = int(self._model.get_sentence_embedding_dimension())

    def embed(self, text: str) -> list[float]:  # pragma: no cover - extra optionnel
        return self.embed_many([text])[0]

    def embed_many(self, texts: list[str]) -> list[list[float]]:  # pragma: no cover
        vectors = self._model.encode(texts, normalize_embeddings=True)
        return [[float(v) for v in row] for row in vectors]


def build_embedder(provider: str, dim: int = 384, model_name: str | None = None) -> Embedder:
    if provider == "hashing":
        return HashingEmbedder(dim=dim)
    if provider == "sentence-transformers":
        return SentenceTransformerEmbedder(model_name or "sentence-transformers/all-MiniLM-L6-v2")
    raise ValueError(f"Fournisseur d'embeddings inconnu : {provider!r}")
