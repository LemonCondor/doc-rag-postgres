import math

from app.embeddings import HashingEmbedder
from app.store import cosine_similarity


def test_dimension():
    embedder = HashingEmbedder(dim=384)
    assert len(embedder.embed("un texte quelconque")) == 384


def test_deterministic():
    embedder = HashingEmbedder()
    assert embedder.embed("PostgreSQL et pgvector") == embedder.embed("PostgreSQL et pgvector")


def test_normalized():
    vector = HashingEmbedder().embed("recherche de similarité cosinus dans pgvector")
    assert math.isclose(math.sqrt(sum(v * v for v in vector)), 1.0, rel_tol=1e-9)


def test_shared_vocabulary_is_closer_than_unrelated():
    embedder = HashingEmbedder()
    query = embedder.embed("distance cosinus entre vecteurs")
    related = embedder.embed("la distance cosinus compare deux vecteurs")
    unrelated = embedder.embed("recette de tarte aux pommes et cannelle")
    assert cosine_similarity(query, related) > cosine_similarity(query, unrelated)
