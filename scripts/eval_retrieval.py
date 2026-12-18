"""Évaluation simple du retrieval sur les documents d'exemple.

Ingère examples/docs/*.md dans le store mémoire, pose une question par
document, et mesure si le document attendu ressort en premier (top-1)
et dans les 3 premiers résultats (recall@3). Résultat mesuré, pas estimé :
lancez ``python scripts/eval_retrieval.py`` pour le reproduire.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import Settings
from app.embeddings import HashingEmbedder
from app.rag import RagService
from app.store import InMemoryStore

DOCS_DIR = Path(__file__).resolve().parent.parent / "examples" / "docs"

# (question, titre du document attendu)
QUESTIONS = [
    ("Comment stocker des embeddings et chercher par distance cosinus ?", "postgresql-pgvector"),
    ("Qu'est-ce que la génération augmentée par récupération ?", "rag"),
    ("Quel framework Python valide les données avec Pydantic ?", "fastapi"),
    ("Comment conserver les données entre les redémarrages des conteneurs ?", "docker"),
    ("À quoi sert un index HNSW dans pgvector ?", "postgresql-pgvector"),
    ("Pourquoi découper les documents en chunks avant de répondre ?", "rag"),
]


def main() -> int:
    service = RagService(InMemoryStore(), HashingEmbedder(), Settings())
    for path in sorted(DOCS_DIR.glob("*.md")):
        service.ingest(path.stem, path.read_text(encoding="utf-8"))

    top1 = 0
    recall3 = 0
    for question, expected in QUESTIONS:
        hits = service.search(question, top_k=3)
        titles = [h.title for h in hits]
        ok_top1 = bool(titles) and titles[0] == expected
        ok_recall = expected in titles
        top1 += ok_top1
        recall3 += ok_recall
        print(f"{'OK ' if ok_top1 else 'KO '} attendu={expected:<22} obtenu={titles}")

    n = len(QUESTIONS)
    print(f"\ntop-1 : {top1}/{n} = {top1 / n:.0%}")
    print(f"recall@3 : {recall3}/{n} = {recall3 / n:.0%}")
    print("Embedder : hashing (baseline lexicale hors-ligne, pas un modèle sémantique)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
