# doc-rag-postgres — Assistant documentaire RAG

API **FastAPI** d'assistant documentaire RAG (*Retrieval Augmented
Generation*) : on ingère des documents texte/markdown, ils sont découpés en
chunks, transformés en embeddings, stockés dans **PostgreSQL + pgvector**,
et les questions reçoivent des réponses **citées** à partir des passages
retrouvés par similarité cosinus.

Projet de démonstration technique, écrit pour être lu et testé : pas de
métriques inventées, limites documentées ci-dessous.

## Ce que le projet démontre

- **RAG de bout en bout** : ingestion → chunking avec overlap → embeddings →
  recherche vectorielle → réponse citée avec sources numérotées.
- **PostgreSQL / pgvector** : schéma SQL, colonne `vector(384)`, opérateur
  de distance cosinus `<=>`, index HNSW (`sql/schema.sql`).
- **FastAPI + Pydantic** : endpoints typés et validés, documentation OpenAPI
  automatique sur `/docs`.
- **Tests pytest** : chunking, embeddings, retrieval, API via `TestClient`,
  le tout sans base de données grâce à un backend mémoire.
- **Docker Compose** : API + base `pgvector/pgvector:pg16` avec healthcheck
  et volume persistant.
- **Évaluation mesurée** du retrieval sur un petit corpus d'exemple
  (`scripts/eval_retrieval.py`), résultat reproduisible.

## Architecture

```
POST /documents ──► chunking (overlap) ──► embeddings ──► PostgreSQL/pgvector
POST /search    ──► embedding requête ──► ORDER BY embedding <=> requête
POST /ask       ──► retrieval ──► réponse extractive citée
                              └─► ou LLM optionnel (clé via variable d'env)
```

| Fichier | Rôle |
|---|---|
| `app/main.py` | API FastAPI, fabrique `create_app()` injectable pour les tests |
| `app/rag.py` | Service RAG : ingestion, recherche, réponse citée, LLM optionnel |
| `app/chunking.py` | Découpage en chunks avec chevauchement, coupures sur les mots |
| `app/embeddings.py` | Embedders : hashing local (défaut) ou sentence-transformers |
| `app/store.py` | Backends mémoire (tests) et PostgreSQL/pgvector, même interface |
| `app/config.py` | Configuration par variables d'environnement |
| `sql/schema.sql` | Schéma `documents` / `chunks`, extension pgvector, index HNSW |

## Embeddings : choix honnête

Par défaut, l'embedder est un **hashing local déterministe** (tokens +
bigrammes, vecteur normalisé, dimension 384). Aucune dépendance, aucun
réseau, résultats reproductibles : c'est une baseline lexicale pour les
tests et la démo hors-ligne. **Ce n'est pas un modèle sémantique** : il
rapproche les textes qui partagent du vocabulaire, pas les synonymes.

Pour un vrai embedding sémantique :

```bash
pip install 'doc-rag-postgres[semantic]'
EMBEDDING_PROVIDER=sentence-transformers uvicorn app.main:app
```

Le modèle par défaut (`all-MiniLM-L6-v2`) produit aussi des vecteurs de
dimension 384, compatible avec le schéma SQL fourni. Changer de modèle
implique de ré-ingérer les documents.

## Lancement

### Avec Docker Compose (PostgreSQL + pgvector)

```bash
docker compose up --build
# API sur http://localhost:8000, documentation sur http://localhost:8000/docs
```

### En local, sans base (backend mémoire)

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```

### En local, avec PostgreSQL existant

```bash
STORE_BACKEND=postgres DATABASE_URL=postgresql://rag:rag@localhost:5432/rag \
  uvicorn app.main:app
```

Le schéma est créé automatiquement au démarrage (`sql/schema.sql`).
Voir `.env.example` pour toutes les variables.

## Exemples

```bash
# Ingérer un document
curl -X POST localhost:8000/documents -H 'Content-Type: application/json' -d '{
  "title": "pgvector",
  "text": "pgvector ajoute le type vector à PostgreSQL et la distance cosinus <=>. Un index HNSW accélère la recherche de similarité."
}'

# Rechercher des passages
curl -X POST localhost:8000/search -H 'Content-Type: application/json' -d '{
  "query": "distance cosinus et index HNSW", "top_k": 3
}'

# Poser une question (réponse extractive citée par défaut)
curl -X POST localhost:8000/ask -H 'Content-Type: application/json' -d '{
  "question": "Comment pgvector cherche-t-il les passages proches ?"
}'
```

Réponse de `/ask` (mode extractif, sans clé LLM) :

```json
{
  "question": "Comment pgvector cherche-t-il les passages proches ?",
  "answer": "D'après les documents ingérés :\n- [1] pgvector ajoute le type vector à PostgreSQL et la distance cosinus <=>. ... (source : pgvector)",
  "mode": "extractive",
  "sources": [
    {"title": "pgvector", "chunk_index": 0, "score": 0.41, "content": "..."}
  ]
}
```

### LLM optionnel

Si `LLM_API_KEY` et `LLM_MODEL` sont définis (API compatible OpenAI,
`LLM_BASE_URL` configurable), `/ask` génère la réponse à partir des passages
retrouvés, avec consigne de citer les sources et de ne rien inventer hors
contexte. Sans clé, ou en cas d'échec de l'appel, la réponse reste
extractive et citée. Le champ `mode` indique lequel a répondu.

## Tests et évaluation

```bash
pip install pytest httpx
python -m pytest -q          # 14 tests : chunking, embeddings, retrieval, API
python scripts/eval_retrieval.py
```

Résultat mesuré de l'évaluation (4 documents d'exemple dans
`examples/docs/`, 6 questions, embedder hashing) :

```
top-1 : 6/6 = 100%
recall@3 : 6/6 = 100%
```

À lire pour ce que c'est : un corpus minuscule et des questions proches du
vocabulaire des documents, avec une baseline lexicale. Cela vérifie que la
chaîne ingestion → embedding → retrieval fonctionne, pas une performance
sémantique en conditions réelles.

## Limites connues

- L'embedder par défaut est lexical, pas sémantique (voir plus haut).
- Pas d'authentification, pas de pagination, pas de suppression/mise à jour
  de documents : hors périmètre de la démo.
- Le chunking est en caractères avec overlap, sans analyse de structure
  markdown (titres, listes).
- Pas de reranking ni d'évaluation sémantique (RAGAS, LLM-as-judge) ;
  l'évaluation fournie est un contrôle de bon fonctionnement du retrieval.
- La dimension des vecteurs (384) est figée dans le schéma SQL.

## Licence

MIT — voir `LICENSE`.
