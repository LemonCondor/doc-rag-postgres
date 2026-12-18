-- Schéma PostgreSQL + pgvector pour doc-rag-postgres.
-- La dimension 384 correspond à l'embedder par défaut (hashing, EMBEDDING_DIM=384)
-- et au modèle sentence-transformers/all-MiniLM-L6-v2. Si vous changez de
-- modèle d'embedding, adaptez la dimension ici et ré-ingérez les documents.

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS documents (
    id         UUID PRIMARY KEY,
    title      TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS chunks (
    id          UUID PRIMARY KEY,
    document_id UUID NOT NULL REFERENCES documents (id) ON DELETE CASCADE,
    chunk_index INTEGER NOT NULL,
    content     TEXT NOT NULL,
    embedding   vector(384) NOT NULL,
    UNIQUE (document_id, chunk_index)
);

-- Index HNSW pour la recherche approchée par distance cosinus (<=>).
-- Sur un petit corpus, PostgreSQL peut aussi faire un scan exact ; l'index
-- devient utile quand le nombre de chunks grandit.
CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw
    ON chunks USING hnsw (embedding vector_cosine_ops);
