# PostgreSQL et pgvector

PostgreSQL est une base de données relationnelle open source. L'extension
pgvector ajoute un type de colonne vector pour stocker des embeddings et des
opérateurs de distance, dont la distance cosinus notée <=>. La recherche de
similarité consiste à trier les lignes par distance croissante entre le
vecteur de la requête et les vecteurs stockés. Un index HNSW accélère cette
recherche approchée sur les gros volumes, tandis qu'un index IVFFlat regroupe
les vecteurs en listes. Les transactions ACID de PostgreSQL garantissent la
cohérence entre les documents et leurs chunks.
