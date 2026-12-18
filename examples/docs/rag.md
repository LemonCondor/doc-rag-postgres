# Retrieval Augmented Generation

Le RAG, ou génération augmentée par récupération, consiste à chercher des
passages pertinents dans un corpus documentaire avant de répondre à une
question. Les documents sont découpés en chunks, chaque chunk est transformé
en embedding, puis les chunks les plus proches de la question sont récupérés
par similarité cosinus. Ces passages servent de contexte pour rédiger une
réponse citée, ce qui limite les hallucinations d'un modèle de langage. La
qualité du chunking et de l'embedding détermine largement la qualité des
réponses.
