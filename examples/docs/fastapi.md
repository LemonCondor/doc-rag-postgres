# FastAPI

FastAPI est un framework web Python moderne pour construire des API REST.
Il s'appuie sur Pydantic pour valider les données entrantes et sortantes, et
génère automatiquement une documentation OpenAPI interactive. Les endpoints
sont déclarés avec des décorateurs comme @app.post, et le serveur Uvicorn
exécute l'application au format ASGI. La validation des schémas renvoie une
erreur 422 quand un champ requis est manquant ou invalide.
