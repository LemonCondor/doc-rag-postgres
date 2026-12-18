# Docker et conteneurs

Docker empaquette une application et ses dépendances dans une image, puis
exécute cette image dans un conteneur isolé. Docker Compose décrit plusieurs
services dans un fichier YAML, par exemple une API et une base PostgreSQL,
avec leurs variables d'environnement et leurs volumes persistants. Un volume
nommé conserve les données de la base entre les redémarrages des conteneurs.
Le Dockerfile décrit les étapes de construction de l'image, de l'installation
des dépendances à la commande de démarrage.
