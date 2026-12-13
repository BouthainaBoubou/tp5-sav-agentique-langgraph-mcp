# Ouvre (ou crée) la collection ChromaDB du projet.
# L'ingestion ET l'agent RAG utilisent ce fichier :
# ils travaillent donc sur la même base, avec les mêmes embeddings.

import chromadb
from chromadb.utils.embedding_functions.ollama_embedding_function import OllamaEmbeddingFunction

from app.config import CHROMA_DIR, COLLECTION, EMBED_MODEL, OLLAMA_URL


def get_collection():
    """Renvoie la collection ChromaDB des manuels (la crée si elle n'existe pas)."""
    # Client qui enregistre la base sur le disque (dossier chroma_db)
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))

    # Fonction d'embeddings : Chroma appelle Ollama (bge-m3) tout seul
    embed_fn = OllamaEmbeddingFunction(url=OLLAMA_URL, model_name=EMBED_MODEL)

    # Créer ou récupérer la collection, avec la distance cosinus
    return client.get_or_create_collection(
        name=COLLECTION,
        embedding_function=embed_fn,
        configuration={"hnsw": {"space": "cosine"}},
    )
