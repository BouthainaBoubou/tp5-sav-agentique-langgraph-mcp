# Ce fichier regroupe tous les réglages du projet au même endroit.
# Si on change de modèle ou de dossier, on ne modifie que ce fichier.

from pathlib import Path

# Dossier racine du projet (là où se trouve ce fichier)
BASE_DIR = Path(__file__).resolve().parent.parent

# --- Modèles Ollama ---
# Modèle principal : il comprend le texte ET les images
LLM_MODEL = "qwen3-vl-16k"
# Modèle de vision plus grand, utilisé pour décrire les tableaux de voyants (icônes petites)
VISION_MODEL = "qwen3-vl:8b"
# Modèle d'embeddings : il transforme un texte en vecteur pour ChromaDB
EMBED_MODEL = "bge-m3"  # embeddings multilingues : question en français, manuel en anglais# Adresse du serveur Ollama sur ton PC
OLLAMA_URL = "http://localhost:11434"

# --- Dossiers de données ---
DATA_DIR = BASE_DIR / "data"
MANUELS_DIR = DATA_DIR / "manuels"       # les manuels PDF
IMAGES_DIR = DATA_DIR / "images"         # les photos envoyées par les clients
FIGURES_DIR = DATA_DIR / "figures"       # les images extraites des PDF
GARANTIE_DB = DATA_DIR / "garanties.db"  # le registre des garanties (lecture seule)

# --- ChromaDB ---
CHROMA_DIR = BASE_DIR / "chroma_db"      # dossier où ChromaDB enregistre ses données
COLLECTION = "manuels_sav"               # nom de la collection

# --- Serveur MCP ---
MCP_HOST = "127.0.0.1"
MCP_PORT = 8000
MCP_URL = f"http://{MCP_HOST}:{MCP_PORT}/mcp"  # adresse du serveur MCP (Streamable HTTP)
