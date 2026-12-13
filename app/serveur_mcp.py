# app/serveur_mcp.py
# Serveur MCP : publie l'outil distant "rag_multimodal" en Streamable HTTP.
# L'agent documentaire (étape 7) l'appellera avec un client MCP, à l'adresse MCP_URL.

from mcp.server.fastmcp import FastMCP

from app.agent_rag import rag_multimodal as lancer_agent_rag
from app.config import MCP_HOST, MCP_PORT, MCP_URL

# Création du serveur MCP (adresse finale : http://127.0.0.1:8000/mcp)
serveur = FastMCP("sav-documentation", host=MCP_HOST, port=MCP_PORT, stateless_http=True)


@serveur.tool()
def rag_multimodal(question: str, image_ref: str = "") -> str:
    """Répond à une question de dépannage à partir des manuels (texte et figures), avec les pages sources.

    question : la question du client.
    image_ref : référence de la photo jointe (par exemple img_px200_01), vide s'il n'y a pas de photo.
    """
    # Le vrai travail est fait par l'agent RAG de l'étape 5a
    return lancer_agent_rag(question, image_ref or None)


if __name__ == "__main__":
    print("Serveur MCP sur", MCP_URL)
    try:
        serveur.run(transport="streamable-http")  # reste allumé jusqu'à Ctrl+C
    except KeyboardInterrupt:
        print("Serveur MCP arrêté.")  # arrêt normal avec Ctrl+C, pas une erreur