# app/agent_documentaire.py
# Agent documentaire : un LLM + l'outil DISTANT rag_multimodal,
# publié par le serveur MCP et récupéré ici avec un client MCP (Streamable HTTP).
# Il ne réécrit pas la réponse du RAG : il la renvoie telle quelle (réponse sourcée).

from langchain.agents import create_agent
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_ollama import ChatOllama

from app.config import LLM_MODEL, MCP_URL, OLLAMA_URL

llm = ChatOllama(model=LLM_MODEL, base_url=OLLAMA_URL, temperature=0)

# Client MCP : il sait joindre le serveur "documentation" à l'adresse MCP_URL
client_mcp = MultiServerMCPClient({
    "documentation": {"transport": "streamable_http", "url": MCP_URL},
})

CONSIGNE = (
    "Tu es l'agent documentaire du service après-vente. "
    "Pour chaque demande, appelle l'outil rag_multimodal UNE fois, avec : "
    "question = la question du client recopiée telle quelle, "
    "image_ref = la référence de la photo jointe si elle existe (par exemple img_px200_01), sinon une chaîne vide. "
    "Ne réponds jamais toi-même sans appeler l'outil."
)


def texte_de(contenu) -> str:
    """Le résultat d'un outil MCP peut être une liste de blocs : on garde seulement le texte."""
    if isinstance(contenu, str):
        return contenu
    return "".join(bloc.get("text", "") for bloc in contenu if isinstance(bloc, dict))


async def repondre_documentation(question: str, image_ref: str | None = None) -> str:
    """Question de dépannage (+ photo facultative) -> réponse sourcée venant du serveur MCP."""
    # 1) Récupérer les outils publiés par le serveur MCP
    outils = await client_mcp.get_tools()
    for outil in outils:
        outil.return_direct = True  # la réponse du RAG est renvoyée telle quelle, sans réécriture

    # 2) Construire l'agent et lui donner la demande (la photo est indiquée à part)
    agent = create_agent(model=llm, tools=outils, system_prompt=CONSIGNE)
    demande = f"Question du client : {question} Référence de la photo jointe : {image_ref or 'aucune'}"
    resultat = await agent.ainvoke({"messages": [{"role": "user", "content": demande}]})

    # 3) Vérifier que l'outil distant a bien été appelé
    appels = []
    for message in resultat["messages"]:
        for appel in getattr(message, "tool_calls", None) or []:
            print("  outil appelé :", appel["name"], appel["args"])
            appels.append(appel)

    # 4) Secours : si le LLM n'a pas appelé l'outil, le code l'appelle lui-même
    if not appels:
        print("  (secours) l'agent n'a pas appelé rag_multimodal : appel direct par le code")
        contenu = await outils[0].ainvoke({"question": question, "image_ref": image_ref or ""})
        return texte_de(contenu)

    return texte_de(resultat["messages"][-1].content)  # le dernier message = résultat de rag_multimodal