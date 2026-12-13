# app/orchestrateur.py
# Orchestrateur LangGraph du SAV :
#   START -> orchestrateur -> agent_documentaire OU agent_garantie -> orchestrateur -> END
# L'orchestrateur classe la demande (une seule catégorie), choisit l'agent,
# puis termine dès qu'une réponse finale est disponible.

import operator
from typing import Annotated, Literal, TypedDict

from langchain_ollama import ChatOllama
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from app.agent_documentaire import repondre_documentation
from app.agent_garantie import repondre_garantie
from app.config import LLM_MODEL, OLLAMA_URL

# ---------------------------------------------------------------- ÉTAT PARTAGÉ


class EtatSAV(TypedDict, total=False):
    """Ce que les nœuds du graphe se transmettent."""
    question: str                            # la demande du client
    image_ref: str | None                    # référence de la photo jointe (ou None)
    categorie: str                           # "documentation" ou "garantie"
    agent: str                               # agent choisi par l'orchestrateur
    reponse_finale: str                      # réponse produite par l'agent spécialisé
    trace: Annotated[list[str], operator.add]  # chemin suivi (operator.add : on AJOUTE à la liste)


# ---------------------------------------------------------------- CLASSIFICATION

llm = ChatOllama(model=LLM_MODEL, base_url=OLLAMA_URL, temperature=0)


class Classification(BaseModel):
    """Catégorie de la demande du client (une seule)."""
    categorie: Literal["documentation", "garantie"] = Field(
        description="documentation : dépannage, voyant, panne, utilisation, photo de l'écran. "
                    "garantie : vérifier si l'appareil est encore sous garantie (numéro de série)."
    )


# Le LLM est obligé de répondre avec ce format (un des deux mots seulement)
classifieur = llm.with_structured_output(Classification)

# Correspondance catégorie -> nom du nœud agent
AGENTS = {"documentation": "agent_documentaire", "garantie": "agent_garantie"}


def classer(question: str) -> str:
    """Renvoie la catégorie de la question : d'abord avec le LLM, sinon avec une règle de secours."""
    try:
        resultat = classifieur.invoke(
            "Classe cette demande du service après-vente dans UNE seule catégorie. Demande : " + question
        )
        print("  classification par le LLM :", resultat.categorie)
        return resultat.categorie
    except Exception as erreur:
        # Secours : mots-clés (si le LLM ne respecte pas le format)
        categorie = "garantie" if "garantie" in question.lower() else "documentation"
        print("  classification de secours (mots-clés) :", categorie, "| erreur LLM :", erreur)
        return categorie


# ---------------------------------------------------------------- NŒUDS


async def orchestrateur(etat: EtatSAV) -> dict:
    """Analyse la demande et choisit l'agent ; s'il y a déjà une réponse finale, on termine."""
    if etat.get("reponse_finale"):
        return {"trace": ["orchestrateur : réponse finale reçue -> END"]}
    categorie = classer(etat["question"])
    agent = AGENTS[categorie]
    return {"categorie": categorie, "agent": agent,
            "trace": [f"orchestrateur : catégorie '{categorie}' -> {agent}"]}


async def agent_documentaire(etat: EtatSAV) -> dict:
    """Agent documentaire : appelle rag_multimodal via le client MCP."""
    reponse = await repondre_documentation(etat["question"], etat.get("image_ref"))
    return {"reponse_finale": reponse, "trace": ["agent_documentaire : réponse produite -> orchestrateur"]}


async def agent_garantie(etat: EtatSAV) -> dict:
    """Agent garantie : appelle l'outil local consulter_garantie (registre en lecture seule)."""
    reponse = repondre_garantie(etat["question"])
    return {"reponse_finale": reponse, "trace": ["agent_garantie : réponse produite -> orchestrateur"]}


def routeur(etat: EtatSAV) -> str:
    """Après l'orchestrateur : fin si la réponse existe, sinon l'agent choisi."""
    if etat.get("reponse_finale"):
        return END
    return etat["agent"]


# ---------------------------------------------------------------- GRAPHE

constructeur = StateGraph(EtatSAV)
constructeur.add_node("orchestrateur", orchestrateur)
constructeur.add_node("agent_documentaire", agent_documentaire)
constructeur.add_node("agent_garantie", agent_garantie)

constructeur.add_edge(START, "orchestrateur")
# L'orchestrateur choisit UN chemin : un des deux agents, ou END
constructeur.add_conditional_edges("orchestrateur", routeur, ["agent_documentaire", "agent_garantie", END])
# Chaque agent rend la main à l'orchestrateur
constructeur.add_edge("agent_documentaire", "orchestrateur")
constructeur.add_edge("agent_garantie", "orchestrateur")

graphe = constructeur.compile()


async def traiter_demande(question: str, image_ref: str | None = None) -> dict:
    """Point d'entrée du système : une demande client -> l'état final du graphe."""
    return await graphe.ainvoke({"question": question, "image_ref": image_ref, "trace": []})