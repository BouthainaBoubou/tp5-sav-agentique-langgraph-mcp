# app/agent_garantie.py
# Agent garantie : un LLM + l'outil LOCAL consulter_garantie.
# L'outil lit le registre SQLite en LECTURE SEULE et calcule lui-même si la garantie est valide.

import sqlite3
from datetime import date

from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_ollama import ChatOllama

from app.config import GARANTIE_DB, LLM_MODEL, OLLAMA_URL


def ajouter_mois(depart: date, nb_mois: int) -> date:
    """Ajoute un nombre de mois à une date (ex : 15/06/2025 + 24 mois = 15/06/2027)."""
    total = depart.month - 1 + nb_mois
    annee = depart.year + total // 12
    mois = total % 12 + 1
    jour = min(depart.day, 28)  # évite les dates impossibles comme le 31 février
    return date(annee, mois, jour)


def ouvrir_registre_lecture_seule():
    """Ouvre le registre en lecture seule : toute tentative d'écriture déclenche une erreur."""
    adresse = GARANTIE_DB.as_uri() + "?mode=ro"  # mode=ro : read only (lecture seule)
    return sqlite3.connect(adresse, uri=True)


@tool
def consulter_garantie(numero_serie: str) -> str:
    """Donne l'état de la garantie d'un appareil à partir de son numéro de série (ex : PX200-0042)."""
    numero = numero_serie.strip().upper()  # " px200-0042 " devient "PX200-0042"

    # 1) Lecture dans le registre (lecture seule)
    connexion = ouvrir_registre_lecture_seule()
    try:
        ligne = connexion.execute(
            "SELECT modele, date_achat, duree_mois FROM garanties WHERE numero_serie = ?", (numero,)
        ).fetchone()
    finally:
        connexion.close()  # on ferme toujours, même en cas d'erreur

    if ligne is None:
        return f"Le numéro de série {numero} n'existe pas dans le registre des garanties."

    # 2) Calcul de la fin de garantie, fait par Python (pas par le LLM)
    modele, date_achat, duree_mois = ligne
    fin = ajouter_mois(date.fromisoformat(date_achat), duree_mois)
    aujourd_hui = date.today()
    achat = date.fromisoformat(date_achat).strftime("%d/%m/%Y")

    if fin >= aujourd_hui:
        jours = (fin - aujourd_hui).days
        return (f"{numero} ({modele}) : SOUS GARANTIE. Achat le {achat}, garantie de {duree_mois} mois, "
                f"valable jusqu'au {fin.strftime('%d/%m/%Y')} (encore {jours} jours).")
    return (f"{numero} ({modele}) : GARANTIE EXPIRÉE. Achat le {achat}, garantie de {duree_mois} mois, "
            f"terminée le {fin.strftime('%d/%m/%Y')}.")


# ---------------------------------------------------------------- AGENT

llm = ChatOllama(model=LLM_MODEL, base_url=OLLAMA_URL, temperature=0)

CONSIGNE = (
    "Tu es l'agent garantie du service après-vente d'un distributeur d'appareils électroniques. "
    "Pour toute question de garantie, appelle l'outil consulter_garantie avec le numéro de série exact du client. "
    "Réponds en français, en 2 ou 3 phrases, en utilisant UNIQUEMENT le résultat de l'outil "
    "(statut, date de fin, nombre de jours). Ne calcule aucune date toi-même. "
    "Si le client ne donne pas de numéro de série, demande-le-lui."
)

agent_garantie = create_agent(model=llm, tools=[consulter_garantie], system_prompt=CONSIGNE)


def repondre_garantie(question: str) -> str:
    """Question du client sur sa garantie -> réponse de l'agent garantie."""
    resultat = agent_garantie.invoke({"messages": [{"role": "user", "content": question}]})

    # Afficher les appels d'outil : on vérifie que l'agent a bien consulté le registre
    for message in resultat["messages"]:
        for appel in getattr(message, "tool_calls", None) or []:
            print("  outil appelé :", appel["name"], appel["args"])

    return resultat["messages"][-1].content  # le dernier message = la réponse finale