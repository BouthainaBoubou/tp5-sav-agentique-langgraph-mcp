# app/agent_rag.py
# Agent RAG multimodal :
#   1) si le client joint une photo, qwen3-vl la décrit en texte
#   2) le CODE fait toujours une première recherche dans ChromaDB (texte + captures + figures)
#   3) l'agent rédige une réponse sourcée ; il peut relancer une recherche s'il lui manque une info
# À l'étape 5b, le serveur MCP publiera la fonction rag_multimodal comme outil.

import base64
import os

from langchain.agents import create_agent
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from langchain_ollama import ChatOllama

from app.base_vecteurs import get_collection
from app.config import IMAGES_DIR, LLM_MODEL, OLLAMA_URL

# Modèle principal (rédaction) : num_predict limite la longueur de la réponse
# pour que le modèle ne puisse pas tourner en boucle sans fin
llm = ChatOllama(model=LLM_MODEL, base_url=OLLAMA_URL, temperature=0, num_predict=700)

# Modèle pour décrire la photo du client : réponse courte
llm_photo = ChatOllama(model=LLM_MODEL, base_url=OLLAMA_URL, temperature=0, num_predict=300)

# Collection ChromaDB remplie à l'étape 4
collection = get_collection()

# Filtres ChromaDB pour chaque sorte de contenu
FILTRE_TEXTE = {"type": "texte"}
FILTRE_CAPTURES = {"$and": [{"type": "image"}, {"sorte": "page"}]}    # pages de tableaux de voyants
FILTRE_FIGURES = {"$and": [{"type": "image"}, {"sorte": "figure"}]}   # schémas, photos du panneau

# ---------------------------------------------------------------- RECHERCHE


def chercher(requete: str, filtre: dict, n: int):
    """Interroge ChromaDB et renvoie les n éléments les plus proches qui respectent le filtre."""
    return collection.query(query_texts=[requete], n_results=n, where=filtre)


def formater(resultat) -> str:
    """Transforme un résultat ChromaDB en texte lisible, avec la source et la page de chaque élément."""
    blocs = []
    for doc, meta in zip(resultat["documents"][0], resultat["metadatas"][0]):
        blocs.append(f"[{meta['source']}, page {meta['page']}] {doc}")
    return os.linesep.join(blocs)  # un élément par ligne


def pages_de(resultat) -> list:
    """Liste des numéros de page présents dans un résultat ChromaDB."""
    return [meta["page"] for meta in resultat["metadatas"][0]]


def recherche_initiale(requete: str):
    """Recherche OBLIGATOIRE faite par le code (pas par le LLM) : 4 passages + 3 captures + 2 figures."""
    resultats = [
        chercher(requete, FILTRE_TEXTE, 4),
        chercher(requete, FILTRE_CAPTURES, 3),
        chercher(requete, FILTRE_FIGURES, 2),
    ]
    contexte = os.linesep.join(formater(r) for r in resultats)
    pages = sorted({page for r in resultats for page in pages_de(r)})  # pages sans doublon, triées
    return contexte, pages


# Outils que l'agent peut utiliser s'il veut chercher DAVANTAGE
@tool
def chercher_passages(requete: str) -> str:
    """Cherche dans le TEXTE des manuels les 4 passages les plus proches de la requête (écrite en anglais)."""
    return formater(chercher(requete, FILTRE_TEXTE, 4))


@tool
def chercher_figures(requete: str) -> str:
    """Cherche dans les FIGURES des manuels : tableaux de voyants et schémas de l'imprimante (requête en anglais)."""
    captures = formater(chercher(requete, FILTRE_CAPTURES, 3))
    figures = formater(chercher(requete, FILTRE_FIGURES, 2))
    return captures + os.linesep + figures


# ---------------------------------------------------------------- PHOTO DU CLIENT

PROMPT_PHOTO = (
    "This is a close-up photo of a printer control panel sent by a customer. "
    "Describe ONLY the icons you can clearly see in this photo, from left to right, as a short list: "
    "the shape of each icon and whether it is lit. "
    "Do not mention any icon that is not visible in the photo. Maximum 8 lines."
)


def trouver_photo(image_ref: str):
    """Retrouve le fichier de la photo à partir de sa référence (ex : img_px200_01)."""
    for extension in (".jpg", ".jpeg", ".png"):
        chemin = IMAGES_DIR / f"{image_ref}{extension}"
        if chemin.exists():
            return chemin
    return None  # aucune photo avec ce nom


def decrire_photo(chemin) -> str:
    """Envoie la photo à qwen3-vl et renvoie sa description en texte."""
    image_b64 = base64.b64encode(chemin.read_bytes()).decode()
    format_image = "png" if chemin.suffix == ".png" else "jpeg"
    message = HumanMessage(content=[
        {"type": "text", "text": PROMPT_PHOTO},
        {"type": "image_url", "image_url": f"data:image/{format_image};base64,{image_b64}"},
    ])
    return llm_photo.invoke([message]).content


# ---------------------------------------------------------------- AGENT RAG

CONSIGNE = (
    "You are the documentation assistant of an electronics after-sales service. "
    "PX-200 is the internal name of the Epson L3250 printer: the manual only talks about the L3250. "
    "The L3250 is an EcoTank printer with ink TANKS: it has NO cartridges. 'Ink pad' means the internal waste ink pad, never a cartridge. "
    "You receive manual extracts that were already retrieved for you. "
    "WARNING: in the TEXT passages, the light icons were lost and replaced by single letters "
    "(for example 'H light', 'b light'). Never guess which icon a letter stands for. "
    "To know which icon is meant, use the descriptions of the light-table pages, which name the icons "
    "(power symbol, water drop, sheet of paper, Wi-Fi waves). "
    "Each row of a light table is a different case: never mix a row where ONE light flashes "
    "with a row where TWO lights flash together. "
    "If the extracts are not enough, call chercher_passages or chercher_figures with an English query. "
    "Answer ONLY from the extracts and tool results. If the manual does not contain the answer, say so. "
    "Never invent a button, a menu or a section name. "
    "Answer in French, in 3 to 8 sentences, then add a line 'Sources :' with only the pages you really used, "
    "for example 'epson_l3250_guide.pdf, page 22'."
)

# L'agent : le LLM + ses deux outils de recherche + la consigne
agent_rag = create_agent(model=llm, tools=[chercher_passages, chercher_figures], system_prompt=CONSIGNE)


def rag_multimodal(question: str, image_ref: str | None = None) -> str:
    """Question du client (+ référence de photo facultative) -> réponse sourcée tirée des manuels."""
    description = ""
    note_photo = ""

    # 1) Si une photo est jointe, qwen3-vl la décrit
    if image_ref:
        chemin = trouver_photo(image_ref)
        if chemin is None:
            note_photo = f"La photo {image_ref} est introuvable : réponds à partir du texte de la question et signale-le."
        else:
            description = decrire_photo(chemin)
            print("  photo décrite :", " ".join(description.split())[:200])

    # 2) Recherche obligatoire faite par le code (question + description de la photo)
    contexte, pages = recherche_initiale(f"{question} {description}")
    print("  pages trouvées :", pages)

    # 3) L'agent rédige la réponse à partir des extraits
    demande = (
        f"Question du client : {question} "
        f"Description de la photo jointe : {description or 'aucune'} "
        f"{note_photo} "
        "Extraits du manuel déjà trouvés :"
    ) + os.linesep + contexte

    resultat = agent_rag.invoke({"messages": [{"role": "user", "content": demande}]})

    # Afficher les recherches SUPPLÉMENTAIRES faites par l'agent (il peut n'en faire aucune)
    for message in resultat["messages"]:
        for appel in getattr(message, "tool_calls", None) or []:
            print("  outil appelé :", appel["name"], appel["args"])

    reponse = resultat["messages"][-1].content

    # Si la photo manque, c'est le CODE qui le signale (le 4B ignore souvent cette consigne)
    if note_photo:
        reponse = f"Attention : la photo {image_ref} est introuvable, cette réponse ne tient pas compte de l'image. " + reponse
    return reponse








































