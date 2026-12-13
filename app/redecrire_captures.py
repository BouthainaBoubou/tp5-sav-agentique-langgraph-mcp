# app/redecrire_captures.py
# Refait SEULEMENT les descriptions des captures de tableaux de voyants (pages 21, 22, 118, 119) :
#   - modèle de vision plus grand (qwen3-vl:8b au lieu du 4B)
#   - image plus nette (200 dpi au lieu de 110)
#   - consigne qui donne la liste officielle des 5 voyants de la L3250
# Le texte et les figures déjà dans ChromaDB ne changent pas.

import base64
import time

import pymupdf
from langchain_core.messages import HumanMessage
from langchain_ollama import ChatOllama

from app.base_vecteurs import get_collection
from app.config import BASE_DIR, FIGURES_DIR, MANUELS_DIR, OLLAMA_URL, VISION_MODEL

# num_ctx=16384 : même taille de contexte que ton modèle qwen3-vl-16k
llm_vision = ChatOllama(model=VISION_MODEL, base_url=OLLAMA_URL, temperature=0, num_ctx=16384)

PROMPT = (
    "This is page {page} of the Epson L3250 user's guide. It contains a table of control panel lights. "
    "The L3250 has exactly five lights: power (power symbol), Wi-Fi (Wi-Fi waves), Wi-Fi Direct, "
    "ink (water drop) and paper (sheet of paper). "
    "The legend at the top of the table shows which symbol means 'on' and which means 'flashing'. "
    "For EACH row of the table: name the lights shown in that row using ONLY these five names, "
    "say for each light if it is on or flashing (and if two lights flash simultaneously or alternately), "
    "then copy the meaning and the solution exactly as written. "
    "If a button appears as an icon, write 'the [icon] button' and do not invent a button name. "
    "Answer in English as a list, one item per row."
)


def pages_voyants(doc):
    """Renvoie les pages qui contiennent un tableau de voyants (en-têtes 'Light' et 'Status')."""
    resultat = []
    for page in doc:
        lignes = page.get_text().splitlines()
        if "Light" in lignes and "Status" in lignes:
            resultat.append(page)
    return resultat


def decrire(chemin, prompt: str) -> str:
    """Envoie la capture à qwen3-vl:8b et renvoie sa description en texte."""
    image_b64 = base64.b64encode(chemin.read_bytes()).decode()
    message = HumanMessage(content=[
        {"type": "text", "text": prompt},
        {"type": "image_url", "image_url": f"data:image/png;base64,{image_b64}"},
    ])
    return llm_vision.invoke([message]).content


def main():
    collection = get_collection()
    for pdf in MANUELS_DIR.glob("*.pdf"):
        doc = pymupdf.open(pdf)
        for page in pages_voyants(doc):
            numero = page.number + 1
            chemin = FIGURES_DIR / f"{pdf.stem}_page{numero}.png"
            id_image = f"{chemin.stem}_image"

            # Sauter les pages déjà décrites par le modèle 8B (si on relance le script)
            existant = collection.get(ids=[id_image])
            if existant["ids"] and existant["metadatas"][0].get("modele") == VISION_MODEL:
                print(f"  page {numero} : déjà faite, on passe")
                continue

            page.get_pixmap(dpi=110).save(chemin)  # 110 dpi : beaucoup plus rapide que 200
            print(f"  page {numero} : description en cours...", flush=True)  # flush=True : affiche tout de suite
            debut = time.time()

            description = decrire(chemin, PROMPT.format(page=numero))

            collection.upsert(
                ids=[id_image],
                documents=[description],
                metadatas=[{
                    "type": "image",
                    "sorte": "page",
                    "source": pdf.name,
                    "page": numero,
                    "chemin": str(chemin.relative_to(BASE_DIR)),
                    "modele": VISION_MODEL,  # pour savoir quel modèle a fait cette description
                }],
            )
            duree = time.time() - debut
            print(f"===== page {numero} redécrite en {duree:.0f} s =====")
            print(description)
            print()


if __name__ == "__main__":
    main()