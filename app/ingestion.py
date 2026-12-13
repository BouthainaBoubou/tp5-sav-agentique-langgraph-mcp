# Lit les manuels PDF et range leur contenu dans ChromaDB :
#   - le TEXTE découpé en morceaux (étape 4a)
#   - les IMAGES décrites par qwen3-vl (étape 4b)

import base64
import sys

import pymupdf
from langchain_core.messages import HumanMessage
from langchain_ollama import ChatOllama
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.base_vecteurs import get_collection
from app.config import BASE_DIR, FIGURES_DIR, LLM_MODEL, MANUELS_DIR, OLLAMA_URL

# ---------------------------------------------------------------- TEXTE

# Découpeur : morceaux d'environ 1000 caractères.
# Deux morceaux voisins partagent 150 caractères pour ne pas couper une explication en deux.
decoupeur = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)


def est_sommaire(texte: str) -> bool:
    """Vrai si le morceau ressemble à une table des matières (beaucoup de '. . .')."""
    return texte.count(". .") > 5


def indexer_textes(collection):
    """Découpe le texte de chaque page de chaque PDF et l'ajoute dans ChromaDB."""
    for pdf in MANUELS_DIR.glob("*.pdf"):
        doc = pymupdf.open(pdf)
        ids, textes, metas = [], [], []

        for page in doc:
            numero_page = page.number + 1  # numérotation humaine (commence à 1)
            for i, morceau in enumerate(decoupeur.split_text(page.get_text())):
                # Ignorer les morceaux presque vides et ceux du sommaire
                if len(morceau.strip()) < 50 or est_sommaire(morceau):
                    continue
                ids.append(f"{pdf.stem}_texte_p{numero_page}_{i}")
                textes.append(morceau)
                metas.append({"type": "texte", "source": pdf.name, "page": numero_page})

        # Envoyer par paquets de 50 (upsert = pas de doublon si on relance)
        for debut in range(0, len(ids), 50):
            fin = debut + 50
            collection.upsert(ids=ids[debut:fin], documents=textes[debut:fin], metadatas=metas[debut:fin])
            print(f"  {pdf.name} : {min(fin, len(ids))}/{len(ids)} morceaux indexés")


# ---------------------------------------------------------------- IMAGES

# Modèle de vision qui transforme une image en description texte
llm_vision = ChatOllama(model=LLM_MODEL, base_url=OLLAMA_URL, temperature=0)

TAILLE_MIN = 100  # on ignore les images plus petites que 100x100 px

# Consigne pour les figures (schémas, photos de l'imprimante)
PROMPT_FIGURE = (
    "This image comes from the user manual of the Epson L3250 printer (page {page}). "
    "Describe it precisely in English in 3 to 6 sentences: which part of the printer, "
    "which buttons, lights or icons are visible, and what action or status it shows."
)

# Consigne pour les captures des pages de voyants
PROMPT_PAGE = (
    "This is page {page} of the Epson L3250 printer user manual. It contains a table of "
    "control panel lights. For EACH row, describe the icon (its shape, for example power "
    "symbol, water drop, sheet of paper, Wi-Fi waves, triangle with !), whether the light "
    "is on or flashing, what it means and the solution. Answer in English as a list."
)


def decrire_image(chemin, prompt: str) -> str:
    """Envoie une image à qwen3-vl et renvoie sa description en texte."""
    # L'image est convertie en base64 (du texte) pour être envoyée à Ollama
    image_b64 = base64.b64encode(chemin.read_bytes()).decode()
    message = HumanMessage(content=[
        {"type": "text", "text": prompt},
        {"type": "image_url", "image_url": f"data:image/png;base64,{image_b64}"},
    ])
    return llm_vision.invoke([message]).content


def capturer_pages_voyants(doc, pdf):
    """Fait une capture PNG de chaque page qui contient un tableau 'Light / Status'."""
    resultats = []
    for page in doc:
        # Liste des lignes de texte de la page
        lignes = page.get_text().splitlines()
        # Un tableau de voyants a deux lignes d'en-tête exactes : "Light" et "Status"
        if "Light" in lignes and "Status" in lignes:
            chemin = FIGURES_DIR / f"{pdf.stem}_page{page.number + 1}.png"
            page.get_pixmap(dpi=110).save(chemin)  # 110 dpi : lisible sans être trop lourd
            resultats.append((chemin, page.number + 1))
    return resultats


def extraire_figures(doc, pdf):
    """Enregistre en PNG les images uniques du PDF assez grandes."""
    resultats, vues = [], set()
    for page in doc:
        for img in page.get_images(full=True):
            xref, largeur, hauteur = img[0], img[2], img[3]
            # Ignorer les doublons et les petites images
            if xref in vues or largeur < TAILLE_MIN or hauteur < TAILLE_MIN:
                continue
            vues.add(xref)
            pix = pymupdf.Pixmap(doc, xref)
            # Convertir en couleurs RGB si l'image est en CMYK (format d'imprimerie)
            if pix.n - pix.alpha >= 4:
                pix = pymupdf.Pixmap(pymupdf.csRGB, pix)
            chemin = FIGURES_DIR / f"{pdf.stem}_p{page.number + 1}_x{xref}.png"
            pix.save(chemin)
            resultats.append((chemin, page.number + 1))
    return resultats


def indexer_images(collection, essai=False):
    """Décrit chaque image avec qwen3-vl et range la description dans ChromaDB."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    for pdf in MANUELS_DIR.glob("*.pdf"):
        doc = pymupdf.open(pdf)
        # Les captures de pages de voyants d'abord, puis les figures
        elements = [(c, p, PROMPT_PAGE, "page") for c, p in capturer_pages_voyants(doc, pdf)]
        elements += [(c, p, PROMPT_FIGURE, "figure") for c, p in extraire_figures(doc, pdf)]
        print(f"  {pdf.name} : {len(elements)} images à décrire")

        # Mode essai : on décrit seulement la première capture et on affiche le résultat
        if essai:
            chemin, page, prompt, _ = elements[0]
            print()  # ligne vide pour aérer
            print(f"--- Essai sur {chemin.name} (page {page}) ---")
            print(decrire_image(chemin, prompt.format(page=page)))
            return

        for n, (chemin, page, prompt, sorte) in enumerate(elements, start=1):
            id_image = f"{chemin.stem}_image"
            # Sauter les images déjà décrites (gain de temps si on relance)
            if collection.get(ids=[id_image])["ids"]:
                continue
            description = decrire_image(chemin, prompt.format(page=page))
            collection.upsert(
                ids=[id_image],
                documents=[description],  # la description sera transformée en vecteur
                metadatas=[{
                    "type": "image",
                    "sorte": sorte,  # "page" (capture) ou "figure"
                    "source": pdf.name,
                    "page": page,
                    "chemin": str(chemin.relative_to(BASE_DIR)),  # pour retrouver l'image
                }],
            )
            print(f"  [{n}/{len(elements)}] page {page} ({sorte}) décrite")


# ---------------------------------------------------------------- LANCEMENT

if __name__ == "__main__":
    collection = get_collection()
    if "--essai" in sys.argv:
        indexer_images(collection, essai=True)  # test rapide sur une seule image
    else:
        indexer_textes(collection)
        indexer_images(collection)
        print("Total dans la collection :", collection.count())