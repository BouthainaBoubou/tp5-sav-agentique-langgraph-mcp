# tests/verifier_base.py
# Vérifie que l'étape 4 (ingestion) est complète avant de construire l'agent RAG :
#   1) combien de morceaux de texte et d'images sont dans ChromaDB
#   2) si une recherche sur les voyants renvoie les bonnes pages

from app.base_vecteurs import get_collection


def compter(collection, type_doc):
    """Compte les éléments d'un type donné ("texte" ou "image")."""
    # include=[] : on veut seulement les identifiants, pas le contenu
    resultat = collection.get(where={"type": type_doc}, include=[])
    return len(resultat["ids"])


def chercher(collection, question, type_doc):
    """Affiche les 3 éléments les plus proches de la question, pour un type donné."""
    resultat = collection.query(
        query_texts=[question],      # Chroma calcule l'embedding avec bge-m3
        n_results=3,                 # les 3 plus proches
        where={"type": type_doc},    # filtre : seulement du texte ou seulement des images
    )
    documents = resultat["documents"][0]
    metadatas = resultat["metadatas"][0]
    distances = resultat["distances"][0]
    for doc, meta, dist in zip(documents, metadatas, distances):
        apercu = " ".join(doc.split())[:120]  # texte sur une seule ligne, coupé à 120 caractères
        print(f"  page {meta['page']} | distance {dist:.3f} | {apercu}")


def main():
    collection = get_collection()

    # 1) Comptage
    print("Total :", collection.count())
    print("Textes :", compter(collection, "texte"))
    print("Images :", compter(collection, "image"))

    # 2) Recherche test, la même idée que l'exemple 1 de l'énoncé
    question = "power light flashing on the control panel, what does it mean"
    print()
    print("Recherche TEXTE :")
    chercher(collection, question, "texte")
    print()
    print("Recherche IMAGES :")
    chercher(collection, question, "image")


if __name__ == "__main__":
    main()